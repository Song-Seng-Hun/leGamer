"""Spawned Capture/Model/Actuator runtime with bounded latest-wins shared memory.

No model, torch, capture API or input driver is loaded by importing this module.
Factories are constructed inside their owning child. CLI config is host-owned.
"""
from collections import deque
from dataclasses import dataclass,field,asdict,replace
import ctypes as C,os
from contextlib import contextmanager
import importlib,json,multiprocessing as mp,queue,time
from multiprocessing.shared_memory import SharedMemory
from typing import Protocol
import numpy as np
from ..core.frame_stack import RecentFrameStack,FRAME_PERIOD_NS,resize_frame
from ..core.action_timing import LatencyReplay, OBSERVATION_DEADMAN_MS, resolve_plan_lead_ms
from ..core.runtime_tuning import runtime_tuning
from ..core.action_v2 import button_state_stamp, client_pixel_position
from ..core.codec import ActionState,ActionChunk,chunk_json_value,chunk_from_json_value,decode_chunk
from .chunk_runner import plan_phase
from ..core.vision_geometry import CANVAS_HW


class CaptureSource(Protocol):
    def capture(self): ...
    def close(self): ...

class PolicyBackend(Protocol):
    def prewarm(self,sample): ...
    def predict_chunk(self,sample,*,commit_prefix): ...
    def close(self): ...

class ActuatorBackend(Protocol):
    def state(self): ...
    def submit_plan(self,plan,*,anchor_ms,start_index): ...
    def tick(self): ...
    def stop(self,reason): ...
    def close(self): ...


@dataclass(frozen=True)
class BackendSpec:
    factory:object
    kwargs:dict=field(default_factory=dict)
    def create(self,**internal):
        factory=self.factory
        if isinstance(factory,str):
            module,name=factory.split(':',1);factory=getattr(importlib.import_module(module),name)
        if set(internal)&set(self.kwargs):raise ValueError('internal runtime approval cannot come from configuration')
        return factory(**self.kwargs,**internal)


@dataclass(frozen=True)
class AsyncConfig:
    width:int|None=None
    height:int|None=None
    frame_stack:int=4
    period_ns:int=FRAME_PERIOD_NS
    horizon:int=4
    deadman_ms:int=OBSERVATION_DEADMAN_MS
    timing_policy:str="strict"
    plan_lead_ms:int|None=None
    join_timeout_s:float|None=None
    goal_text:str=''
    target_version:str='runtime'
    episode_id:str='runtime'
    deployment_contract:dict|None=None
    goal_source:str|None=None
    instruction_ttl_ns:int|None=None
    instruction_version:int=0

    @property
    def checked_deployment(self):
        return self._checked_deployment

    def latency_replay(self, model_busy_ms, actuator_arrival_ms, *, forecast_ready_ms=None):
        if self.timing_policy != 'live_suffix':
            raise ValueError('latency replay runtime config requires live_suffix timing')
        return LatencyReplay(model_busy_ms, actuator_arrival_ms, plan_lead_ms=self.plan_lead_ms,
                             deadman_ms=self.deadman_ms, runtime_horizon=self.horizon,
                             forecast_ready_ms=forecast_ready_ms)

    def __post_init__(self):
        tuning = runtime_tuning()
        object.__setattr__(self, 'tuning', tuning)
        if self.join_timeout_s is None:
            object.__setattr__(self, 'join_timeout_s', tuning.runtime_shutdown_wait_ms/1000)
        object.__setattr__(self, 'plan_lead_ms', resolve_plan_lead_ms(self.timing_policy, self.plan_lead_ms))
        from ..core.deployment import DeploymentContract
        contract = DeploymentContract.from_dict(self.deployment_contract) if self.deployment_contract is not None else None
        default_h,default_w = contract.frame_size if contract is not None else CANVAS_HW
        if self.width is None:object.__setattr__(self,'width',default_w)
        if self.height is None:object.__setattr__(self,'height',default_h)
        if any(type(x) is not int or x<1 for x in (self.width,self.height,self.horizon,self.deadman_ms)) or self.frame_stack!=4 or self.period_ns!=FRAME_PERIOD_NS or self.horizon>8:
            raise ValueError('4-frame20Hz contract and positive dimensions/horizon/deadman required')
        if not 0<self.join_timeout_s<=30:raise ValueError('bounded positive join timeout required')
        from ..core.deployment import format_goal
        goal,source=format_goal(self.goal_text,self.goal_source)
        if len(goal.encode('utf8'))>4096:raise ValueError('instruction exceeds bounded mailbox')
        object.__setattr__(self,'goal_text',goal);object.__setattr__(self,'goal_source',source)
        if type(self.instruction_version) is not int or self.instruction_version<0 or (self.instruction_ttl_ns is not None and (type(self.instruction_ttl_ns) is not int or self.instruction_ttl_ns<1)):raise ValueError('invalid instruction TTL/version')
        if contract is not None:
            if (self.height,self.width)!=contract.frame_size:raise ValueError('runtime spatial recipe mismatch')
            object.__setattr__(self,'deployment_contract',contract.to_dict())
        object.__setattr__(self,'_checked_deployment',contract)


class SharedSignal:
    """Monotone shared flag; a dead waiter cannot strand Event.notify_all()."""
    def __init__(self,context):self.flag=context.RawValue('b',0)
    def set(self):self.flag.value=1
    def is_set(self):return bool(self.flag.value)
    def wait(self,timeout=None):
        deadline=None if timeout is None else time.monotonic()+timeout
        while not self.is_set():
            remaining=None if deadline is None else deadline-time.monotonic()
            if remaining is not None and remaining<=0:return False
            time.sleep(.003 if remaining is None else min(.003,remaining))
        return True


class _SharedMemoryOwner:
    def __getstate__(self):return {k:v for k,v in vars(self).items() if k!='_memory'}

    def _attach(self):
        if getattr(self,'_memory',None) is None:self._memory=SharedMemory(name=self.name)
        return self._memory

    def close(self,*,unlink=False):
        memory=self._attach();memory.close();self._memory=None
        if unlink:memory.unlink()


class SharedLatest(_SharedMemoryOwner):
    """One writer with latest-wins reads and optional bounded timestamp history."""
    def __init__(self,capacity,context,*,history=2):
        self.capacity=capacity;self.lock=context.Lock();self.sequence=context.Value('Q',0,lock=False)
        self.history=history
        self.lengths=context.Array('I',history,lock=False)
        self.timestamps=context.Array('Q',history,lock=False) if history>2 else None
        self._memory=SharedMemory(create=True,size=history*capacity);self.name=self._memory.name
    def write(self,payload,*,sampled_ns=None):
        if len(payload)>self.capacity:raise ValueError('shared payload exceeds fixed capacity')
        if not self.lock.acquire(timeout=.1):raise TimeoutError('shared writer lock unavailable')
        try:
            seq=self.sequence.value+1;index=seq%self.history;start=index*self.capacity
            if self.timestamps is not None:
                if type(sampled_ns) is not int or sampled_ns<0 or (seq>1 and sampled_ns<self.timestamps[(seq-1)%self.history]):
                    raise ValueError('shared state history requires monotonic timestamps')
                self.timestamps[index]=sampled_ns
            self._attach().buf[start:start+len(payload)]=payload;self.lengths[index]=len(payload);self.sequence.value=seq
            return seq
        finally:self.lock.release()
    def read(self,after=0,*,at_ns=None):
        if not self.lock.acquire(timeout=.02):return None
        try:
            seq=self.sequence.value
            if at_ns is not None:
                if self.timestamps is None:raise ValueError('shared state history unavailable')
                first=max(after,seq-self.history)
                while seq>first and self.timestamps[seq%self.history]>at_ns:
                    seq-=1
                if seq<=first:return None
            if seq<=after:return None
            index=seq%self.history;start=index*self.capacity
            return seq,bytes(self._attach().buf[start:start+self.lengths[index]])
        finally:self.lock.release()


class _ModelClipCache:
    """A contiguous model-owned view, borrowed until the next read."""

    def __init__(self):
        self.frames = None
        self.generations = ()
        self.end = 0

    def copy_clip(self, pixels, indices, generations):
        count = len(indices)
        overlap = count
        while overlap and self.generations[-overlap:] != generations[:overlap]:
            overlap -= 1
        if self.frames is None:
            self.frames = np.empty((count + 2, *pixels.shape[1:]), dtype=pixels.dtype)

        previous = self.frames[self.end-count:self.end]
        previous_positions = dict(zip(self.generations, range(count)))
        if self.end + count-overlap > len(self.frames):
            # NumPy copies contiguous overlapping ranges safely. Only the
            # retained prefix is still usable after moving it in place.
            if overlap:
                np.copyto(self.frames[:overlap], self.frames[self.end-overlap:self.end])
            self.end = overlap
            previous_positions.clear()

        start = self.end-overlap
        positions = dict(zip(generations[:overlap], range(start, self.end)))
        for i in range(overlap, count):
            tag = generations[i]
            if tag in positions:
                source = self.frames[positions[tag]]
            elif tag in previous_positions:
                source = previous[previous_positions[tag]]
            else:
                source = pixels[indices[i]]
            np.copyto(self.frames[start+i], source)
            positions[tag] = start+i
        self.end = start+count
        self.generations = generations
        return self.frames[start:self.end]


class SharedFrameRing(_SharedMemoryOwner):
    """One capture writer. Readers copy pixels before releasing the lock."""
    metadata_capacity=16384

    def __init__(self,config,context):
        self.frame_shape=(3,config.height,config.width)
        self.stack_size=config.frame_stack
        # N grid samples, one pending source, and one slot for the next write.
        self.slot_count=self.stack_size+2
        self.pixel_bytes=self.slot_count*int(np.prod(self.frame_shape))
        self.lock=context.Lock()
        self.sequence=context.RawValue('Q',0)
        self.metadata_length=context.RawValue('I',0)
        self.indices=context.RawArray('I',self.stack_size)
        self.generations=context.RawArray('Q',self.slot_count)
        self.frame_slots={}  # Capture-local ownership, never read by other processes.
        self.frame_contents={}
        self._memory=SharedMemory(create=True,size=self.pixel_bytes+self.metadata_capacity)
        self.name=self._memory.name

    def publish_capture(self,stack,image,*,capture_ns,available_ns,frame_seq,frame_id,target_version,**metadata):
        # The source can be reused as soon as the synchronous SHM write returns.
        image=resize_frame(image,self.frame_shape[1:])
        clip=stack.push_metadata(capture_ns=capture_ns,available_ns=available_ns,frame_seq=frame_seq,
                                 frame_id=frame_id,target_version=target_version)
        self.publish(stack,clip,source_image=image,frame_seq=frame_seq,capture_ts_ns=capture_ns,**metadata)

    def publish(self,stack,clip,*,source_image=None,content_generation=None,**metadata):
        latest=stack.latest
        source_image=latest.image if source_image is None else source_image
        remaining={row.frame_id for row in stack.slots}
        remaining.add(latest.frame_id)
        slots={key:index for key,index in self.frame_slots.items() if key in remaining}
        # Choose from the previously unpublished slots. The previous reader
        # view remains valid even if this publication raises mid-write.
        slot=next(i for i in range(self.slot_count) if i not in self.frame_slots.values())
        slots[latest.frame_id]=slot
        indices=tuple(slots[key] for key in clip['frame_ids'])
        info={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in clip.items()}
        info.update(metadata)
        contents = {key: value for key, value in self.frame_contents.items() if key in remaining}
        if content_generation is not None:
            contents[latest.frame_id] = content_generation
            if all(contents.get(key) == content_generation for key in clip['frame_ids']):
                info['_static_clip_content_id'] = content_generation
        encoded=json.dumps(info,allow_nan=False,separators=(',',':')).encode()
        if len(encoded)>self.metadata_capacity:raise ValueError('shared frame metadata exceeds fixed capacity')
        if not self.lock.acquire(timeout=.1):raise TimeoutError('shared frame writer lock unavailable')
        try:
            memory=self._attach().buf
            pixels=np.ndarray((self.slot_count,*self.frame_shape),dtype=np.uint8,buffer=memory)
            np.copyto(pixels[slot],source_image)
            memory[self.pixel_bytes:self.pixel_bytes+len(encoded)]=encoded
            self.indices[:]=indices
            self.metadata_length.value=len(encoded)
            self.generations[slot]=self.sequence.value+1
            self.sequence.value+=1
            self.frame_slots=slots
            self.frame_contents=contents
        finally:self.lock.release()

    def read(self,after=0,*,clip_cache=None):
        """Return owned pixels, or borrow a read-only-in-use clip until the next read."""
        if not self.lock.acquire(timeout=.02):return None
        try:
            seq=self.sequence.value
            if seq<=after:return None
            memory=self._attach().buf
            encoded=bytes(memory[self.pixel_bytes:self.pixel_bytes+self.metadata_length.value])
            pixels=np.ndarray((self.slot_count,*self.frame_shape),dtype=np.uint8,buffer=memory)
            if clip_cache is None:
                images=np.empty((self.stack_size,*self.frame_shape),dtype=np.uint8)
                for i,slot in enumerate(self.indices):
                    np.copyto(images[i],pixels[slot])
            else:
                slots = tuple(self.indices)
                images = clip_cache.copy_clip(pixels, slots, tuple(self.generations[slot] for slot in slots))
        finally:self.lock.release()
        info=json.loads(encoded)
        for name in ('frame_ids','frame_available_ns','frame_capture_ns','frame_target_versions','frame_requested_ns','frame_sample_ns'):
            info[name]=tuple(info[name])
        info['frame_pad_mask']=np.array(info['frame_pad_mask'],dtype=bool)
        info['frame_age_ns']=np.array(info['frame_age_ns'],dtype=np.int64)
        info['images']=images
        return seq,info


def _emit(events,role,kind,**values):
    try:events.put_nowait(dict(role=role,kind=kind,at_ns=time.monotonic_ns(),**values))
    except queue.Full:pass  # Diagnostics only; images/plans/state use bounded SHM.


def _actuator_snapshot(backend):
    from ..core.deployment import ActuatorSnapshot
    read_motion = getattr(backend, 'state_and_motion_carry', None)
    state, carry = read_motion() if read_motion is not None else (backend.state(), None)
    now=time.monotonic_ns();step=None
    if getattr(state,'action_format','action-v1')=='action-v2':
        read=getattr(backend,'confirmed_step',None)
        step=read(now) if read is not None else None
        state=replace(state,last_executed=(step.dx,step.dy,step.wheel_y) if step is not None else (0.,0.,0.))
    return ActuatorSnapshot(state,now,state.cursor_position_valid or state.profile=='game_raw_counts',step,carry)

def _publish_state(slot,snapshot):
    payload=json.dumps(snapshot.to_dict(),allow_nan=False).encode()
    if getattr(slot,'timestamps',None) is not None:
        slot.write(payload,sampled_ns=snapshot.sampled_ns)
    else:
        slot.write(payload)


def _read_state(slot,*,at_ns=None):
    item=slot.read() if at_ns is None else slot.read(at_ns=at_ns)
    if item is None:return None
    from ..core.deployment import ActuatorSnapshot
    snapshot=ActuatorSnapshot.from_dict(json.loads(item[1]))
    if snapshot.sampled_ns>time.monotonic_ns():raise ValueError('future actuator state')
    return snapshot


def _validate_actuator_state(snapshot, deployment, *, expected_format=None, max_age_ns=None):
    """Check model inputs and return the decision timestamp for a live sample."""
    warming_up = max_age_ns is None
    if not snapshot.valid:
        raise ValueError('initial actuator state invalid' if warming_up else 'actuator state invalid')
    started = None if warming_up else time.monotonic_ns()
    state = snapshot.state
    action_format = getattr(state, 'action_format', 'action-v1')
    if expected_format is not None and action_format != expected_format:
        raise ValueError('initial actuator typed format mismatch')
    if deployment is not None:
        if action_format != deployment.action_format or state.profile != deployment.action_profile:
            raise ValueError('initial actuator state format/profile mismatch' if warming_up else 'actuator state deployment mismatch')
        if any(enabled and not allowed for enabled, allowed in zip(state.supported, deployment.capability_limits)):
            raise ValueError('actuator state exceeds deployment capabilities' if warming_up else 'actuator state deployment mismatch')
    if not warming_up and started - snapshot.sampled_ns >= max_age_ns:
        raise ValueError('stale actuator state')
    return started


def _instruction(slot, now):
    item = slot.read()
    if item is None:
        raise RuntimeError('instruction snapshot unavailable')
    value = json.loads(item[1])
    expires = value['instruction_expires_ns']
    if expires is not None and now >= expires:
        value.update(goal_text='', goal_source=None)
    return value

def _running(stop):
    parent=mp.parent_process()
    if parent is not None and not parent.is_alive():stop.set()
    return not stop.is_set()


def _capture_loop(backend,config,slots,stop,ready,events,counters):
    frames,_,_=slots[:3];deadline=time.monotonic_ns();seq=0
    contract=config.checked_deployment
    ring=RecentFrameStack(config.frame_stack,frame_size=(config.height,config.width),
                         latest_tail=contract is not None and contract.capture_target=='window_client')
    wire_contract=contract.to_dict() if contract is not None else None
    while _running(stop):
        now=time.monotonic_ns()
        if now<deadline:
            stop.wait((deadline-now)/1e9);continue
        item=backend.capture()
        if not _running(stop):break
        if item is None:stop.set();break
        image,capture_ns,available_ns=item
        frames.publish_capture(ring,image,capture_ns=int(capture_ns),available_ns=int(available_ns),
                               frame_seq=seq,frame_id=f'{config.episode_id}:{seq}',target_version=config.target_version,
                               content_generation=getattr(backend, 'content_generation', None),
                               dt_ms=config.period_ns/1e6,deployment_contract=wire_contract)
        counters[0]+=1;seq+=1;deadline+=config.period_ns
        if deadline<time.monotonic_ns()-config.period_ns:deadline=time.monotonic_ns()+config.period_ns


def _model_loop(backend,config,slots,stop,ready,events,counters):
    frame_poll_s = config.tuning.model_frame_poll_ms/1000
    state_poll_s = config.tuning.model_state_poll_ms/1000
    frames,plans,states,instructions=slots;seen=0;previous=None;last_instruction=None
    previous_frame_seq=None;previous_busy_ns=None
    c=config.checked_deployment
    wire_contract=c.to_dict() if c is not None else None
    align_state=getattr(states,'timestamps',None) is not None
    state_gap=False
    clip_cache = _ModelClipCache() if getattr(backend,'accepts_borrowed_clip',False) else None
    first=None
    while first is None and _running(stop):
        first=frames.read(clip_cache=clip_cache);stop.wait(frame_poll_s if first is None else 0)
    if first is None:return
    snapshot=None
    while snapshot is None and _running(stop):
        snapshot=_read_state(states)
        if snapshot is None:stop.wait(state_poll_s)
    if snapshot is None:return
    _validate_actuator_state(snapshot, c, expected_format=getattr(backend, 'action_format', None))
    template=first[1]
    template['capture_decision_ns']=template['decision_ns'];template['decision_ns']=time.monotonic_ns();template['model_started_ns']=template['decision_ns'];template['committed_step']=snapshot.committed_step
    template.update(state=snapshot.state,state_sampled_ns=snapshot.sampled_ns,state_valid=snapshot.valid,goal_text=config.goal_text,goal_source=config.goal_source,episode_id=config.episode_id)
    backend.prewarm(template)
    del first, template
    if not _running(stop):return
    _emit(events,'model','prewarmed');ready.set()
    while _running(stop):
        item=frames.read(seen,clip_cache=clip_cache)
        if item is None:stop.wait(frame_poll_s);continue
        seq,sample=item
        sample['capture_decision_ns']=sample['decision_ns']
        snapshot=_read_state(states)
        if snapshot is None:
            stop.wait(state_poll_s);continue  # Transient SHM contention retries; existing STOP/deadman bounds it.
        started = _validate_actuator_state(snapshot, c, max_age_ns=config.deadman_ms * 1_000_000)
        anchor=sample['capture_decision_ns']
        if align_state:
            observed=_read_state(states,at_ns=anchor)
            if (observed is None or not observed.valid or observed.sampled_ns>anchor
                    or started-observed.sampled_ns>=config.deadman_ms*1_000_000):
                state_gap=previous is not None
                seen=seq
                _emit(events,'model','observation_state_unavailable',frame_seq=sample['frame_seq'])
                continue
            snapshot=observed
        decision=started;sample['decision_ns']=decision
        observation_clock=anchor if align_state else decision
        dt=.05 if previous is None or state_gap else max(0.,(observation_clock-previous)/1e9)
        if state_gap:
            sample['discontinuity']=True
            state_gap=False
        instruction=_instruction(instructions,started)
        goal=instruction['goal_text']
        sample.update(observation_capture_ns=sample['frame_capture_ns'][-1],instruction_version=instruction['instruction_version'],committed_step=snapshot.committed_step)
        sample.update(state=replace(snapshot.state,dt=dt),state_sampled_ns=snapshot.sampled_ns,state_valid=snapshot.valid,dt_ms=dt*1000,goal_text=goal,goal_source=instruction['goal_source'],episode_id=config.episode_id,model_started_ns=started)
        if snapshot.motion_carry is not None:
            sample['motion_carry'] = snapshot.motion_carry
        changed=(goal,instruction['goal_source'],instruction['instruction_version'])
        if changed!=last_instruction:_emit(events,'model','instruction',**instruction);last_instruction=changed
        if config.timing_policy == 'live_suffix':
            sample['suffix_plan_lead_ns'] = config.plan_lead_ms * 1_000_000
        proposal=backend.predict_chunk(sample,commit_prefix=config.horizon)
        if not _running(stop):break
        forecast_start = getattr(backend, 'forecast_start_index', None)
        forecast_checked = getattr(backend, 'forecast_checked_ns', None)
        start_to_forecast_ns = None if forecast_checked is None else forecast_checked - started
        if proposal is None and config.timing_policy == 'live_suffix' and forecast_start is not None:
            produced = time.monotonic_ns()
            _emit(events, 'model', 'plan_out_of_bounds', frame_seq=sample['frame_seq'],
                  forecast_start_index=forecast_start, start_to_forecast_ns=start_to_forecast_ns,
                  started_ns=started, produced_ns=produced,
                  previous_frame_seq=previous_frame_seq, previous_busy_ns=previous_busy_ns)
        else:
            if not isinstance(proposal, ActionChunk):
                raise ValueError('policy must return ActionChunk')
            observed_buttons = None
            observed_motion = None
            if forecast_start is not None:
                state = snapshot.state
                observed_buttons = button_state_stamp(state.held, state.owned, state.pending_tap)
                if state.profile == 'ui_client_px' and state.cursor_position_valid and snapshot.motion_carry is not None:
                    observed_motion = (*client_pixel_position(state.cursor_uv, state.width, state.height),
                                       *snapshot.motion_carry)
            produced = time.monotonic_ns()
            plans.write(json.dumps(dict(chunk=chunk_json_value(proposal),instruction_version=instruction['instruction_version'],goal_text=goal,produced_ns=produced,state_sampled_ns=sample['state_sampled_ns'],state_valid=sample['state_valid'],deployment_contract=wire_contract,observation_capture_ns=sample['observation_capture_ns'],action_anchor_ns=sample['capture_decision_ns'],model_started_ns=started,frame_seq=sample['frame_seq'],target_version=config.target_version,forecast_start_index=forecast_start,observed_buttons=observed_buttons,observed_motion=observed_motion,boundary_releases=getattr(backend,'boundary_releases',None)),allow_nan=False).encode())
            _emit(events,'model','plan',frame_seq=sample['frame_seq'],produced_ns=produced,
                  forecast_start_index=forecast_start, start_to_forecast_ns=start_to_forecast_ns,
                  started_ns=started,previous_frame_seq=previous_frame_seq,previous_busy_ns=previous_busy_ns)
        counters[1]+=1;seen=seq;previous=observation_clock
        after_publish=getattr(backend,'after_plan_publish',None)
        if after_publish is not None:after_publish()
        if not _running(stop):break
        talk=getattr(backend,'last_talk',None)
        if talk is not None:_emit(events,'model','talk',frame_seq=sample['frame_seq'],action_produced_ns=produced if proposal is not None else None,**talk)
        previous_frame_seq=sample['frame_seq'];previous_busy_ns=time.monotonic_ns()-started


def _actuator_loop(backend,config,slots,stop,ready,events,counters):
    _,plans,states,instructions=slots
    contract=config.checked_deployment
    wire_contract=contract.to_dict() if contract is not None else None
    _publish_state(states,_actuator_snapshot(backend))
    seen=0;current=None;current_goal='';last_plan=None;next_hud_ns=time.monotonic_ns()
    while _running(stop):
        item=plans.read(seen)
        if not _running(stop):break
        now=time.monotonic_ns()
        live_instruction=_instruction(instructions,now)
        if current is not None and (live_instruction['goal_text']!=current_goal or live_instruction['instruction_version']!=current_instruction):
            finish=getattr(backend,'complete_plan',None)
            if finish is None or finish('instruction_changed') is not True:
                backend.stop('instruction_cleanup_failed');stop.set();break
            current=None;last_plan=now
            _emit(events,'actuator','instruction_cleared',**live_instruction)
        ticked=False
        if item is not None:
            seq,payload=item;data=json.loads(payload)
            chunk = data['chunk']
            proposal = decode_chunk(chunk) if isinstance(chunk, str) else chunk_from_json_value(chunk)
            now=time.monotonic_ns()  # A plan can be published during the SHM read.
            if data.get('deployment_contract')!=wire_contract or data.get('state_valid') is not True or type(data.get('state_sampled_ns')) is not int or not 0<=data['state_sampled_ns']<=data['produced_ns']:raise ValueError('plan deployment/state timestamp mismatch')
            action_anchor_ns=data['action_anchor_ns']
            if (data['target_version']!=config.target_version or type(action_anchor_ns) is not int
                    or not 0<=data['observation_capture_ns']<=action_anchor_ns<=data['produced_ns']<=now):
                raise ValueError('stale/future plan binding')
            if getattr(states,'timestamps',None) is not None and data['state_sampled_ns']>action_anchor_ns:
                raise ValueError('plan uses state newer than its observation')
            if now-data['observation_capture_ns']>=config.deadman_ms*1_000_000:
                _emit(events,'actuator','stale_observation',capture_age_ms=(now-data['observation_capture_ns'])/1e6,produced_age_ms=(now-data['produced_ns'])/1e6)
                backend.stop('stale_observation');stop.set();break
            live_instruction=_instruction(instructions,now)
            stale_instruction=(data['instruction_version']!=live_instruction['instruction_version'] or data['goal_text']!=live_instruction['goal_text'])
            phase=None
            if (not stale_instruction and config.timing_policy=='live_suffix' and current is not None
                    and live_instruction['instruction_version']==current_instruction and live_instruction['goal_text']==current_goal
                    and now-last_plan<config.deadman_ms*1_000_000):
                # A replacement erases the current queue. Service its due input
                # through the usual safety gates before validating the new suffix.
                if not _running(stop):break
                if backend.tick() is False:raise RuntimeError('actuator safety gate stopped')
                ticked=True
                now=time.monotonic_ns()
                live_instruction=_instruction(instructions,now)
                stale_instruction=(data['instruction_version']!=live_instruction['instruction_version']
                                   or data['goal_text']!=live_instruction['goal_text'])
            model_start=data.get('model_started_ns')
            timing=dict(frame_seq=data['frame_seq'],anchor_to_actuator_ns=now-action_anchor_ns,
                        start_to_actuator_ns=now-model_start if type(model_start) is int else None)
            if stale_instruction:_emit(events,'actuator','stale_instruction')
            else:
                try:phase,phase_ns=plan_phase(proposal,data['observation_capture_ns'],now,deadman_ms=config.deadman_ms,timing_policy=config.timing_policy,plan_lead_ms=config.plan_lead_ms,action_anchor_ns=action_anchor_ns)
                except ValueError as error:
                    if str(error)=='expired_horizon' and config.timing_policy=='live_suffix':
                        _emit(events,'actuator','expired_horizon_dropped',**timing)
                    else:
                        _emit(events,'actuator',str(error));backend.stop(str(error));stop.set();break
            forecast_start = data.get('forecast_start_index')
            if phase is not None and forecast_start is not None and phase != forecast_start:
                _emit(events, 'actuator', 'plan_dropped', reason='forecast_phase_missed',
                      forecast_start_index=forecast_start, eligible_index=phase, **timing)
                phase = None
            submit_options = {}
            if phase is not None and forecast_start is not None:
                submit_options['observed_buttons'] = data['observed_buttons']
                if data.get('observed_motion') is not None:
                    submit_options['observed_motion'] = data['observed_motion']
                if data.get('boundary_releases') is not None:
                    submit_options['boundary_releases'] = data['boundary_releases']
            if phase is not None and not backend.submit_plan(proposal,anchor_ms=(action_anchor_ns+999_999)//1_000_000,start_index=phase,**submit_options):
                reason=getattr(backend,'last_rejection',None)
                if config.timing_policy=='live_suffix' and getattr(backend,'last_rejection_transient',False) is True:
                    _emit(events,'actuator','plan_dropped',reason=reason,**timing);phase=None
                else:raise RuntimeError('actuator rejected plan')
            if phase is not None:
                current_goal=data['goal_text']
                _emit(events,'actuator','phase',skipped=phase,skipped_expired_edges=sum(bool(any(s.commands) or s.wheel_y or s.text) for s in proposal.steps[:phase]),anchor_ns=action_anchor_ns,next_ns=phase_ns,**timing)
                current=proposal;current_instruction=data['instruction_version'];last_plan=min(data['produced_ns'],data['observation_capture_ns']);counters[2]+=1
                _emit(events,'actuator','replace',plan_seq=seq,frame_seq=data['frame_seq'],chunk_id=proposal.chunk_id)
                for index in range(phase,proposal.commit_prefix):
                    counters[3]+=1;_emit(events,'actuator','step',status='scheduled',chunk_id=proposal.chunk_id,step_id=proposal.steps[index].step_id,index=index,scheduled_ns=action_anchor_ns+index*config.period_ns,action_anchor_ns=action_anchor_ns,observation_capture_ns=data['observation_capture_ns'])
            seen=seq  # A dropped proposal still services the prior executor queue below.
        if ready.is_set() and last_plan is None:last_plan=now
        if last_plan is not None and now-last_plan>=config.deadman_ms*1_000_000:
            _emit(events,'actuator','deadman');backend.stop('deadman');stop.set();break
        if not ticked and backend.tick() is False:raise RuntimeError('actuator safety gate stopped')
        snapshot=_actuator_snapshot(backend)
        if now>=next_hud_ns:
            state=snapshot.state
            _emit(events,'actuator','snapshot',held=list(state.held),motion=list(state.last_executed[:2]),sampled_ns=snapshot.sampled_ns,action_format=getattr(state,'action_format','action-v1'))
            next_hud_ns=now+config.period_ns
        _publish_state(states,snapshot)
        stop.wait(.003)


@contextmanager
def _timer_period():
    """Best-effort1ms Windows child timer; every successful request is paired.

    No effect on non-Windows or when WinMM refuses the requested period.
    Scope includes backend and SHM cleanup; no request is made at import time.
    """
    acquired=None
    if os.name=='nt':
        try:
            api=C.WinDLL('winmm')
            for fn in (api.timeBeginPeriod,api.timeEndPeriod):fn.argtypes=[C.c_uint];fn.restype=C.c_uint
            if api.timeBeginPeriod(1)==0:acquired=api
        except OSError:pass
    try:yield acquired is not None
    finally:
        if acquired is not None:acquired.timeEndPeriod(1)


def _child(role,spec,config,slots,stop,ready,cleanup_ack,events,counters,policy_ready=None,armed=False):
    with _timer_period():
        backend=None
        try:
            if role=='actuator' and policy_ready is not None:
                while not policy_ready.is_set() and _running(stop):stop.wait(.003)
                if not _running(stop):return
            internal={'learned_artifact_ready':True} if role=='actuator' and armed else {}
            backend=spec.create(**internal);_emit(events,role,'started')
            if role=='actuator':
                configure=getattr(backend,'configure_timing',None)
                if configure is not None:configure(config.timing_policy)
                elif config.timing_policy=='live_suffix':raise ValueError('live_suffix backend must implement configure_timing')
            if role=='model' and policy_ready is not None:
                if getattr(getattr(backend,'policy',None),'pen_enabled',False):raise PermissionError('async pen execution is unavailable; use offline policy API')
                if armed:
                    if getattr(backend,'validated_artifact',False) is not True:raise ValueError('armed runtime requires validated learned artifact')
                    config.checked_deployment.match(getattr(backend,'deployment_contract',None))
                policy_ready.set()
            {'capture':_capture_loop,'model':_model_loop,'actuator':_actuator_loop}[role](backend,config,slots,stop,ready,events,counters)
        except Exception as error:
            _emit(events,role,'error',error=type(error).__name__,message=str(error));stop.set()
        finally:
            if backend is not None:
                try:
                    if role=='actuator':backend.stop('shutdown')
                    cleaned=backend.close()
                    if role=='actuator' and cleaned is True:cleanup_ack.set()
                    _emit(events,role,'closed',cleanup_confirmed=role=='actuator' and cleaned is True)
                except Exception as error:_emit(events,role,'cleanup_error',message=str(error))
            stop.set()
            for slot in slots:slot.close()
            parent=mp.parent_process()
            if parent is not None and not parent.is_alive():events.cancel_join_thread()


class AsyncPipeline:
    """Real three-process entrypoint; caller explicitly supplies backend factories."""
    def __init__(self,capture,policy,actuator,*,config=None,event_listener=None):
        self.event_listener=event_listener
        self.config=config or AsyncConfig();self.context=mp.get_context('spawn')
        from pathlib import Path
        if type(actuator.kwargs.get('allow_os_input',False)) is not bool or 'learned_artifact_ready' in actuator.kwargs:raise ValueError('invalid actuator authority configuration')
        self.armed=actuator.kwargs.get('allow_os_input') is True
        contract=self.config.checked_deployment
        if self.armed:
            if contract is None:raise ValueError('armed runtime requires deployment contract')
            contract.require_native()
            artifact=policy.kwargs.get('policy_checkpoint')
            if not artifact or not Path(artifact).is_file():raise ValueError('armed runtime requires learned policy_checkpoint')
        if contract is not None:
            if policy.kwargs.get('action_format','action-v1')!=contract.action_format or policy.kwargs.get('action_profile','ui_client_px')!=contract.action_profile:raise ValueError('policy/deployment format/profile mismatch')
            from ..core.action_v2 import MotionSpec, motion_config_kwargs
            motion = policy.kwargs.get('motion')
            if motion is not None and MotionSpec(**motion_config_kwargs(motion)) != contract.motion:
                raise ValueError('policy/deployment MotionSpec mismatch')
            if 'binding' in actuator.kwargs:
                actuator=replace(actuator,kwargs=dict(actuator.kwargs,
                    binding=contract.match_actuator_motion(actuator.kwargs['binding'])))
            updated=[]
            for spec in (capture,policy,actuator):
                kw=dict(spec.kwargs)
                if kw.get('deployment_contract') is not None:contract.match(kw['deployment_contract'])
                kw['deployment_contract']=contract.to_dict();updated.append(BackendSpec(spec.factory,kw))
            capture,policy,actuator=updated
        from .async_backends import WindowCaptureSource,HNetPolicyBackend,SafeActuatorBackend
        self.specs=dict(capture=capture,model=policy,actuator=actuator)
        frame_size=(self.config.height,self.config.width)
        for role,factory in (('capture',WindowCaptureSource),('model',HNetPolicyBackend)):
            spec=self.specs[role]
            if spec.factory not in (factory,f'{factory.__module__}:{factory.__name__}'):continue
            supplied=spec.kwargs.get('frame_size')
            if supplied is not None and tuple(supplied)!=frame_size:raise ValueError('backend/runtime frame size mismatch')
            self.specs[role]=replace(spec,kwargs=dict(spec.kwargs,frame_size=frame_size))
        self.policy_ready=SharedSignal(self.context)
        self.stop_event=SharedSignal(self.context);self.ready=SharedSignal(self.context);self.cleanup_ack=SharedSignal(self.context);self.events=self.context.Queue(maxsize=256)
        self.counters=self.context.Array('Q',4,lock=False);self.history=deque(maxlen=256)
        self.slots=[];self.processes={};self.closed=False
        self._terminated=set();self._killed=set()
        try:
            self.slots.append(SharedFrameRing(self.config,self.context))
            self.slots.append(SharedLatest(65536,self.context))
            # At the actuator's 3ms publication cadence, 160 slots cover the
            # default deadman window without growing or queueing work.
            history=160 if contract is not None and contract.capture_target=='window_client' else 2
            native_platon = (history == 160 and policy.kwargs.get('architecture') == 'unified_platon'
                             and policy.factory in (HNetPolicyBackend, 'legamer.runtime.async_backends:HNetPolicyBackend')
                             and actuator.factory in (SafeActuatorBackend, 'legamer.runtime.async_backends:SafeActuatorBackend'))
            # Native Platon commits physical steps with a short numeric ID.
            # Custom producers can publish much longer IDs or text.
            self.slots.append(SharedLatest(8192 if native_platon else 16384, self.context, history=history))
            self.slots.append(SharedLatest(16384,self.context))
        except BaseException:
            for slot in self.slots:slot.close(unlink=True)
            raise
        from .instruction_slot import InstructionSlot
        self.instructions=InstructionSlot(default_ttl_ns=self.config.instruction_ttl_ns)
        self.instructions.version=self.config.instruction_version
        self.set_instruction(self.config.goal_text,source=self.config.goal_source)
        self.shared_names=tuple(slot.name for slot in self.slots)
    def set_instruction(self,text,*,source='user',ttl_ns='default',now_ns=None):
        now=time.monotonic_ns() if now_ns is None else now_ns
        if not isinstance(text,str) or len(text.encode('utf8'))>4096:raise ValueError('bounded instruction text required')
        if text:self.instructions.inject(text,source=source,now_ns=now,ttl_ns=ttl_ns)
        else:self.instructions.complete()
        self.slots[3].write(json.dumps(self.instructions.snapshot(now),allow_nan=False).encode())
        return self.instructions.version

    def start(self):
        if self.closed or self.processes:raise RuntimeError('pipeline already started or closed')
        try:
            for role in ('actuator','capture','model'):
                process=self.context.Process(target=_child,args=(role,self.specs[role],self.config,self.slots,self.stop_event,self.ready,self.cleanup_ack,self.events,self.counters,self.policy_ready,self.armed),name='legamer-'+role)
                process.start();self.processes[role]=process
        except BaseException:self.stop();raise
        return self
    def _drain(self):
        while True:
            try:
                event=self.events.get_nowait();self.history.append(event)
                if self.event_listener is not None:self.event_listener(event)
            except queue.Empty:break
    def wait(self,timeout):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline and not self.stop_event.is_set():
            self._drain()
            if any(p.exitcode is not None for p in self.processes.values()):self.stop_event.set();break
            self.stop_event.wait(self.config.tuning.runtime_wait_poll_ms/1000)
        return self.stop()
    def request_stop(self,reason='stopped'):
        """Nonblocking host/tray handoff to the existing actuator stop signal."""
        self.stop_event.set()
    def stop(self):
        if self.closed:return self.result
        self.stop_event.set()
        if not self._terminated:
            deadline=time.monotonic()+self.config.join_timeout_s
            while any(p.is_alive() for p in self.processes.values()) and time.monotonic()<deadline:
                self._drain()
                for process in self.processes.values():process.join(.01)
        for role,process in self.processes.items():
            if role not in self._terminated and process.is_alive():
                process.terminate()
                self._terminated.add(role)
        for process in self.processes.values():process.join(.5)
        for role,process in self.processes.items():
            if role not in self._killed and process.is_alive():
                process.kill()
                self._killed.add(role)
        for role in self._killed:self.processes[role].join(.5)
        remaining=[role for role,process in self.processes.items() if process.is_alive()]
        if remaining:raise RuntimeError('workers still alive; shared memory retained: '+', '.join(remaining))
        # Terminating a multiprocessing Queue writer can leave a partial frame.
        if not self._terminated and all(p.exitcode==0 for p in self.processes.values()):self._drain()
        for slot in self.slots:slot.close(unlink=True)
        self.events.close();self.events.join_thread();self.closed=True
        self.result=dict(captured=self.counters[0],inferences=self.counters[1],replacements=self.counters[2],steps=self.counters[3],
                         terminated=[r for r in self.processes if r in self._terminated],
                         killed=[r for r in self.processes if r in self._killed],exitcodes={r:p.exitcode for r,p in self.processes.items()},events=list(self.history),
                         cleanup_confirmed=self.cleanup_ack.is_set(),shared_names=self.shared_names)
        return self.result
    def __enter__(self):return self.start()
    def __exit__(self,*exc):self.stop()


def main():
    import argparse
    from contextlib import nullcontext
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);parser.add_argument('--seconds',type=float,default=10.);parser.add_argument('--hud',action='store_true',help='Capture-excluded inference goal/text/input overlay')
    parser.add_argument('--timing-log',type=Path,help='Write model and actuator timing events as JSONL (new file)')
    args=parser.parse_args();data=json.loads(Path(args.config).read_text(encoding='utf8'))
    if not 0<args.seconds<=3600:parser.error('seconds must be in(0,3600]')
    specs=[BackendSpec(**data[name]) for name in ('capture','policy','actuator')]
    with args.timing_log.open('x',encoding='utf-8') if args.timing_log else nullcontext() as log:
        def record(event):
            if (event['role'],event['kind']) in (
                ('model','plan'),('model','plan_out_of_bounds'),('actuator','phase'),('actuator','expired_horizon_dropped'),
                ('actuator','plan_dropped'),
            ):
                log.write(json.dumps({key:value for key,value in event.items() if key!='reason'})+'\n')
        runtime=AsyncPipeline(*specs,config=AsyncConfig(**data.get('runtime',{})),event_listener=record if log else None)
        try:
            runtime.start()
            if args.hud:
                from ..ui.inference_hud import run_inference_hud
                result=run_inference_hud(runtime,args.seconds)
            else:result=runtime.wait(args.seconds)
            print(json.dumps(result,indent=2))
        finally:runtime.stop()

if __name__=='__main__':main()
