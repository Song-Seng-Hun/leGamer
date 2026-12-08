"""Spawned Capture/Model/Actuator runtime with bounded latest-wins shared memory.

No model, torch, capture API or input driver is loaded by importing this module.
Factories are constructed inside their owning child. CLI config is host-owned.
"""
from collections import deque
from dataclasses import dataclass,field,asdict,replace
import importlib,json,multiprocessing as mp,queue,struct,time
from multiprocessing.shared_memory import SharedMemory
from typing import Protocol
import numpy as np
from ..core.frame_stack import RecentFrameStack,FRAME_PERIOD_NS
from ..core.codec import ActionState,ActionChunk,encode_chunk,decode_chunk
from .chunk_runner import ChunkExecutionController


class CaptureSource(Protocol):
    def capture(self): ...
    def close(self): ...

class PolicyBackend(Protocol):
    def prewarm(self,sample): ...
    def predict_chunk(self,sample,*,commit_prefix): ...
    def close(self): ...

class ActuatorBackend(Protocol):
    def state(self): ...
    def execute_step(self,step,plan,*,start_ms): ...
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
    width:int=256
    height:int=256
    frame_stack:int=4
    period_ns:int=FRAME_PERIOD_NS
    horizon:int=4
    deadman_ms:int=400
    join_timeout_s:float=3.
    goal_text:str=''
    target_version:str='runtime'
    episode_id:str='runtime'
    deployment_contract:dict|None=None
    goal_source:str|None=None
    def __post_init__(self):
        if any(type(x) is not int or x<1 for x in (self.width,self.height,self.horizon,self.deadman_ms)) or self.frame_stack!=4 or self.period_ns!=FRAME_PERIOD_NS or self.horizon>8:
            raise ValueError('4-frame20Hz contract and positive dimensions/horizon/deadman required')
        if not 0<self.join_timeout_s<=30:raise ValueError('bounded positive join timeout required')
        if self.deployment_contract is not None:
            from ..core.deployment import DeploymentContract
            c=DeploymentContract.from_dict(self.deployment_contract)
            object.__setattr__(self,'deployment_contract',c.to_dict())
            if (self.height,self.width)!=c.frame_size:raise ValueError('runtime spatial recipe mismatch')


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


class SharedLatest:
    """One writer, double buffer, bounded lock waits; no frame/plan queue backlog."""
    def __init__(self,capacity,context):
        self.capacity=capacity;self.lock=context.Lock();self.sequence=context.Value('Q',0,lock=False)
        self.lengths=context.Array('I',2,lock=False)
        self._memory=SharedMemory(create=True,size=2*capacity);self.name=self._memory.name
    def __getstate__(self):return {k:v for k,v in vars(self).items() if k!='_memory'}
    def _attach(self):
        if getattr(self,'_memory',None) is None:self._memory=SharedMemory(name=self.name)
        return self._memory
    def write(self,payload):
        if len(payload)>self.capacity:raise ValueError('shared payload exceeds fixed capacity')
        if not self.lock.acquire(timeout=.1):raise TimeoutError('shared writer lock unavailable')
        try:
            seq=self.sequence.value+1;index=seq%2;start=index*self.capacity
            self._attach().buf[start:start+len(payload)]=payload;self.lengths[index]=len(payload);self.sequence.value=seq
            return seq
        finally:self.lock.release()
    def read(self,after=0):
        if not self.lock.acquire(timeout=.02):return None
        try:
            seq=self.sequence.value
            if seq<=after:return None
            index=seq%2;start=index*self.capacity
            return seq,bytes(self._attach().buf[start:start+self.lengths[index]])
        finally:self.lock.release()
    def close(self,*,unlink=False):
        memory=self._attach();memory.close();self._memory=None
        if unlink:memory.unlink()


def _emit(events,role,kind,**values):
    try:events.put_nowait(dict(role=role,kind=kind,at_ns=time.monotonic_ns(),**values))
    except queue.Full:pass  # Diagnostics only; images/plans/state use bounded SHM.


def _pack_frame(clip,**metadata):
    image=np.ascontiguousarray(clip['images'])
    info={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in clip.items() if k!='images'}
    info.update(metadata);encoded=json.dumps(info,allow_nan=False,separators=(',',':')).encode()
    return struct.pack('<I',len(encoded))+encoded+image.tobytes()


def _unpack_frame(payload,config):
    length=struct.unpack_from('<I',payload)[0]
    size=config.frame_stack*3*config.height*config.width
    if length>16380 or len(payload)!=4+length+size:raise ValueError('invalid shared frame layout')
    info=json.loads(payload[4:4+length]);info['images']=np.frombuffer(payload,offset=4+length,dtype=np.uint8).reshape(config.frame_stack,3,config.height,config.width).copy()
    for name in ('frame_ids','frame_available_ns','frame_capture_ns','frame_target_versions','frame_requested_ns','frame_sample_ns'):info[name]=tuple(info[name])
    info['frame_pad_mask']=np.array(info['frame_pad_mask'],dtype=bool);info['frame_age_ns']=np.array(info['frame_age_ns'],dtype=np.int64)
    return info


def _read_state(slot):
    item=slot.read()
    if item is None:return None
    from ..core.deployment import ActuatorSnapshot
    snapshot=ActuatorSnapshot.from_dict(json.loads(item[1]))
    if snapshot.sampled_ns>time.monotonic_ns():raise ValueError('future actuator state')
    return snapshot


def _running(stop):
    parent=mp.parent_process()
    if parent is not None and not parent.is_alive():stop.set()
    return not stop.is_set()


def _capture_loop(backend,config,slots,stop,ready,events,counters):
    frames,_,_=slots;ring=RecentFrameStack(config.frame_stack,frame_size=(config.height,config.width));deadline=time.monotonic_ns();seq=0
    while _running(stop):
        now=time.monotonic_ns()
        if now<deadline:
            stop.wait((deadline-now)/1e9);continue
        item=backend.capture()
        if not _running(stop):break
        if item is None:stop.set();break
        image,capture_ns,available_ns=item
        clip=ring.push(image,capture_ns=int(capture_ns),available_ns=int(available_ns),frame_seq=seq,frame_id=f'{config.episode_id}:{seq}',target_version=config.target_version)
        frames.write(_pack_frame(clip,frame_seq=seq,capture_ts_ns=int(capture_ns),dt_ms=config.period_ns/1e6,deployment_contract=config.deployment_contract))
        counters[0]+=1;seq+=1;deadline+=config.period_ns
        if deadline<time.monotonic_ns()-config.period_ns:deadline=time.monotonic_ns()+config.period_ns


def _model_loop(backend,config,slots,stop,ready,events,counters):
    frames,plans,states=slots;seen=0;previous=None
    first=None
    while first is None and _running(stop):
        first=frames.read();stop.wait(.002 if first is None else 0)
    if first is None:return
    snapshot=None
    while snapshot is None and _running(stop):
        snapshot=_read_state(states)
        if snapshot is None:stop.wait(.003)
    if snapshot is None:return
    if not snapshot.valid:raise ValueError('initial actuator state invalid')
    expected_format=getattr(backend,'action_format',None)
    if expected_format is not None and getattr(snapshot.state,'action_format','action-v1')!=expected_format:raise ValueError('initial actuator typed format mismatch')
    if config.deployment_contract is not None:
        from ..core.deployment import DeploymentContract
        c=DeploymentContract.from_dict(config.deployment_contract)
        if getattr(snapshot.state,'action_format','action-v1')!=c.action_format or snapshot.state.profile!=c.action_profile:raise ValueError('initial actuator state format/profile mismatch')
        if any(a and not b for a,b in zip(snapshot.state.supported,c.capability_limits)):raise ValueError('actuator state exceeds deployment capabilities')
    template=_unpack_frame(first[1],config)
    template.update(state=snapshot.state,state_sampled_ns=snapshot.sampled_ns,state_valid=snapshot.valid,goal_text=config.goal_text,goal_source=config.goal_source,episode_id=config.episode_id)
    backend.prewarm(template)
    if not _running(stop):return
    _emit(events,'model','prewarmed');ready.set()
    while _running(stop):
        item=frames.read(seen)
        if item is None:stop.wait(.002);continue
        seq,payload=item;sample=_unpack_frame(payload,config)
        started=time.monotonic_ns();decision=sample['decision_ns']
        dt=.05 if previous is None else max(0.,(decision-previous)/1e9)
        snapshot=_read_state(states)
        if snapshot is None:
            stop.wait(.003);continue  # Transient SHM contention retries; existing STOP/deadman bounds it.
        if not snapshot.valid:raise ValueError('actuator state invalid')
        if config.deployment_contract is not None and (getattr(snapshot.state,'action_format','action-v1')!=c.action_format or snapshot.state.profile!=c.action_profile or any(a and not b for a,b in zip(snapshot.state.supported,c.capability_limits))):raise ValueError('actuator state deployment mismatch')
        sample.update(state=replace(snapshot.state,dt=dt),state_sampled_ns=snapshot.sampled_ns,state_valid=snapshot.valid,dt_ms=dt*1000,goal_text=config.goal_text,goal_source=config.goal_source,episode_id=config.episode_id,model_started_ns=started)
        proposal=backend.predict_chunk(sample,commit_prefix=config.horizon)
        if not _running(stop):break
        if not isinstance(proposal,ActionChunk):raise ValueError('policy must return ActionChunk')
        produced=time.monotonic_ns()
        plans.write(json.dumps(dict(chunk=encode_chunk(proposal),produced_ns=produced,state_sampled_ns=sample['state_sampled_ns'],state_valid=sample['state_valid'],deployment_contract=config.deployment_contract,observation_capture_ns=sample['frame_capture_ns'][-1],frame_seq=sample['frame_seq'],target_version=config.target_version),allow_nan=False).encode())
        counters[1]+=1;seen=seq;previous=decision
        _emit(events,'model','plan',frame_seq=sample['frame_seq'],produced_ns=produced)
        after_publish=getattr(backend,'after_plan_publish',None)
        if after_publish is not None:after_publish()
        if not _running(stop):break
        talk=getattr(backend,'last_talk',None)
        if talk is not None:_emit(events,'model','talk',frame_seq=sample['frame_seq'],action_produced_ns=produced,**talk)


def _actuator_loop(backend,config,slots,stop,ready,events,counters):
    _,plans,states=slots
    runner=ChunkExecutionController(lambda *a,**k:None,commit_prefix=config.horizon)
    from ..core.deployment import ActuatorSnapshot
    initial=backend.state()
    states.write(json.dumps(ActuatorSnapshot(initial,time.monotonic_ns(),initial.cursor_position_valid or initial.profile=='game_raw_counts').to_dict(),allow_nan=False).encode())
    seen=0;current=None;last_plan=None;deadline=time.monotonic_ns()
    while _running(stop):
        now=time.monotonic_ns()
        item=plans.read(seen)
        if item is not None:
            seq,payload=item;data=json.loads(payload);proposal=decode_chunk(data['chunk'])
            now=time.monotonic_ns()  # A plan can be published during the SHM read.
            if data.get('deployment_contract')!=config.deployment_contract or data.get('state_valid') is not True or type(data.get('state_sampled_ns')) is not int or not 0<=data['state_sampled_ns']<=data['produced_ns']:raise ValueError('plan deployment/state timestamp mismatch')
            if data['target_version']!=config.target_version or not 0<=data['observation_capture_ns']<=data['produced_ns']<=now:raise ValueError('stale/future plan binding')
            if now-data['observation_capture_ns']>=config.deadman_ms*1_000_000:
                _emit(events,'actuator','stale_observation',capture_age_ms=(now-data['observation_capture_ns'])/1e6,produced_age_ms=(now-data['produced_ns'])/1e6)
                backend.stop('stale_observation');stop.set();break
            runner.replace_chunk(proposal,dict(state=backend.state(),goal_text=config.goal_text))
            current=proposal;seen=seq;last_plan=min(data['produced_ns'],data['observation_capture_ns']);counters[2]+=1
            _emit(events,'actuator','replace',plan_seq=seq,frame_seq=data['frame_seq'],chunk_id=proposal.chunk_id)
        if ready.is_set() and last_plan is None:last_plan=now
        if last_plan is not None and now-last_plan>=config.deadman_ms*1_000_000:
            _emit(events,'actuator','deadman');backend.stop('deadman');stop.set();break
        if now>=deadline:
            if runner.pending:
                step,info=runner.next_step(dict(state=backend.state(),goal_text=config.goal_text))
                # Schedule from dispatch time, after SHM/decode work. The small
                # host lead lets controller validation finish before the microstep.
                if not backend.execute_step(step,current,start_ms=(time.monotonic_ns()+999_999)//1_000_000+5):
                    runner.reject_last_step();raise RuntimeError('actuator rejected step')
                counters[3]+=1;_emit(events,'actuator','step',chunk_id=current.chunk_id,step_id=step.step_id,index=info['chunk_step_index'])
            deadline+=config.period_ns
            if deadline<now-config.period_ns:deadline=now+config.period_ns
        if backend.tick() is False:raise RuntimeError('actuator safety gate stopped')
        snapshot=backend.state()
        states.write(json.dumps(ActuatorSnapshot(snapshot,time.monotonic_ns(),snapshot.cursor_position_valid or snapshot.profile=='game_raw_counts').to_dict(),allow_nan=False).encode())
        stop.wait(.003)


def _child(role,spec,config,slots,stop,ready,cleanup_ack,events,counters,policy_ready=None,armed=False):
    backend=None
    try:
        if role=='actuator' and policy_ready is not None:
            while not policy_ready.is_set() and _running(stop):stop.wait(.003)
            if not _running(stop):return
        backend=spec.create(**({'learned_artifact_ready':True} if role=='actuator' and armed else {}));_emit(events,role,'started')
        if role=='model' and policy_ready is not None:
            if armed:
                if getattr(backend,'validated_artifact',False) is not True:raise ValueError('armed runtime requires validated learned artifact')
                from ..core.deployment import DeploymentContract
                DeploymentContract.from_dict(config.deployment_contract).match(getattr(backend,'deployment_contract',None))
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
    def __init__(self,capture,policy,actuator,*,config=None):
        self.config=config or AsyncConfig();self.context=mp.get_context('spawn')
        from pathlib import Path
        from ..core.deployment import DeploymentContract
        if type(actuator.kwargs.get('allow_os_input',False)) is not bool or 'learned_artifact_ready' in actuator.kwargs:raise ValueError('invalid actuator authority configuration')
        self.armed=actuator.kwargs.get('allow_os_input') is True
        contract=DeploymentContract.from_dict(self.config.deployment_contract) if self.config.deployment_contract is not None else None
        if self.armed:
            if contract is None:raise ValueError('armed runtime requires deployment contract')
            contract.require_native()
            artifact=policy.kwargs.get('policy_checkpoint')
            if not artifact or not Path(artifact).is_file():raise ValueError('armed runtime requires learned policy_checkpoint')
        if contract is not None:
            if policy.kwargs.get('action_format','action-v1')!=contract.action_format or policy.kwargs.get('action_profile','ui_client_px')!=contract.action_profile:raise ValueError('policy/deployment format/profile mismatch')
            from ..core.action_v2 import MotionSpec
            m=policy.kwargs.get('motion')
            if m is not None:
                m=dict(m);m['axis_range']=tuple(m.get('axis_range',(256.,256.)))
                if MotionSpec(**m)!=contract.motion:raise ValueError('policy/deployment MotionSpec mismatch')
            if 'binding' in actuator.kwargs:
                b=actuator.kwargs['binding']
                if b.get('action_format','action-v1')!=contract.action_format or b.get('profile','ui_client_px')!=contract.action_profile or tuple(b.get('axis_range',(256.,256.)))!=contract.motion.axis_range or b.get('coordinate_transform_id','client-physical:identity-v1')!=contract.motion.coordinate_transform_id:raise ValueError('actuator/deployment binding mismatch')
            updated=[]
            for spec in (capture,policy,actuator):
                kw=dict(spec.kwargs)
                if kw.get('deployment_contract') is not None:contract.match(kw['deployment_contract'])
                kw['deployment_contract']=contract.to_dict();updated.append(BackendSpec(spec.factory,kw))
            capture,policy,actuator=updated
        self.specs=dict(capture=capture,model=policy,actuator=actuator)
        self.policy_ready=SharedSignal(self.context)
        self.stop_event=SharedSignal(self.context);self.ready=SharedSignal(self.context);self.cleanup_ack=SharedSignal(self.context);self.events=self.context.Queue(maxsize=256)
        self.counters=self.context.Array('Q',4,lock=False);self.history=deque(maxlen=256)
        self.slots=[];self.processes={};self.closed=False
        try:
            for capacity in (self.config.frame_stack*3*self.config.width*self.config.height+16384,65536,16384):self.slots.append(SharedLatest(capacity,self.context))
        except BaseException:
            for slot in self.slots:slot.close(unlink=True)
            raise
        self.shared_names=tuple(slot.name for slot in self.slots)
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
            try:self.history.append(self.events.get_nowait())
            except queue.Empty:break
    def wait(self,timeout):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline and not self.stop_event.is_set():
            self._drain()
            if any(p.exitcode is not None for p in self.processes.values()):self.stop_event.set();break
            self.stop_event.wait(.01)
        return self.stop()
    def request_stop(self,reason='stopped'):
        """Nonblocking host/tray handoff to the existing actuator stop signal."""
        self.stop_event.set()
    def stop(self):
        if self.closed:return self.result
        self.stop_event.set();deadline=time.monotonic()+self.config.join_timeout_s;terminated=[]
        while any(p.is_alive() for p in self.processes.values()) and time.monotonic()<deadline:
            self._drain()
            for process in self.processes.values():process.join(.01)
        for role,process in self.processes.items():
            if process.is_alive():process.terminate();terminated.append(role)
        for process in self.processes.values():process.join(.5)
        self._drain()
        for slot in self.slots:slot.close(unlink=True)
        self.events.close();self.events.join_thread();self.closed=True
        self.result=dict(captured=self.counters[0],inferences=self.counters[1],replacements=self.counters[2],steps=self.counters[3],
                         terminated=terminated,exitcodes={r:p.exitcode for r,p in self.processes.items()},events=list(self.history),
                         cleanup_confirmed=self.cleanup_ack.is_set(),shared_names=self.shared_names)
        return self.result
    def __enter__(self):return self.start()
    def __exit__(self,*exc):self.stop()


def main():
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);parser.add_argument('--seconds',type=float,default=10.)
    args=parser.parse_args();data=json.loads(Path(args.config).read_text(encoding='utf8'))
    if not 0<args.seconds<=3600:parser.error('seconds must be in(0,3600]')
    specs=[BackendSpec(**data[name]) for name in ('capture','policy','actuator')]
    runtime=AsyncPipeline(*specs,config=AsyncConfig(**data.get('runtime',{})))
    try:runtime.start();print(json.dumps(runtime.wait(args.seconds),indent=2))
    finally:runtime.stop()

if __name__=='__main__':main()
