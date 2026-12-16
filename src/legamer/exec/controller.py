"""Host-bound execution over the existing pure VirtualExecutor compiler."""
from dataclasses import dataclass
from uuid import uuid4
import copy,math,queue,threading,os,time
from collections import deque
from ..core.codec import VirtualExecutor,ActionState,ActionChunk,ActionConflict,CHANNELS,MOTION,PROFILE
from ..core.schema import ExecutionReceipt
from .driver import TAG
from .ledger import ReceiptLedger
from ..core.action_v2 import ActionStateV2,ActionChunkV2,MotionSpec,create_executor,quantize_motion,button_state_stamp,client_pixel_position,client_pixel_target
from ..core.action_registry import CHANNELS_V2,MOUSE_V2

@dataclass(frozen=True)
class IntentBinding:
    hwnd:int
    pid:int
    geometry:tuple
    obs_id:str
    lease_until_ms:int
    profile:str=PROFILE
    source:str='screen'
    target:str='ui'
    action_format:str='action-v1'
    coordinate_transform_id:str='client-physical:identity-v1'
    axis_range:tuple=(256.,256.)


class SafeExecutionController:
    def __init__(self,binding,*,backend,clock,driver,allow_os_input=False,state=None,allowed=None,
                 ledger=None,effect_callback=None,max_lateness_ms=30,autostart=False,timing_policy="strict",motion_interp="off",interp_substeps=10):
        if timing_policy not in ('strict','live_suffix'):raise ValueError('unknown timing policy')
        self.timing_policy=timing_policy;self.last_rejection=None;self.last_rejection_transient=False
        if type(max_lateness_ms) is not int or max_lateness_ms<0:raise ValueError('invalid lateness budget')
        if binding.action_format not in ('action-v1','action-v2'):raise ValueError('unknown action format')
        if motion_interp not in ('off','pchip') or (motion_interp=='pchip' and (binding.action_format!='action-v2' or type(interp_substeps) is not int or not 1<=interp_substeps<=25)):raise ValueError('pchip requires action-v2 and1..25 substeps')
        self.motion_interp=motion_interp;self.interp_substeps=interp_substeps;self._last_motion_delta=None
        self.is_v2=binding.action_format=='action-v2';self.channels=CHANNELS_V2 if self.is_v2 else CHANNELS
        self.carry=(0.,0.);self.motion=None;self.completed_steps=deque(maxlen=4)
        if self.is_v2:
            game=binding.profile=='game_raw_counts'
            self.motion=MotionSpec('GAME_RAW_COUNTS' if game else 'UI_PIXEL','raw_count' if game else 'physical_px',tuple(binding.axis_range),binding.coordinate_transform_id)
            if self.motion.profile!=binding.profile:raise ValueError('binding motion profile mismatch')
            if game and (not callable(getattr(driver,'move_relative',None)) or (driver.kind=='win32' and 'GAME_RAW_COUNTS' not in getattr(driver,'motion_profiles',()))):raise ValueError('native GAME_RAW_COUNTS execution unsupported; explicit relative backend required')
            if driver.kind=='win32' and getattr(driver,'motion_profile',None)!=self.motion.motion_profile:raise ValueError('native driver/binding motion profile mismatch')
        elif binding.profile!=PROFILE:raise ValueError('only ui_client_px is supported')
        if getattr(driver,'action_format','action-v1')!=binding.action_format:raise ValueError('driver/controller action format mismatch')
        if binding.hwnd<=0 or binding.pid<=0 or not binding.obs_id or type(binding.lease_until_ms) is not int:raise ValueError('invalid host binding')
        if driver.kind=='win32' and allow_os_input is not True:raise PermissionError('controller requires allow_os_input=True')
        if binding.lease_until_ms<=clock.now_ns()//1_000_000:raise ValueError('host lease already expired')
        if driver.owned:raise ValueError('driver already owns inputs')
        if driver.kind=='win32' and (driver.hwnd,driver.pid,driver.geometry)!=(binding.hwnd,binding.pid,binding.geometry):raise ValueError('driver/host target mismatch')
        self.binding=binding;self.backend=backend;self.clock=clock;self.driver=driver
        state=state or (ActionStateV2(profile=binding.profile) if self.is_v2 else ActionState())
        if type(state) is not (ActionStateV2 if self.is_v2 else ActionState) or len(state.held)!=len(self.channels):raise ValueError(f'{len(self.channels)}-channel controller/state format mismatch')
        if state.profile!=binding.profile:raise ValueError('controller/state profile mismatch')
        host_allowed=tuple(allowed if allowed is not None else [True]*len(self.channels))
        if len(host_allowed)!=len(self.channels) or any(type(x) is not bool for x in host_allowed) or len(driver.supported)!=len(self.channels):raise ValueError(f'{len(self.channels)}-channel allowed mask required')
        mask=tuple(a and b for name,a,b in zip(self.channels,host_allowed,driver.supported))
        if any(state.owned):raise ValueError('cannot restore OS-owned holds without a live driver ledger')
        self.foreign={self.channels[i] for i,h in enumerate(state.held) if h};driver.foreign.update(self.foreign)
        if len(state.held)!=len(self.channels):raise ValueError('controller/state action format mismatch')
        options=dict(state=state,source=binding.source,target=binding.target,obs_id=binding.obs_id,lease_until_ms=binding.lease_until_ms,allowed=mask)
        self.core=create_executor(motion=self.motion,**options) if self.is_v2 else VirtualExecutor(profile=binding.profile,**options)
        self.cursor=(state.cursor_uv[0]*(binding.geometry[0]-1),state.cursor_uv[1]*(binding.geometry[1]-1))
        if self.is_v2:
            if binding.profile=='ui_client_px' and not state.cursor_position_valid:raise ValueError('v2 UI execution requires an observed cursor')
            self.cursor=client_pixel_position(state.cursor_uv, *binding.geometry[:2])
        self.ledger=ledger or ReceiptLedger();self.session_id=uuid4().hex;self.active_id=None;self.reason=None;self.channel_owners={};self.stopped=threading.Event()
        from .spline import AbortEvent
        self.max_lateness_ms=max_lateness_ms;self.lock=threading.RLock();self.stop_event=AbortEvent();self.closed=False
        self.stop_reason='stopped';driver.cancel_event=self.stop_event;self.effects=effect_callback
        self.effect_queue=queue.Queue(maxsize=128);self.pending_effects={};self.effect_thread=None
        if effect_callback is not None:
            self.effect_thread=threading.Thread(target=self._effect_loop,daemon=True,name='legamer-effects');self.effect_thread.start()
        self.stop_thread=threading.Thread(target=self._stop_loop,daemon=True,name='legamer-priority-stop');self.stop_thread.start()
        self.tick_thread=None
        if autostart:
            self.tick_thread=threading.Thread(target=self._tick_loop,daemon=True,name='legamer-exec');self.tick_thread.start()
    def start(self):
        with self.lock:
            if self.closed or self.stop_event.is_set():raise RuntimeError('controller stopped')
            if self.tick_thread is not None:raise RuntimeError('controller already running')
            self.tick_thread=threading.Thread(target=self._tick_loop,daemon=True,name='legamer-exec');self.tick_thread.start()
    def _now(self):return self.clock.now_ns()//1_000_000

    def _tap_lateness_ms(self):
        return self.max_lateness_ms if self.is_v2 and self.timing_policy == 'live_suffix' else 0
    def _record(self,status,proposal,*,accepted=None,reason=None,calls=(),steps=(),effect=None):
        receipt=ExecutionReceipt(uuid4().hex,self.session_id,proposal,status,self.clock.now_ns(),
            tuple(steps),reason,accepted=accepted,driver_calls=tuple(calls),observed_effect=effect,driver_kind=self.driver.kind)
        try:self.ledger.append(receipt)
        except (OSError,RuntimeError) as error:
            self.ledger.errors.append(str(error));self.request_stop('receipt_error')
    def _gate(self,chunk=None):
        if self.reason:return self.reason
        if self.stop_event.is_set():return self.stop_reason
        if self._now()>=min(self.binding.lease_until_ms,self.core.lease_until_ms):return 'lease_expired'
        current=self.backend.status(self.binding.hwnd);reason=current.rejection(self.binding.pid)
        if reason:return reason
        if current.geometry!=self.binding.geometry:return 'geometry_changed'
        if self.ledger.errors:return 'receipt_error'
        if chunk is not None:
            if self.is_v2 and (chunk.motion!=self.motion or chunk.profile!=self.binding.profile):return 'motion_contract_mismatch'
            if self.is_v2 and any(c and not a for st in chunk.steps[:chunk.commit_prefix] for c,a in zip(st.commands,self.core.allowed)):return 'disallowed_channel'
            if chunk.obs_id!=self.core.obs_id:return 'stale_obs'
            if (chunk.profile,chunk.source,chunk.target)!=(self.binding.profile,self.binding.source,self.binding.target):return 'stale_binding'
            if chunk.lease_until_ms>min(self.binding.lease_until_ms,self.core.lease_until_ms):return 'lease_extension'
            if chunk.available_at_ms>self._now():return 'future_proposal'
            if chunk.start_ms<self._now():return 'late_chunk'
            if any(chunk.start_ms+s.offset_ms>=chunk.lease_until_ms for s in chunk.steps[:chunk.commit_prefix]):return 'lease_expired'
        return None
    def _cancel(self,reason,*,terminal=True):
        self.carry=(0.,0.);self._last_motion_delta=None
        first=self.reason is None
        if terminal:
            if first:self.reason=reason
            self.stop_event.set();self.core.hard_cancel(reason)
        else:
            self.core._queue=[];self.core._release_all_owned()
        self.completed_steps.clear()
        result=self.driver.release_channels(tuple(self.driver.owned),foreign=tuple(self.foreign))
        owners={self.channel_owners.get(call['channel'],self.active_id) for call in result.calls}
        for owner in owners:
            if owner:self._record('executed',owner,accepted=True,reason='owned_cleanup:'+reason,
                calls=tuple(c for c in result.calls if self.channel_owners.get(c['channel'],self.active_id)==owner))
        if self.active_id and (result.pending or result.transferred or result.errors):
            self._record('effect',self.active_id,accepted=True,reason='cleanup_pending' if result.pending else 'ownership_transferred',
                effect=dict(pending_cleanup=result.pending,transferred=result.transferred,errors=result.errors))
        for channel in tuple(self.channel_owners):
            if channel not in self.driver.owned:self.channel_owners.pop(channel)
        if first and self.active_id:self._record('dropped',self.active_id,accepted=True,reason=reason)
        if not terminal and (result.pending or result.errors or result.transferred):
            self.reason='cleanup_incomplete';self.stop_event.set();self.core._closed=True;terminal=True
        if terminal:self.stopped.set()
        return result
    def complete_plan(self,reason='instruction_changed'):
        """Release this plan's owned effects without clearing any STOP latch."""
        with self.lock:
            if self.closed or self.stop_event.is_set():return False
            self._cancel(reason,terminal=False)
            return not self.stop_event.is_set() and not self.driver.owned

    def confirmed_step(self,now_ns):
        with self.lock:
            return next((s for at,s in reversed(self.completed_steps) if at+50_000_000<=now_ns<at+100_000_000),None)

    @property
    def pending_cleanup(self):return tuple(sorted(self.driver.owned))
    def request_stop(self,reason='stopped'):
        self.stop_reason=reason;self.stop_event.set()  # No capture, callback, filesystem or controller lock.
    def _stop_loop(self):
        self.stop_event.wait()
        with self.lock:
            if not self.closed:self._cancel(self.stop_reason)
    def _tick_loop(self):
        try:
            while not self.stop_event.wait(.005):self.tick()
        except Exception as error:
            with self.lock:self._cancel('runtime_error:'+type(error).__name__)
    def stop(self,reason='stopped'):
        self.request_stop(reason)
        with self.lock:return self._cancel(reason)
    def notify_user_input(self,*,channel=None,cursor=None,extra_info=None):
        if extra_info==TAG:return False
        if cursor is not None and channel is None:
            expected=getattr(self.driver,'expected_positions',[self.cursor])
            if any(math.dist(cursor,p)<=1. for p in expected):return False
        if channel is not None:
            if channel not in self.channels:raise ValueError('unknown foreign channel')
            self.foreign.add(channel);self.driver.foreign.add(channel)
        self.request_stop('takeover')
        return True
    def _physical_takeover(self):
        sample=self.driver.physical_snapshot()
        if sample is None:return None
        if sample['escape']:return 'stopped'
        new=sample['held']-self.driver.owned-self.foreign
        if new:self.foreign.update(new);self.driver.foreign.update(new);return 'takeover'
        if self.binding.profile=='game_raw_counts':return None
        position=sample['cursor'];expected=getattr(self.driver,'expected_positions',[self.cursor])
        if position is None or not any(math.dist(position,p)<=1. for p in expected):return 'takeover'
        if expected and math.dist(position,expected[-1])<=1.:self.driver.expected_positions=[expected[-1]]
        return None
    def update_observation(self,obs_id):
        """Host-only invalidation; a fresh controller/lease is required after it."""
        if not isinstance(obs_id,str) or not obs_id:raise ValueError('host observation ID required')
        with self.lock:
            if obs_id!=self.core.obs_id:
                self.core.obs_id=obs_id;self._cancel('stale_obs')
    def submit(self,chunk,*,skipped_prefix=False,observed_buttons=None,observed_motion=None,boundary_releases=None):
        self.last_rejection=None;self.last_rejection_transient=False
        if type(chunk) is not (ActionChunkV2 if self.is_v2 else ActionChunk):
            with self.lock:self._cancel('invalid_proposal')
            return False
        with self.lock:
            if self.closed:return False
            self._record('proposed',chunk.chunk_id)
            try:reason=self._gate(chunk)
            except (OSError,ActionConflict) as error:reason='driver_error:'+str(error)
            if reason is None and self.driver.dry_run:reason='dry_run'
            if reason is None and observed_buttons is not None:
                if (not self.is_v2 or type(observed_buttons) is not str or len(observed_buttons) != len(self.channels)
                        or any(digit not in '01234567' for digit in observed_buttons)):
                    reason = 'invalid_button_snapshot'
                elif self.timing_policy == 'live_suffix' and any(any(step.commands) for step in chunk.steps[:chunk.commit_prefix]):
                    current = button_state_stamp(self.core.held, self.core.owned,
                                                 (i in self.core._pending for i in range(len(self.channels))))
                    if observed_buttons != current:
                        reason = 'stale_button_state'
            if reason is None and observed_motion is not None:
                width, height = self.binding.geometry[:2]
                if (not self.is_v2 or self.binding.profile != 'ui_client_px'
                        or type(observed_motion) not in (list, tuple) or len(observed_motion) != 4
                        or any(type(v) is not int or not 0 <= v < bound
                               for v, bound in zip(observed_motion[:2], (width, height)))
                        or any(type(v) not in (float, int) or not -.5 <= v <= .5 for v in observed_motion[2:])):
                    reason = 'invalid_motion_snapshot'
                elif (self.timing_policy == 'live_suffix'
                      and tuple(observed_motion) != (*self.cursor, *self.carry)
                      and any(step.dx or step.dy for step in chunk.steps[:chunk.commit_prefix])):
                    reason = 'stale_motion_state'
            if reason is None and boundary_releases is not None and (
                    not self.is_v2 or self.binding.profile != 'ui_client_px' or self.timing_policy != 'live_suffix'
                    or type(boundary_releases) not in (list, tuple) or len(boundary_releases) > len(self.channels)
                    or any(type(i) is not int or not 0 <= i < len(self.channels) for i in boundary_releases)):
                reason = 'invalid_boundary_cleanup'
            if reason is None:
                try:
                    # Keep live state and pending input cleanup, but start the forecast's audit list empty.
                    forecast=copy.deepcopy(self.core,{id(self.core.history):[]})
                    forecast.submit(chunk, boundary_releases=boundary_releases)
                    tap_lateness = self._tap_lateness_ms()
                    last_due = chunk.start_ms + chunk.steps[chunk.commit_prefix-1].offset_ms
                    effects=forecast.advance(last_due + tap_lateness, tap_lateness_ms=tap_lateness)
                    x,y=self.cursor;w,h,_,_=self.binding.geometry;forecast_carry=self.carry
                    for e in effects:
                        if e.kind=='text':raise ActionConflict('unsupported_text')
                        if e.kind=='move':
                            delta,forecast_carry=quantize_motion(e.value,forecast_carry) if self.is_v2 else (e.value,forecast_carry)
                            if self.binding.profile=='game_raw_counts':continue
                            x, y = client_pixel_target((x, y), delta, w, h)
                except ActionConflict as error:reason='disallowed_channel' if 'unsupported channel' in str(error) else str(error)
            if reason is not None:
                self._record('accepted',chunk.chunk_id,accepted=False,reason=reason)
                self.last_rejection=reason
                legality=any(reason.startswith(prefix) for prefix in ('click requires released channel:', 'tap pending:', 'modifier release pending', 'cannot release foreign hold', 'ambiguous modifier tap chord'))
                transient=self.timing_policy=='live_suffix' and (reason in ('late_chunk', 'stale_button_state', 'stale_motion_state') or (skipped_prefix and legality))
                self.last_rejection_transient=transient
                if reason!='dry_run' and not transient:self._cancel(reason)
                return False
            self.core.submit(chunk, boundary_releases=boundary_releases);self.active_id=chunk.chunk_id
            self._record('accepted',chunk.chunk_id,accepted=True);return True
    def _emit_effect(self,proposal,steps):
        if self.effects is None:self._record('effect',proposal,accepted=True,effect=None);return
        key=uuid4().hex;self.pending_effects[key]=(proposal,steps)
        try:self.effect_queue.put_nowait(key)
        except queue.Full:
            self.pending_effects.pop(key);self._record('effect',proposal,accepted=True,reason='effect_queue_full',effect=None)
    def _effect_loop(self):
        while not self.closed:
            key=self.effect_queue.get()
            if key is None:return
            with self.lock:
                if key not in self.pending_effects or self.closed:continue
            try:value=self.effects();error=None
            except Exception as e:value=None;error=type(e).__name__
            with self.lock:
                item=self.pending_effects.pop(key,None)
                if item is not None and not self.closed:self._record('effect',item[0],accepted=True,reason=error,effect=value)
    def _interpolated_move(self,requested,attempted,step_id,duration_us):
        from .spline import plan_substeps,execute_win32_substeps,_load_native
        next_step=self.core._queue[0][2] if self.core._queue else None
        next_d=((next_step.dx,next_step.dy) if next_step.kind=='STATE' else (0.,0.)) if next_step is not None else None
        prev_d=self._last_motion_delta
        if self.completed_steps and self.core.now_ms-self.completed_steps[-1][0]//1_000_000>duration_us//1000:prev_d=(0.,0.)
        deltas,carry,planner=plan_substeps(*requested,prev_d=prev_d,next_d=next_d,carry=self.carry,substeps=self.interp_substeps)
        relative=self.binding.profile=='game_raw_counts';start=self.cursor;rows=[];done=0;submitted=[0,0];executor='python'
        def receipt():
            return dict(kind='move_relative' if relative else 'move',driver=self.driver.kind,x=self.cursor[0],y=self.cursor[1],submitted=tuple(submitted),observed=None,substeps_executed=done,backend=executor,planner_backend=planner,substeps=tuple(rows))
        try:
            native=self.driver.kind=='win32' and os.environ.get('LEGAMER_TEST_NO_OS_INPUT')!='1' and len(deltas)>1 and any(any(d) for d in deltas) and _load_native() is not None
            if native:
                executor='rust';positions=[start];x,y=start
                for dx,dy in deltas:x+=dx;y+=dy;positions.append((x,y))
                if not relative:self.driver.expected_positions=positions
                result=execute_win32_substeps(deltas,hwnd=self.binding.hwnd,pid=self.binding.pid,geometry=self.binding.geometry,cursor=start,relative=relative,stop_event=self.stop_event,lease_us=max(1,(min(self.binding.lease_until_ms,self.core.lease_until_ms)-self._now())*1000),duration_us=duration_us,armed=self.driver.armed)
                done=result['executed'];submitted=[sum(d[a] for d in deltas[:done]) for a in range(2)]
                attempted['submission_attempted']=any(any(d) for d in deltas[:done]) or result['status']==-4
                attempted['submitted']=tuple(submitted)
                if not relative:self.cursor=tuple(result['cursor']);self.driver.cursor=self.cursor;self.driver.expected_positions=[start,self.cursor]
                rows=[dict(dx=dx,dy=dy) for dx,dy in deltas[:done]]
                if attempted['submission_attempted']:self.driver.calls.append(receipt())
                if result['status']:
                    reason={1:'stopped',2:'stopped',3:'focus_lost',4:'out_of_bounds',5:'takeover',6:'lease_expired'}.get(result['status'])
                    if reason:raise ActionConflict(reason)
                    raise OSError('native spline execution failed: '+str(result['status']))
            else:
                begin=time.perf_counter()
                for k,(dx,dy) in enumerate(deltas):
                    if self.driver.kind=='win32' and self.stop_event.wait(max(0.,begin+(k+1)*duration_us/len(deltas)/1e6-time.perf_counter())):raise ActionConflict(self.stop_reason)
                    reason=self._gate() or self._physical_takeover()
                    if reason:raise ActionConflict(reason)
                    if relative:
                        if dx or dy:
                            attempted['submission_attempted']=True;call=self.driver.move_relative(dx,dy);rows.append(call)
                            if tuple(call.get('submitted',()))!=(dx,dy):raise ActionConflict('uncertain_relative_submission')
                    else:
                        x=self.cursor[0]+dx;y=self.cursor[1]+dy;w,h,_,_=self.binding.geometry
                        if not 0<=x<w or not 0<=y<h:raise ActionConflict('out_of_bounds')
                        if dx or dy:
                            attempted['submission_attempted']=True;call=self.driver.move_client(x,y);rows.append(call)
                            self.cursor=(call['x'],call['y'])
                            if self.cursor!=(x,y):raise ActionConflict('clipped_motion')
                    done=k+1;submitted[0]+=dx;submitted[1]+=dy;attempted['submitted']=tuple(submitted)
            return receipt(),carry
        except (OSError,ActionConflict):
            if done or rows:self._record('executed',self.active_id,accepted=True,calls=(dict(receipt(),partial=True),),steps=(step_id,) if step_id else ())
            raise

    def tick(self):
        with self.lock:
            try:
                reason=self._gate()
                if reason is None:reason=self._physical_takeover()
            except (OSError,ActionConflict) as error:reason='driver_error:'+str(error)
            if reason:self._cancel(reason);return False
            now=self._now()
            tap_lateness = self._tap_lateness_ms()
            while True:
                scheduled=self.core._queue[0][0] if self.core._queue else math.inf
                policy=self.core.next_policy_ms(tap_lateness)
                cleanup=self.core.next_cleanup_ms()
                due=min(policy,cleanup)
                if due>now:break
                if scheduled<now-self.max_lateness_ms:self._cancel('late_chunk');return False
                duration_us=getattr(self.core._queue[0][1],"dt_ms",50)*1000 if policy==due else 50_000
                completed=self.core._queue[0][2] if policy==due else None
                before=len(self.core.history);next_carry=self.carry;attempted_motion=None;driver_attempted=False;motion_attempted=False
                try:
                    self.core.advance(int(due), tap_lateness_ms=tap_lateness)
                    if policy==due and len(self.core.history)==before:
                        self._record('effect',self.active_id,accepted=True,reason='no_driver_action',effect=None)
                    for event in self.core.history[before:]:
                        reason=self._gate()
                        if reason:raise ActionConflict(reason)
                        if event.kind=='move':
                            requested=event.value
                            if self.is_v2:
                                quantized,next_carry=quantize_motion(requested,self.carry)
                            else:quantized=requested
                            reason=self._gate()
                            if reason:raise ActionConflict(reason)
                            attempted_motion=dict(requested=requested,quantized=quantized,submitted=None,observed=None,submission_attempted=False)
                            if self.is_v2 and self.motion_interp=='pchip':
                                call,next_carry=self._interpolated_move(requested,attempted_motion,event.step_id,duration_us)
                                driver_attempted=motion_attempted=attempted_motion['submission_attempted']
                            elif self.binding.profile=='game_raw_counts':
                                if any(quantized):driver_attempted=True;motion_attempted=True
                                call=self.driver.move_relative(*quantized) if any(quantized) else dict(kind='move_relative',dx=0,dy=0,driver=self.driver.kind)
                                if any(quantized) and tuple(call.get('submitted',()))!=quantized:raise ActionConflict('uncertain_relative_submission')
                            else:
                                x, y = client_pixel_target(self.cursor, quantized, *self.binding.geometry[:2])
                                if any(quantized):driver_attempted=True;motion_attempted=True
                                call=self.driver.move_client(x,y) if any(quantized) else dict(kind='move',x=x,y=y,driver=self.driver.kind)
                                if self.is_v2 and (call['x'],call['y'])!=(x,y):raise ActionConflict('clipped_motion')
                                self.cursor=(call['x'],call['y'])
                            if self.is_v2:
                                attempted_motion['submitted']=quantized;attempted_motion['submission_attempted']=motion_attempted;call=dict(call,motion=attempted_motion)
                        elif event.kind in ('down','up'):
                            fn=getattr(self.driver,('button_' if event.channel in MOUSE_V2 else 'key_')+event.kind)
                            driver_attempted=True;call=fn(event.channel)
                            if event.kind == 'down':
                                i = self.channels.index(event.channel)
                                pending = self.core._pending.get(i)
                                if pending is not None:
                                    # Keep the full pulse after successful driver submission.
                                    # Round the submission time up so cleanup cannot run early.
                                    at, generation, modifiers = pending
                                    submitted_ms = (self.clock.now_ns() + 999_999) // 1_000_000
                                    release_ms = max(at, submitted_ms + self.core.pulse_ms)
                                    self.core._pending[i] = (release_ms, generation, modifiers)
                        elif event.kind=='wheel':
                            driver_attempted=True;call=self.driver.wheel(event.value)
                        else:raise ActionConflict('unsupported_text')
                        proposal=self.channel_owners.get(event.channel,self.active_id) if event.kind=='up' else self.active_id
                        if event.kind=='down':self.channel_owners[event.channel]=proposal
                        if event.kind=='up':self.channel_owners.pop(event.channel,None)
                        ids=(event.step_id,) if event.step_id else ()
                        self._record('executed',proposal,accepted=True,calls=(call,),steps=ids)
                        self._emit_effect(proposal,ids)
                    if self.is_v2:
                        reason=self._gate()
                        if reason:raise ActionConflict(reason)
                        self.carry=next_carry
                        if self.motion_interp=='pchip' and completed is not None:self._last_motion_delta=(completed.dx,completed.dy) if completed.kind=='STATE' else (0.,0.)
                    if completed is not None:self.completed_steps.append((int(due)*1_000_000,completed))
                except (OSError,ActionConflict) as e:
                    if attempted_motion is not None and self.motion_interp=='pchip':driver_attempted=attempted_motion['submission_attempted']
                    if self.is_v2 and attempted_motion is not None:self._record('effect',self.active_id,accepted=True,reason='uncertain_or_partial_submission' if driver_attempted else 'canceled_before_submission',effect=dict(motion=attempted_motion,driver_submission_attempted=driver_attempted))
                    self._cancel(str(e));return False
            self.core.now_ms=now;return True
    def close(self):
        with self.lock:
            if self.closed:return
            self._cancel('closed')
            for proposal,steps in self.pending_effects.values():self._record('effect',proposal,accepted=True,reason='unobserved_on_close',effect=None)
            self.pending_effects.clear();self.closed=True
        if self.effect_thread is not None:
            try:self.effect_queue.put_nowait(None)
            except queue.Full:pass
        if self.tick_thread is not None:self.tick_thread.join(.5)
        self.stop_thread.join(.5);self.ledger.close()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
