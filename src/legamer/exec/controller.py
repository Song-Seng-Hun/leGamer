"""Host-bound execution over the existing pure VirtualExecutor compiler."""
from dataclasses import dataclass
from uuid import uuid4
import copy,math,queue,threading
from ..core.codec import VirtualExecutor,ActionState,ActionChunk,ActionConflict,CHANNELS,MOTION,PROFILE
from ..core.schema import ExecutionReceipt
from .driver import TAG
from .ledger import ReceiptLedger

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


class SafeExecutionController:
    def __init__(self,binding,*,backend,clock,driver,allow_os_input=False,state=None,allowed=None,
                 ledger=None,effect_callback=None,max_lateness_ms=30,autostart=False):
        if type(max_lateness_ms) is not int or max_lateness_ms<0:raise ValueError('invalid lateness budget')
        if binding.profile!=PROFILE:raise ValueError('only ui_client_px is supported')
        if binding.hwnd<=0 or binding.pid<=0 or not binding.obs_id or type(binding.lease_until_ms) is not int:raise ValueError('invalid host binding')
        if driver.kind=='win32' and allow_os_input is not True:raise PermissionError('controller requires allow_os_input=True')
        if binding.lease_until_ms<=clock.now_ns()//1_000_000:raise ValueError('host lease already expired')
        if driver.owned:raise ValueError('driver already owns inputs')
        if driver.kind=='win32' and (driver.hwnd,driver.pid,driver.geometry)!=(binding.hwnd,binding.pid,binding.geometry):raise ValueError('driver/host target mismatch')
        self.binding=binding;self.backend=backend;self.clock=clock;self.driver=driver
        state=state or ActionState();host_allowed=tuple(allowed if allowed is not None else [True]*63)
        if len(host_allowed)!=63 or any(type(x) is not bool for x in host_allowed) or len(driver.supported)!=63:raise ValueError('63-channel allowed mask required')
        mask=tuple(a and b for a,b in zip(host_allowed,driver.supported))
        if any(state.owned):raise ValueError('cannot restore OS-owned holds without a live driver ledger')
        self.foreign={CHANNELS[i] for i,h in enumerate(state.held) if h};driver.foreign.update(self.foreign)
        self.core=VirtualExecutor(state=state,source=binding.source,target=binding.target,obs_id=binding.obs_id,
            profile=binding.profile,lease_until_ms=binding.lease_until_ms,allowed=mask)
        self.cursor=(state.cursor_uv[0]*(binding.geometry[0]-1),state.cursor_uv[1]*(binding.geometry[1]-1))
        self.ledger=ledger or ReceiptLedger();self.session_id=uuid4().hex;self.active_id=None;self.reason=None;self.channel_owners={};self.stopped=threading.Event()
        self.max_lateness_ms=max_lateness_ms;self.lock=threading.RLock();self.stop_event=threading.Event();self.closed=False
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
            if chunk.obs_id!=self.core.obs_id:return 'stale_obs'
            if (chunk.profile,chunk.source,chunk.target)!=(self.binding.profile,self.binding.source,self.binding.target):return 'stale_binding'
            if chunk.lease_until_ms>min(self.binding.lease_until_ms,self.core.lease_until_ms):return 'lease_extension'
            if chunk.available_at_ms>self._now():return 'future_proposal'
            if chunk.start_ms<self._now():return 'late_chunk'
            if any(chunk.start_ms+s.offset_ms>=chunk.lease_until_ms for s in chunk.steps[:chunk.commit_prefix]):return 'lease_expired'
        return None
    def _cancel(self,reason):
        first=self.reason is None
        if first:self.reason=reason
        self.stop_event.set();self.core.hard_cancel(reason)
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
        self.stopped.set()
        return result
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
            if channel not in CHANNELS:raise ValueError('unknown foreign channel')
            self.foreign.add(channel);self.driver.foreign.add(channel)
        self.request_stop('takeover')
        return True
    def _physical_takeover(self):
        sample=self.driver.physical_snapshot()
        if sample is None:return None
        if sample['escape']:return 'stopped'
        new=sample['held']-self.driver.owned-self.foreign
        if new:self.foreign.update(new);self.driver.foreign.update(new);return 'takeover'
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
    def submit(self,chunk):
        if not isinstance(chunk,ActionChunk):
            with self.lock:self._cancel('invalid_proposal')
            return False
        with self.lock:
            if self.closed:return False
            self._record('proposed',chunk.chunk_id)
            try:reason=self._gate(chunk)
            except (OSError,ActionConflict) as error:reason='driver_error:'+str(error)
            if reason is None and self.driver.dry_run:reason='dry_run'
            if reason is None:
                try:
                    forecast=copy.deepcopy(self.core);forecast.submit(chunk);begin=len(forecast.history)
                    forecast.advance(chunk.start_ms+chunk.steps[chunk.commit_prefix-1].offset_ms)
                    x,y=self.cursor;w,h,_,_=self.binding.geometry
                    for e in forecast.history[begin:]:
                        if e.kind=='text':raise ActionConflict('unsupported_text')
                        if e.kind=='move':
                            x+=e.value[0];y+=e.value[1]
                            if not 0<=x<w or not 0<=y<h:raise ActionConflict('out_of_bounds')
                except ActionConflict as error:reason='disallowed_channel' if 'unsupported channel' in str(error) else str(error)
            if reason is not None:
                self._record('accepted',chunk.chunk_id,accepted=False,reason=reason)
                if reason!='dry_run':self._cancel(reason)
                return False
            self.core.submit(chunk);self.active_id=chunk.chunk_id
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
    def tick(self):
        with self.lock:
            try:
                reason=self._gate()
                if reason is None:reason=self._physical_takeover()
            except (OSError,ActionConflict) as error:reason='driver_error:'+str(error)
            if reason:self._cancel(reason);return False
            now=self._now()
            while True:
                policy=self.core._queue[0][0] if self.core._queue else math.inf
                cleanup=min((p[0] for p in self.core._pending.values()),default=math.inf)
                due=min(policy,cleanup)
                if due>now:break
                if policy<now-self.max_lateness_ms:self._cancel('late_chunk');return False
                before=len(self.core.history)
                try:
                    self.core.advance(int(due))
                    if policy==due and len(self.core.history)==before:
                        self._record('effect',self.active_id,accepted=True,reason='no_driver_action',effect=None)
                    for event in self.core.history[before:]:
                        reason=self._gate()
                        if reason:raise ActionConflict(reason)
                        if event.kind=='move':
                            x=self.cursor[0]+event.value[0];y=self.cursor[1]+event.value[1]
                            w,h,_,_=self.binding.geometry
                            if not 0<=x<w or not 0<=y<h:raise ActionConflict('out_of_bounds')
                            call=self.driver.move_client(x,y);self.cursor=(call['x'],call['y'])
                        elif event.kind in ('down','up'):
                            fn=getattr(self.driver,('button_' if event.channel in ('LMB','RMB','MMB') else 'key_')+event.kind)
                            call=fn(event.channel)
                        elif event.kind=='wheel':call=self.driver.wheel(event.value)
                        else:raise ActionConflict('unsupported_text')
                        proposal=self.channel_owners.get(event.channel,self.active_id) if event.kind=='up' else self.active_id
                        if event.kind=='down':self.channel_owners[event.channel]=proposal
                        if event.kind=='up':self.channel_owners.pop(event.channel,None)
                        ids=(event.step_id,) if event.step_id else ()
                        self._record('executed',proposal,accepted=True,calls=(call,),steps=ids)
                        self._emit_effect(proposal,ids)
                except (OSError,ActionConflict) as e:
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
