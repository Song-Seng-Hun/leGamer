"""Qt-free state and single-I/O-owner recording bridge."""
from dataclasses import dataclass,field
from enum import Enum
import math,threading,time
from pathlib import Path
from ..dataset.feedback import FeedbackEvent,RecordingFeedback
from ..core.schema import TextEvent,asof_text

BLACK_NOTICE='검은 화면만 잡힘: 전체화면 게임은 창 모드/테두리 없는 창으로'

class TrayStatus(str,Enum):
    IDLE='idle';RECORDING='recording';PAUSED_FOCUS='paused_focus';EXECUTING='executing';ERROR='error'

def overlays_wanted(state):
    """Game overlays show only during a live recording (incl. a focus pause), never at idle, emergency stop or error."""
    return bool(state.get('active')) and not state.get('emergency') and state.get('status') in (TrayStatus.RECORDING.value,TrayStatus.PAUSED_FOCUS.value)

def fading(since_ns,now_ns,window_ns):
    """1.0 at `since_ns`, linear to 0 after `window_ns`."""
    return max(0.,1-max(0,now_ns-since_ns)/window_ns)

@dataclass
class InputHudState:
    pressed:set=field(default_factory=set)
    vector:tuple=(0.,0.)
    motion_ns:int=0
    focused:bool=False
    status:TrayStatus=TrayStatus.IDLE
    decay_ns:int=250_000_000
    seen_ns:dict=field(default_factory=dict)   # key -> last monotonic ns it was seen held
    wheel_ns:dict=field(default_factory=dict)  # 'up'/'down' -> last notch
    input_ns:int=0                             # last press, motion or wheel notch
    def press(self,key,now_ns=None):
        now=time.monotonic_ns() if now_ns is None else now_ns
        self.pressed.add(key);self.seen_ns[key]=now;self.input_ns=now
    def release(self,key):self.pressed.discard(key)
    def set_pressed(self,keys,now_ns):
        """Replace the held set from one poll; held keys refresh activity and their last-seen time."""
        self.pressed=set(keys)
        for key in self.pressed:self.seen_ns[key]=now_ns
        if self.pressed:self.input_ns=now_ns
    def wheel(self,direction,now_ns):
        if direction not in ('up','down'):raise ValueError('wheel direction must be up or down')
        self.wheel_ns[direction]=now_ns;self.input_ns=now_ns
    def clear(self):
        self.pressed.clear();self.vector=(0.,0.);self.motion_ns=0;self.seen_ns.clear();self.wheel_ns.clear();self.input_ns=0
    def motion(self,dx,dy,now_ns):
        if not all(math.isfinite(v) for v in (dx,dy)):raise ValueError('finite vector required')
        self.vector=(self.vector[0]*.3+dx*.7,self.vector[1]*.3+dy*.7);self.motion_ns=now_ns;self.input_ns=now_ns
    def idle_ns(self,now_ns):return 0 if self.pressed else max(0,now_ns-self.input_ns)
    def recent(self,now_ns,window_ns,exclude=()):
        """Keys held now (1.0) or released within `window_ns` (fading), newest first; drops expired entries."""
        for key in [k for k,t in self.seen_ns.items() if k not in self.pressed and now_ns-t>=window_ns]:del self.seen_ns[key]
        rows=[(t,k) for k,t in self.seen_ns.items() if k not in exclude]
        return [(k,1. if k in self.pressed else fading(t,now_ns,window_ns)) for t,k in sorted(rows,reverse=True)]
    def wheel_flash(self,direction,now_ns,window_ns):
        return fading(self.wheel_ns[direction],now_ns,window_ns) if direction in self.wheel_ns else 0.
    def current_vector(self,now_ns):
        age=max(0,now_ns-self.motion_ns)
        if age>=self.decay_ns:return (0.,0.)
        fade=1-age/self.decay_ns;return (self.vector[0]*fade,self.vector[1]*fade)

@dataclass
class SubtitleState:
    active:bool=False
    text:str=''
    status:str='final'
    rows:list=field(default_factory=list)
    episode_id:str|None=None
    visible:bool=False
    def feed(self,event:TextEvent,now_ns):
        if self.episode_id is not None and event.episode_id!=self.episode_id:raise ValueError('cross-episode subtitle')
        if event.origin!='live_stt' or event.available_ns is None:raise ValueError('only live STT belongs in subtitle feed')
        if any(e.text_event_id==event.text_event_id for e in self.rows):return
        if len(self.rows)>=1024:raise ValueError('subtitle preview buffer full; clear before next utterance')
        self.episode_id=event.episode_id;self.rows.append(event)
        try:self.refresh(now_ns)
        except ValueError:self.rows.pop();raise
    def refresh(self,now_ns):
        selected=asof_text(self.rows,self.episode_id,now_ns) if self.episode_id else ()
        if not self.active:self.text='';self.visible=False;return
        eligible=[e for e in self.rows if e.available_ns<=now_ns]
        if not eligible:self.text='';self.visible=False;return
        newest=max(eligible,key=lambda e:(e.available_ns,e.revision_seq))
        self.text='' if newest.status=='retracted' else newest.text;self.status=newest.status;self.visible=bool(self.text)
    def set_active(self,active,now_ns=0):self.active=bool(active);self.refresh(now_ns)
    def clear(self):self.rows.clear();self.episode_id=None;self.text='';self.visible=False

class SessionController:
    """Sync methods belong to one I/O worker. GUI may set the Emergency Event."""
    """Default target is the leftmost monitor's full screen (`target_kind='monitor'`); select_target switches to one window."""
    def __init__(self,output_dir,*,backend=None,monitor_backend=None,clock_factory=None,session_factory=None,executor=None,auto_game_dir=False,auto_game_delay_s=0.0,sleep_fn=time.sleep,feedback_bridge=None,record_audio=False,audio_source_factory=None):
        self.output_dir=output_dir;self.backend=backend;self.monitor_backend=monitor_backend;self.clock_factory=clock_factory;self.session_factory=session_factory
        self.executor=executor;self.auto_game_dir=auto_game_dir;self.auto_game_delay_s=float(auto_game_delay_s);self.sleep_fn=sleep_fn
        self.session=None;self.target=None;self.target_pid=None;self.target_kind='monitor';self.status=TrayStatus.IDLE;self.error=''
        self.emergency=threading.Event();self.last_drop_count=0;self.last_segments=0;self.notice=''
        self.feedback=RecordingFeedback();self.feedback_bridge=feedback_bridge;self.feedback_segments=[];self.feedback_root=None
        self.record_audio=bool(record_audio);self.audio_source_factory=audio_source_factory;self.audio_sidecar=None

    def _resolve_root(self,pid=None,*,monitor_rect=None):
        if not self.auto_game_dir:return self.output_dir
        from ..dataset.mixed import resolve_game_folder
        name=''
        if pid is not None and self.backend is not None and hasattr(self.backend,'process_name'):
            name=self.backend.process_name(pid) or ''
        elif pid is None and self.backend is not None and hasattr(self.backend,'foreground_process_name'):
            try:name=self.backend.foreground_process_name(monitor_rect=monitor_rect) or ''
            except TypeError:name=self.backend.foreground_process_name() or ''
        return resolve_game_folder(self.output_dir,name or ('monitor_capture' if pid is None else 'unknown_game'))
    def select_target(self,hwnd):
        if self.session is not None:raise RuntimeError('stop recording before changing target')
        state=self.backend.status(hwnd)
        if not state.valid:raise ValueError('invalid selected window')
        self.target=hwnd;self.target_pid=state.pid;self.target_kind='window';return state
    def select_monitor(self):
        if self.session is not None:raise RuntimeError('stop recording before changing target')
        self.target=None;self.target_pid=None;self.target_kind='monitor'
    def list_windows(self):return self.backend.list_windows()
    def start(self):
        if self.session is not None:
            self.emergency.clear();return
        from .session import UiCaptureSession,MonitorCaptureSession
        from ..capture.backend import QPCClock
        if self.target_kind=='monitor':
            from ..capture.monitor import leftmost_monitor
            if self.auto_game_dir and self.auto_game_delay_s>0:self.sleep_fn(self.auto_game_delay_s)
            monitor=leftmost_monitor(self.monitor_backend.monitors());clock=(self.clock_factory or QPCClock)()
            mrect=(monitor.left,monitor.top,monitor.right,monitor.bottom)
            capture_root=self._resolve_root(None,monitor_rect=mrect)
            self.session=(self.session_factory or MonitorCaptureSession)(capture_root,monitor.handle,backend=self.monitor_backend,clock=clock)
            self._feedback_start(capture_root)
            self.emergency.clear();self.error='';self.notice='';self.last_drop_count=0;self.last_segments=0;self.status=TrayStatus.RECORDING;self._audio_start(clock);return
        if self.target is None:raise ValueError('select a target window')
        selected=self.backend.status(self.target)
        if not selected.valid or selected.pid!=self.target_pid:raise ValueError('selected window was replaced; select it again')
        factory=self.session_factory or UiCaptureSession;clock=(self.clock_factory or QPCClock)()
        capture_root=self._resolve_root(selected.pid)
        self.session=factory(capture_root,self.target,backend=self.backend,clock=clock)
        self._feedback_start(capture_root)
        self.emergency.clear();self.error='';self.last_drop_count=0;self.last_segments=0;self.status=TrayStatus.RECORDING
        self._audio_start(clock)
    def _audio_start(self,clock):
        if not self.record_audio:return
        from ..runtime.voice_capture import RecordingAudioSidecar,WindowsMicSource
        try:
            source=(self.audio_source_factory or WindowsMicSource)()
            self.audio_sidecar=RecordingAudioSidecar(source,spool_dir=Path(self.feedback_root)/'.audio-pending',clock=clock.now_ns)
        except (OSError,ValueError) as error:self.notice='Microphone unavailable: '+str(error);self.audio_sidecar=None
    def _feedback_start(self,root):
        self.feedback_root=root;self.feedback_segments=[]
        self.session.feedback_commit=self._feedback_committed
    def _feedback_committed(self,segment):
        self.feedback_segments.append((segment.episode_id,segment.meta.start_ns,segment.frames[-1]['available_ns']))
        self.feedback.flush(self.feedback_root)
        if self.audio_sidecar is not None:
            try:self.audio_sidecar.commit(self.feedback_root,segment.episode_id,start_ns=segment.meta.start_ns,end_ns=segment.frames[-1]['available_ns'])
            except (OSError,ValueError,RuntimeError) as error:self.notice='Microphone sidecar not saved: '+str(error)
    def mark_feedback(self,reward,*,event_tag,window_ms=4000,source='hotkey',score=None,outcome=None):
        if self.session is None or self.status!=TrayStatus.RECORDING or self.emergency.is_set():return False
        now=self.session.clock.now_ns();segment=self.session.segment
        spans=list(self.feedback_segments)
        if segment is not None:spans.append((segment.episode_id,segment.meta.start_ns,now))
        targets=[eid for eid,start,end in spans if start<=now and end>=now-window_ms*1_000_000]
        for eid in targets:self.feedback.add(FeedbackEvent(eid,now,source,reward,score,event_tag,outcome,window_ms))
        self.feedback.flush(self.feedback_root)
        return bool(targets)
    def _drain_feedback(self):
        if self.feedback_bridge is None:return
        segment=self.session.segment if self.session is not None else None
        eid=segment.episode_id if segment is not None else None
        now=self.session.clock.now_ns() if self.session is not None else None
        for event in self.feedback_bridge.drain(episode_id=eid,default_ns=now):
            if eid is not None and event.episode_id==eid:self.feedback.add(event)
    def request_emergency(self):
        self.emergency.set()
        if self.executor is not None:self.executor.request_stop('stopped')
    def poll(self):
        if self.session is None or self.status==TrayStatus.ERROR:return
        if self.emergency.is_set():
            if self.session.discontinuity!='emergency':self.session._drop('emergency')
            self.status=TrayStatus.PAUSED_FOCUS;return
        try:
            self._drain_feedback()
            accepted=self.session.poll();self.status=TrayStatus.RECORDING if accepted else TrayStatus.PAUSED_FOCUS
        except Exception as error:self.status=TrayStatus.ERROR;self.error=str(error)
        from ..capture.monitor import BLACK_REASON
        if self.session.discontinuity==BLACK_REASON:self.notice=BLACK_NOTICE   # kept until the next start: one plain line, not a flood
        self.last_drop_count=self.session.drop_count;self.last_segments=getattr(self.session,'committed_count',self.session.segment_index)
    def stop(self):
        if self.session is None:self.status=TrayStatus.IDLE;return
        session=self.session
        try:
            self._drain_feedback();session.close();self.feedback.flush(self.feedback_root)
        finally:
            self.last_drop_count=session.drop_count;self.last_segments=getattr(session,'committed_count',session.segment_index)
            self.session=None;self.status=TrayStatus.IDLE
            if self.audio_sidecar is not None:
                try:self.audio_sidecar.discard()
                finally:self.audio_sidecar=None
    def cancel(self):
        if self.session is None:return None
        discarded=self.session.cancel_current_segment()
        if discarded:self.feedback.discard(discarded)
        self.stop();return discarded
    def snapshot(self):
        return dict(status=self.status.value,target=self.target,target_pid=self.target_pid,target_kind=self.target_kind,
            capture=(self.session.hwnd,self.session.pid) if self.session is not None else None,error=self.error,drop_count=self.last_drop_count,
            segment_count=self.last_segments,active=self.session is not None,emergency=self.emergency.is_set(),notice=self.notice,audio_recording=self.audio_sidecar is not None)
