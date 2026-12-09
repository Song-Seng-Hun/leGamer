"""Qt-free state and single-I/O-owner recording bridge."""
from dataclasses import dataclass,field
from enum import Enum
from collections import deque
import math,threading,time,unicodedata
from pathlib import Path
from ..dataset.feedback import FeedbackEvent,RecordingFeedback
from ..core.schema import TextEvent,asof_text

BLACK_NOTICE='검은 화면만 잡힘: 전체화면 게임은 창 모드/테두리 없는 창으로'

class TrayStatus(str,Enum):
    IDLE='idle';RECORDING='recording';PAUSED_FOCUS='paused_focus';EXECUTING='executing';ERROR='error'

def overlays_wanted(state):
    """Game overlays show only during a live recording (incl. a focus pause), never at idle, emergency stop or error."""
    return bool(state.get('active')) and not state.get('saving') and not state.get('emergency') and state.get('status') in (TrayStatus.RECORDING.value,TrayStatus.PAUSED_FOCUS.value)

TAG_MAX=24

def display_tag(text):
    """Untrusted mod text -> one short line: control/format chars dropped, whitespace collapsed, <=TAG_MAX chars."""
    text=''.join(' ' if c.isspace() else c for c in str(text or '') if c.isspace() or unicodedata.category(c) not in ('Cc','Cf'))
    text=' '.join(text.split())
    return text if len(text)<=TAG_MAX else text[:TAG_MAX-1]+'…'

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
    def __init__(self,output_dir,*,backend=None,monitor_backend=None,clock_factory=None,session_factory=None,executor=None,auto_game_dir=False,auto_game_delay_s=0.0,sleep_fn=time.sleep,feedback_bridge=None,record_audio=False,audio_source_factory=None,capture_input=False,observer_factory=None,action_format='action-v1',record_game_audio=False,game_audio_factory=None,motion=None,sound_player=None):
        """`sound_player(name)` plays the 'start'/'stop' chime (TrayApp passes one gated by prefs); None stays silent."""
        if action_format not in ('action-v1','action-v2'):raise ValueError('unknown action format')
        self.sound_player=sound_player
        self.action_format=action_format;self.motion=motion;self.record_game_audio=bool(record_game_audio);self.game_audio_factory=game_audio_factory;self.game_audio=None
        self._audio_executor=None;self._audio_jobs=[];self._audio_waiting=deque();self.audio_finalize_errors=[];self.audio_finalize_notice=''
        self.output_dir=output_dir;self.backend=backend;self.monitor_backend=monitor_backend;self.clock_factory=clock_factory;self.session_factory=session_factory
        self.executor=executor;self.auto_game_dir=auto_game_dir;self.auto_game_delay_s=float(auto_game_delay_s);self.sleep_fn=sleep_fn
        self._follow_requested=False;self._follow_clock=None;self._follow_candidate=None;self._follow_has_bound=False;self._follow_open_failures=0;self.tracked_window_title=''
        self.session=None;self.target=None;self.target_pid=None;self.target_kind='monitor';self.tracked_window_title='';self.status=TrayStatus.IDLE;self.error=''
        self.stop_requested=threading.Event();self.emergency=threading.Event();self.last_drop_count=0;self.last_segments=0;self.notice=''
        self.feedback=RecordingFeedback();self.feedback_bridge=feedback_bridge;self.feedback_segments=[];self.feedback_root=None
        self.score_hud=None   # latest mod_bridge reading for the score overlay; None until a packet arrives this session
        self.capture_input=bool(capture_input);self.observer_factory=observer_factory;self.observer=None
        self.game_name_override=None;self.exe_aliases={};self.active_game_name=None;self.active_exe_key=None
        self.record_audio=bool(record_audio);self.audio_source_factory=audio_source_factory;self.audio_sidecar=None;self.mic_error=''

    def set_game_name(self,name):
        from ..dataset.mixed import sanitize_game_name
        if name is not None and not isinstance(name,str):raise ValueError('game name must be text or None')
        self.game_name_override=sanitize_game_name(name) if name is not None and name.strip() else None
    def set_exe_aliases(self,aliases):
        # Same config boundary as the GUI/disk preference path; own a fresh copy.
        from .prefs import RecordingPrefs
        self.exe_aliases=RecordingPrefs(exe_aliases=aliases).exe_aliases
    def _resolve_root(self,pid=None,*,monitor_rect=None):
        from ..dataset.mixed import resolve_game_folder,sanitize_game_name
        raw_name=''
        if pid is not None and self.backend is not None and hasattr(self.backend,'process_name'):
            raw_name=self.backend.process_name(pid) or ''
        elif pid is None and self.backend is not None and hasattr(self.backend,'foreground_process_name'):
            try:raw_name=self.backend.foreground_process_name(monitor_rect=monitor_rect) or ''
            except TypeError:raw_name=self.backend.foreground_process_name() or ''
        self.active_exe_key=sanitize_game_name(raw_name) if raw_name else None
        if not self.auto_game_dir:return self.output_dir
        name=self.game_name_override or self.exe_aliases.get(self.active_exe_key) or raw_name or ('monitor_capture' if pid is None else 'unknown_game')
        return resolve_game_folder(self.output_dir,name)
    def select_target(self,hwnd):
        if self.session is not None or self._follow_requested:raise RuntimeError('stop recording before changing target')
        state=self.backend.status(hwnd)
        if not state.valid:raise ValueError('invalid selected window')
        self.target=hwnd;self.target_pid=state.pid;self.target_kind='window';self.tracked_window_title=''
        for row in self.backend.list_windows() if hasattr(self.backend,'list_windows') else ():
            if row['hwnd']==hwnd:self.tracked_window_title=row['title'];break
        from ..dataset.mixed import sanitize_game_name
        name=self.backend.process_name(state.pid) if hasattr(self.backend,'process_name') else ''
        self.active_exe_key=sanitize_game_name(name) if name else None
        return state
    def select_monitor(self):
        if self.session is not None or self._follow_requested:raise RuntimeError('stop recording before changing target')
        self.target=None;self.target_pid=None;self.target_kind='monitor';self.tracked_window_title=''
    def select_active_window(self):
        if self.session is not None or self._follow_requested:raise RuntimeError('stop recording before changing target')
        self.target_kind='active_window';self.target=None;self.target_pid=None;self.tracked_window_title='';self.active_game_name=None;self.active_exe_key=None
    def _follow_foreground(self):
        from ..capture.backend import capture_foreground
        return capture_foreground(self.backend.foreground_window())
    def _clear_follow_target(self):
        self._follow_candidate=None
        self.target=None;self.target_pid=None;self.tracked_window_title='';self.active_game_name=None;self.active_exe_key=None
    def _open_follow_window(self,candidate):
        if self.session is not None:
            # A seal/teardown failure still propagates as ERROR; never hide lost data.
            self.stop(cue=False,preserve_mic=True);self._clear_follow_target()
        if self.emergency.is_set() or self.stop_requested.is_set():self.status=TrayStatus.PAUSED_FOCUS;return
        current=self._follow_foreground()
        if current is None or (current.state.hwnd,current.state.pid)!=(candidate.state.hwnd,candidate.state.pid):
            self._follow_candidate=None;self.status=TrayStatus.PAUSED_FOCUS;return
        self.target=current.state.hwnd;self.target_pid=current.state.pid;self.tracked_window_title=current.title
        self._follow_candidate=None
        try:self._start_capture(clock=self._follow_clock,cue=False,internal=True)
        except (OSError,ValueError,RuntimeError) as error:
            # A transient open failure must not end the user's intent or discard the mic.
            # Cleanup itself may fail: that error propagates rather than pretending waiting is safe.
            self.stop(cue=False,preserve_mic=True);self._clear_follow_target()
            self._follow_open_failures+=1
            self.error='';self.notice=f'창 연결 대기: {error}';self.status=TrayStatus.PAUSED_FOCUS
            if self._follow_open_failures>=3:
                self.error=f'창 연결 실패 ({self._follow_open_failures}회): {error}';self.status=TrayStatus.ERROR
            return
        self._follow_open_failures=0;self._follow_has_bound=True
        if self.notice.startswith('창 연결 대기:'):self.notice=''
    def _poll_follow(self):
        candidate=self._follow_foreground()
        if candidate is None:
            self._follow_candidate=None
            if self.session is not None:self.session._drop('focus_lost')
            self.status=TrayStatus.PAUSED_FOCUS;return False
        key=(candidate.state.hwnd,candidate.state.pid)
        if self.session is None and not self._follow_has_bound and self._follow_open_failures==0:
            self._open_follow_window(candidate);return self.session is not None
        if self.session is not None and key==(self.target,self.target_pid):
            self._follow_candidate=None;self.tracked_window_title=candidate.title;return True
        if self.session is not None:self.session._drop('focus_lost')
        self.status=TrayStatus.PAUSED_FOCUS;now=self._follow_clock.now_ns()
        if self._follow_candidate is None or self._follow_candidate[:2]!=key:
            self._follow_candidate=(*key,now);return False
        if now-self._follow_candidate[2]<350_000_000:return False
        self._open_follow_window(candidate);return self.session is not None
    def list_windows(self):return self.backend.list_windows()
    def start(self):
        if self.stop_requested.is_set():return
        if self.target_kind!='active_window':return self._start_capture()
        if self._follow_requested:
            self.emergency.clear()
            if self.status!=TrayStatus.ERROR:self.status=TrayStatus.PAUSED_FOCUS
            return
        if self.observer is not None:raise RuntimeError('input observer teardown pending; stop before restarting')
        from ..capture.backend import QPCClock
        self._follow_clock=(self.clock_factory or QPCClock)();self._follow_requested=True;self._follow_candidate=None;self._follow_has_bound=False;self._follow_open_failures=0
        self.target=None;self.target_pid=None;self.tracked_window_title='';self.active_game_name=None;self.active_exe_key=None
        self.emergency.clear();self.error='';self.notice=self._cue('start');self.status=TrayStatus.PAUSED_FOCUS
        self.last_drop_count=0;self.last_segments=0;self.audio_finalize_errors.clear();self.audio_finalize_notice=''
        # One continuous mic/QPC epoch for the entire user recording, across per-window roots.
        self.feedback_root=self.output_dir;self._audio_start(self._follow_clock)
        try:
            candidate=self._follow_foreground()
            if candidate is not None:self._open_follow_window(candidate)
        except BaseException as error:
            try:self.stop(cue=False)
            finally:self.status=TrayStatus.ERROR;self.error=str(error)
            raise
    def _start_capture(self,*,clock=None,cue=True,internal=False):
        if self.session is not None:
            self.emergency.clear();return
        if self.observer is not None:raise RuntimeError('input observer teardown pending; stop before restarting')
        from .session import UiCaptureSession,MonitorCaptureSession
        from ..capture.backend import QPCClock
        if self.target_kind=='monitor':
            from ..capture.monitor import leftmost_monitor
            cue_error=self._cue('start') if cue else ''   # before the auto-game delay, so the confirmation is immediate
            if self.auto_game_dir and self.auto_game_delay_s>0:self.sleep_fn(self.auto_game_delay_s)
            monitor=leftmost_monitor(self.monitor_backend.monitors());handle=monitor.handle;backend=self.monitor_backend
            capture_root=self._resolve_root(None,monitor_rect=(monitor.left,monitor.top,monitor.right,monitor.bottom))
            factory=self.session_factory or MonitorCaptureSession
        else:
            if self.target is None:raise ValueError('select a target window')
            selected=self.backend.status(self.target)
            if not selected.valid or selected.pid!=self.target_pid:raise ValueError('selected window was replaced; select it again')
            cue_error=self._cue('start') if cue else ''
            handle=self.target;backend=self.backend;capture_root=self._resolve_root(selected.pid);factory=self.session_factory or UiCaptureSession
        clock=clock or (self.clock_factory or QPCClock)()
        try:
            options={}
            if self.action_format=='action-v2':
                from ..core.deployment import DeploymentContract
                if not self.capture_input:raise ValueError('v2 requires supervised input capture')
                recipe={}
                if getattr(backend,'spatial_recipe',None):
                    from ..core.action_v2 import MotionSpec
                    recipe=dict(frame_size=(448,768),spatial_recipe=backend.spatial_recipe,motion=self.motion or MotionSpec(axis_range=(8192.,8192.)))
                elif self.motion is not None:recipe['motion']=self.motion
                if recipe.get('motion') is not None:recipe['action_profile']=recipe['motion'].profile
                options.update(action_format='action-v2',deployment_contract=DeploymentContract.for_capture('monitor' if self.target_kind=='monitor' else 'window_client',**recipe).to_dict(),goal_source='user',motion=recipe.get('motion'))
            if self.capture_input:
                from ..capture.input_observer import Win32InputObserver
                if self.action_format=='action-v2':
                    from ..capture.raw_input import RawInputObserver
                    Win32InputObserver=RawInputObserver
                self.observer=(self.observer_factory or Win32InputObserver)(handle,backend,clock,enabled=True,monitor_mode=self.target_kind=='monitor',**(dict(action_format='action-v2',**({'motion_profile':options['motion'].motion_profile} if self.observer_factory is None and options.get('motion') is not None else {})) if self.action_format=='action-v2' else {}))
                if getattr(self.observer,'capture_input',False) is not True:raise ValueError('observer must support supervised input capture')
                if hasattr(self.observer,'start'):self.observer.start()
                options['observer']=self.observer
            self.session=factory(capture_root,handle,backend=backend,clock=clock,**options)
            self.active_game_name=Path(capture_root).name
            self._feedback_start(capture_root)
            if not internal:self.emergency.clear();self.notice=''
            self.error='';self.last_drop_count=0;self.last_segments=0;self.score_hud=None;self.status=TrayStatus.RECORDING
            if cue_error:self.notice=cue_error
            if not internal:self._audio_start(clock)   # the start chime has already finished: it never reaches the mic track
            self._game_audio_start(clock)
            if not internal:self.audio_finalize_errors.clear();self.audio_finalize_notice=''
        except BaseException as error:
            if internal:raise   # the follow owner cleans partial opens while retaining its mic
            try:self.stop(cue=False)
            finally:self.status=TrayStatus.ERROR;self.error=str(error)
            raise
    def _cue(self,name):
        """Play a chime; a failed one is reported as notice text, never fails the recording."""
        if self.sound_player is None:return ''
        try:self.sound_player(name)
        except (OSError,RuntimeError) as error:return f'알림음 재생 실패: {error}'
        return ''
    def _close_observer(self):
        if self.observer is not None:
            # Keep the reference on failed teardown so stop() can retry it.
            self.observer.close();self.observer=None
    def set_record_audio(self,enabled):
        """I/O-owner command: an active sidecar finishes unchanged; next start reads this."""
        self.record_audio=bool(enabled)
    def _audio_start(self,clock):
        self.mic_error=''
        if not self.record_audio:return
        from ..runtime.voice_capture import RecordingAudioSidecar,WindowsMicSource
        try:
            source=(self.audio_source_factory or WindowsMicSource)()
            self.audio_sidecar=RecordingAudioSidecar(source,spool_dir=Path(self.feedback_root)/'.audio-pending',clock=clock.now_ns)
        except (OSError,ValueError) as error:self.mic_error=str(error);self.notice='Microphone unavailable: '+str(error);self.audio_sidecar=None
    def set_record_game_audio(self,enabled):self.record_game_audio=bool(enabled)
    def _game_audio_start(self,clock):
        if not self.record_game_audio:return
        if self.target_kind not in ('window','active_window'):self.notice='게임 소리: 창을 선택해야 프로세스 오디오를 분리할 수 있어요';return
        from ..runtime.game_audio import ProcessGameAudio
        try:self.game_audio=(self.game_audio_factory or ProcessGameAudio)(self.target_pid,self.feedback_root,clock.now_ns)
        except Exception as error:self.notice='게임 소리 녹음 불가: '+str(error);self.game_audio=None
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
            if eid is not None and event.episode_id==eid:
                self.feedback.add(event)
                if event.source=='mod_bridge':self._score_seen(event)
    def _score_seen(self,event):
        """Score sticks until a packet carries a new one; reward, tag and outcome follow the latest packet."""
        prior=self.score_hud or {}
        self.score_hud=dict(score=event.score if event.score is not None else prior.get('score'),reward=event.reward,event_tag=display_tag(event.event_tag),
            outcome=event.outcome,last_event_ns=event.occurred_ns,event_count=prior.get('event_count',0)+1)
    def request_emergency(self):
        self.emergency.set()
        if self.executor is not None:self.executor.request_stop('stopped')
    def request_finalize(self):
        """Thread-safe intent only; the I/O owner still seals all writers."""
        self.stop_requested.set()
    def poll(self):
        if self.stop_requested.is_set():return
        if self.status==TrayStatus.ERROR or (self.session is None and not self._follow_requested):return
        if self.emergency.is_set():
            if self.session is not None and self.session.discontinuity!='emergency':self.session._drop('emergency')
            self.status=TrayStatus.PAUSED_FOCUS;return
        try:
            if self._follow_requested and not self._poll_follow():return
            if self.session is None or self.stop_requested.is_set():return
            self._drain_feedback()
            accepted=self.session.poll();self.status=TrayStatus.RECORDING if accepted else TrayStatus.PAUSED_FOCUS
        except Exception as error:self.status=TrayStatus.ERROR;self.error=str(error);return
        from ..capture.monitor import BLACK_REASON
        if self.session.discontinuity==BLACK_REASON:self.notice=BLACK_NOTICE   # kept until the next start: one plain line, not a flood
        self.last_drop_count=self.session.drop_count;self.last_segments=getattr(self.session,'committed_count',self.session.segment_index)
    @property
    def pending_audio_jobs(self):
        return len(self._audio_waiting)+sum(not future.done() for future,_ in self._audio_jobs)
    def _audio_finalize_failed(self,raw,error):
        # Keep the cause inside the native tray's ~127-character tooltip budget.
        self.audio_finalize_notice=f'게임 소리 저장 실패: {str(error)[:48]} · {Path(raw).name}'
        self.audio_finalize_errors.append(f'{error} · {raw}');del self.audio_finalize_errors[:-8]
        self.notice=self.audio_finalize_notice
    def _submit_audio_finalizers(self):
        """I/O owner: one encoder, at most4 submitted jobs; tiny FIFO descriptors wait."""
        from concurrent.futures import ThreadPoolExecutor
        while self._audio_waiting and len(self._audio_jobs)<4:
            audio,segments=self._audio_waiting.popleft()
            try:
                if self._audio_executor is None:self._audio_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='legamer-audio-finalize')
                future=self._audio_executor.submit(audio.finalize,segments)
                self._audio_jobs.append((future,str(audio.path)))
            except Exception as error:self._audio_finalize_failed(audio.path,error)
    def _collect_audio_finalizers(self):
        pending=[]
        for future,raw in self._audio_jobs:
            if not future.done():pending.append((future,raw));continue
            try:future.result()
            except Exception as error:self._audio_finalize_failed(raw,error)
        self._audio_jobs=pending;self._submit_audio_finalizers()
    def _queue_audio_finalizer(self,audio,segments):
        segments=tuple(segments);self._collect_audio_finalizers()
        try:audio.prepare_finalization(segments)
        except Exception as error:self._audio_finalize_failed(audio.path,error);return
        self._audio_waiting.append((audio,segments));self._submit_audio_finalizers()
    def wait_audio_finalizers(self,timeout=None):
        """Drain parked+submitted saves; timeout never cancels work or removes raw."""
        from concurrent.futures import wait,FIRST_COMPLETED
        deadline=None if timeout is None else time.monotonic()+timeout
        while True:
            self._collect_audio_finalizers()
            if not self._audio_jobs and not self._audio_waiting:
                if self._audio_executor is not None:self._audio_executor.shutdown(wait=True);self._audio_executor=None
                return True
            remaining=None if deadline is None else max(0.,deadline-time.monotonic())
            if remaining==0:return False
            wait([future for future,_ in self._audio_jobs],timeout=remaining,return_when=FIRST_COMPLETED)
    def stop(self,*,cue=True,preserve_mic=False):
        """Seal video/mic and stop native game capture before cue; game FLAC saves continue visibly in the background."""
        if not preserve_mic:self.request_finalize()
        session=self.session;was_active=session is not None or self._follow_requested
        if not preserve_mic:self._follow_requested=False;self._follow_candidate=None;self._follow_clock=None
        try:
            try:
                if session is not None:
                    try:self._drain_feedback()
                    finally:session.close()
                    self.feedback.flush(self.feedback_root)
            finally:
                try:
                    try:
                        if self.game_audio is not None:
                            audio=self.game_audio;self.game_audio=None
                            audio.stop_capture();self._queue_audio_finalizer(audio,tuple(self.feedback_segments))
                    finally:
                        if self.audio_sidecar is not None and not preserve_mic:
                            try:self.audio_sidecar.discard()
                            finally:self.audio_sidecar=None
                finally:self._close_observer()
        except BaseException as error:
            self.status=TrayStatus.ERROR;self.error=str(error);raise
        else:
            self.status=TrayStatus.IDLE
            if was_active and cue:self.notice=self._cue('stop') or self.notice
        finally:
            if session is not None:
                self.last_drop_count=session.drop_count;self.last_segments=getattr(session,'committed_count',session.segment_index)
            self.session=None;self.score_hud=None
            try:
                for owned_backend in (self.backend,self.monitor_backend):
                    if hasattr(owned_backend,'close'):owned_backend.close()
            finally:
                if not preserve_mic:self.stop_requested.clear()
    def cancel(self):
        self.request_finalize()
        if self.session is None:
            self.stop();return None
        try:
            discarded=self.session.cancel_current_segment()
            if discarded:self.feedback.discard(discarded)
            return discarded
        except BaseException as error:
            # Preserve a refused/failed discard as pending data, never seal it as
            # a successful recording while releasing the writer and native hooks.
            try:
                if self.session.segment is not None:
                    self.session.segment.close();self.session.segment=None
            finally:
                try:self.stop(cue=False)
                finally:self.status=TrayStatus.ERROR;self.error=str(error)
            raise
        finally:
            if self.session is not None:self.stop()
    def snapshot(self):
        self._collect_audio_finalizers()
        # The last session's folder name only names the target while that session runs; an idle re-pick must not show the old game.
        name=(self.active_game_name if self.auto_game_dir and self.session is not None else None) or self.game_name_override or self.exe_aliases.get(self.active_exe_key) or self.active_exe_key or ''
        shown=name or self.tracked_window_title
        label='모니터 전체' if self.target_kind=='monitor' else ('활성 창 대기 중' if self.target is None else (f'{shown} · 창' if shown else '선택한 창'))
        return dict(tracked_window_title=self.tracked_window_title,tracked_game_name=name,tracked_target_label=label,pending_audio_jobs=self.pending_audio_jobs,audio_finalize_errors=list(self.audio_finalize_errors),audio_finalize_notice=self.audio_finalize_notice,game_name_override=self.game_name_override,active_game_name=self.active_game_name if self.session is not None else None,active_exe_key=self.active_exe_key,auto_game_dir=self.auto_game_dir,status=self.status.value,target=self.target,target_pid=self.target_pid,target_kind=self.target_kind,
            capture=(self.session.hwnd,self.session.pid) if self.session is not None else None,error=self.error,drop_count=self.last_drop_count,
            segment_count=self.last_segments,saving=self.stop_requested.is_set(),active=self.session is not None or self._follow_requested,emergency=self.emergency.is_set(),notice=self.notice,score_hud=dict(self.score_hud) if self.score_hud else None,audio_recording=self.audio_sidecar is not None,record_audio_next=self.record_audio,mic_meter=self.audio_sidecar.meter() if self.audio_sidecar is not None else (dict(device='마이크 연결 오류',error=self.mic_error,rms_db=-120.,too_quiet=True) if self.mic_error else None),mic_error=self.mic_error,game_audio_recording=self.game_audio is not None,
            capture_backend=getattr(self.backend if self.target_kind!='monitor' else self.monitor_backend,'backend_name','gdi'),capture_fallback=getattr(self.backend if self.target_kind!='monitor' else self.monitor_backend,'fallback_reason',''),black_frame_active=getattr(getattr(self.backend if self.target_kind!='monitor' else self.monitor_backend,'detector',None),'active',False),input_recording=bool(self.session is not None and getattr(self.session,'input_enabled',False) and self.observer is not None and not getattr(self.observer,'closed',False) and not getattr(self.observer,'error',None)))
