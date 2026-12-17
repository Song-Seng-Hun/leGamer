"""Qt-free state and single-I/O-owner recording bridge."""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
from bisect import bisect_left
from dataclasses import dataclass,field
from enum import Enum
from collections import deque
from contextlib import nullcontext
import errno,math,threading,time,unicodedata,os,json
from pathlib import Path
from functools import partial
from .monitor_tracking import query_monitor_target
from . import recording_storage
from ..dataset.feedback import FeedbackEvent,RecordingFeedback
from ..core.schema import TextEvent, _text_revision_groups, ns
from ..core.vision_geometry import CANVAS_HW,LEGACY_SQUARE_HW
from ..core.runtime_tuning import runtime_tuning

BLACK_NOTICE='검은 화면만 잡힘: 전체화면 게임은 창 모드/테두리 없는 창으로'

def _recording_monitor_area(session):
    area=getattr(session,'monitor_capture_area',None)
    geometry=getattr(session,'geometry',None)
    if area is not None and geometry is not None:
        width,height,x,y=geometry
        return (x,y,width,height)
    return area


def recording_folder_name(manual_name, exe_aliases, exe_key, *, pid):
    return manual_name or exe_aliases.get(exe_key) or exe_key or (
        'monitor_capture' if pid is None else 'unknown_game'
    )


# One 50 ms capture tick plus scheduling margin. A missing HWND cannot
# start or extend this allowance, and any real application cancels it.
SHELL_FOCUS_GAP_NS=75_000_000


def _settle_window_candidate(pending, key, now_ns, settle_ns):
    if pending is None or pending[:2] != key:
        return (*key, now_ns), False
    return pending, now_ns - pending[2] >= settle_ns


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
        try:
            _text_revision_groups(self.rows)
            self.refresh(now_ns)
        except ValueError:self.rows.pop();raise
    def refresh(self,now_ns):
        if self.episode_id:
            ns(now_ns)
        if not self.active:self.text='';self.visible=False;return
        newest = max((e for e in self.rows if e.available_ns <= now_ns),
                     key=lambda e: (e.available_ns, e.revision_seq), default=None)
        if newest is None:self.text='';self.visible=False;return
        self.text='' if newest.status=='retracted' else newest.text;self.status=newest.status;self.visible=bool(self.text)
    def show_preview(self,text):
        """Display-only live text: no TextEvent, persistence or growing history."""
        self.rows.clear();self.episode_id=None;self.active=True
        self.text=text;self.status='partial';self.visible=bool(text)
    def set_active(self,active,now_ns=0):self.active=bool(active);self.refresh(now_ns)
    def clear(self):self.rows.clear();self.episode_id=None;self.text='';self.visible=False



class SessionController:
    """Sync methods belong to one I/O worker. GUI may set the Emergency Event."""
    """Default target is the leftmost monitor's full screen (`target_kind='monitor'`); select_target switches to one window."""
    def __init__(self,output_dir,*,backend=None,monitor_backend=None,clock_factory=None,session_factory=None,executor=None,auto_game_dir=False,auto_game_delay_s=None,sleep_fn=time.sleep,feedback_bridge=None,record_audio=False,audio_source_factory=None,capture_input=False,observer_factory=None,action_format=ACTION_WIRE_FORMAT,record_game_audio=False,game_audio_factory=None,motion=None,sound_player=None,live_subtitles=False,live_subtitle_model=None):
        """`sound_player(name)` plays the 'start'/'stop' chime (TrayApp passes one gated by prefs); None stays silent."""
        if action_format!=ACTION_WIRE_FORMAT:raise ValueError('unknown action format')
        self.live_subtitles=bool(live_subtitles);self.live_subtitle_model=live_subtitle_model
        self.sound_player=sound_player
        self.action_format=action_format;self.motion=motion;self.record_game_audio=bool(record_game_audio);self.game_audio_factory=game_audio_factory;self.game_audio=None
        self._audio_executor=None;self._audio_jobs=[];self._audio_waiting=deque();self.audio_finalize_errors=[];self.audio_finalize_notice=''
        self._audio_recovery_count=0;self._audio_recovery_bytes=0
        self.output_dir=output_dir;self.backend=backend;self.monitor_backend=monitor_backend;self.clock_factory=clock_factory;self.session_factory=session_factory
        self.tuning=runtime_tuning()
        self.window_settle_ns=self.tuning.window_settle_ms*1_000_000
        self.executor=executor;self.auto_game_dir=auto_game_dir;self.sleep_fn=sleep_fn
        self.auto_game_delay_s=(self.tuning.auto_game_delay_ms/1000 if auto_game_delay_s is None
                                else float(auto_game_delay_s))
        self._follow_requested=False;self._follow_clock=None;self._follow_candidate=None;self._follow_has_bound=False;self._follow_open_failures=0;self._selected_window_title=''
        self._shell_focus_ns=None
        self.session=None;self._cancel_video=None;self.target=None;self.target_pid=None;self.target_kind='monitor';self.tracked_window_title='';self.status=TrayStatus.IDLE;self.error=''
        self.stop_requested=threading.Event();self.emergency=threading.Event();self.last_drop_count=0;self.last_segments=0;self.notice='';self.committed_label_ticks=0;self.committed_valid_ticks=0
        self.feedback=RecordingFeedback();self.feedback_bridge=feedback_bridge;self.feedback_segments=[];self._feedback_ends_ordered=True;self.feedback_root=None
        self.score_hud=None   # latest mod_bridge reading for the score overlay; None until a packet arrives this session
        self.capture_input=bool(capture_input);self.observer_factory=observer_factory;self.observer=None
        self.game_name_override=None;self.exe_aliases={};self.active_game_name=None;self.active_exe_key=None
        self.record_audio=bool(record_audio);self.audio_source_factory=audio_source_factory;self.audio_sidecar=None;self.mic_error=''
        self.monitor_tracking_probe=None;self._monitor_tracking_job=None
        self.tracking_hwnd=None;self.tracking_pid=None;self.tracking_name='';self._tracking_pending=None
        self._retired_game_audio=[];self._process_audio_spans={};self._last_error_snapshot=None
        self.storage_level='';self.storage_notice='';self.storage_free_bytes=None;self.storage_reserve_bytes=None
        self.pending_capture_notice=''
        self._storage_next_check=0.

    def set_game_name(self,name):
        from ..dataset.mixed import sanitize_game_name
        if name is not None and not isinstance(name,str):raise ValueError('game name must be text or None')
        self.game_name_override=sanitize_game_name(name) if name is not None and name.strip() else None
    def set_exe_aliases(self,aliases):
        # Same config boundary as the GUI/disk preference path; own a fresh copy.
        from .prefs import RecordingPrefs
        self.exe_aliases=RecordingPrefs(exe_aliases=aliases).exe_aliases
    def _resolve_root(self,pid=None,*,monitor_rect=None,resolved=False):
        from ..dataset.mixed import resolve_game_folder,sanitize_game_name
        raw_name=self.tracking_name if resolved else ''
        if not resolved and pid is not None and self.backend is not None and hasattr(self.backend,'process_name'):
            raw_name=self.backend.process_name(pid) or ''
        elif not resolved and pid is None and self.backend is not None and hasattr(self.backend,'foreground_process_name'):
            try:raw_name=self.backend.foreground_process_name(monitor_rect=monitor_rect) or ''
            except TypeError:raw_name=self.backend.foreground_process_name() or ''
        self.active_exe_key=sanitize_game_name(raw_name) if raw_name else None
        if not self.auto_game_dir:return self.output_dir
        name=recording_folder_name(self.game_name_override,self.exe_aliases,self.active_exe_key,pid=pid)
        return resolve_game_folder(self.output_dir,name)
    def uses_monitor_video(self):
        return self.target_kind=='monitor' or _recording_monitor_area(self.session) is not None

    def _deployment_root(self,root,target):
        # A pre-existing dataset may describe the other view. Keep each view in
        # its own dataset and let CaptureSession validate every other field.
        root=Path(root)
        info=root/'meta'/'info.json'
        if info.is_file():
            stored=json.loads(info.read_text(encoding='utf8'))
            contract=stored.get('deployment_contract') or {}
            other='window_client' if target=='monitor' else 'monitor'
            if stored.get('action_format')==ACTION_WIRE_FORMAT and contract.get('capture_target')==other:
                from ..dataset.mixed import resolve_game_folder
                suffix='window-client' if target=='window_client' else 'monitor'
                if self.auto_game_dir:
                    return resolve_game_folder(self.output_dir,f'{root.name[:63-len(suffix)]}-{suffix}')
                return resolve_game_folder(root,suffix)
        return root

    def select_target(self,hwnd):
        if self.session is not None or self._follow_requested:raise RuntimeError('stop recording before changing target')
        try:
            state=self.backend.status(hwnd)
        except OSError:
            if self.monitor_backend is None:raise
            self.select_active_window()
            return None
        if not state.valid:
            if self.monitor_backend is None:raise ValueError('invalid selected window')
            self.select_active_window()
            return None
        self.target=hwnd;self.target_pid=state.pid;self.target_kind='window'
        try:
            rows=self.backend.list_windows() if hasattr(self.backend,'list_windows') else ()
        except OSError:
            rows=()
        self._selected_window_title=next((row['title'] for row in rows if row['hwnd']==hwnd),'')
        self.tracked_window_title=self._selected_window_title
        from ..dataset.mixed import sanitize_game_name
        try:
            name=self.backend.process_name(state.pid) if hasattr(self.backend,'process_name') else ''
        except OSError:
            name=''
        self.active_exe_key=sanitize_game_name(name) if name else None
        return state
    def select_monitor(self):
        if self.session is not None or self._follow_requested:raise RuntimeError('stop recording before changing target')
        self.target=None;self.target_pid=None;self.target_kind='monitor';self.tracked_window_title=''
    def select_active_window(self):
        if self.session is not None or self._follow_requested:raise RuntimeError('stop recording before changing target')
        self.target_kind='active_window';self.target=None;self.target_pid=None;self.tracked_window_title='';self.active_game_name=None;self.active_exe_key=None
    def _update_monitor_tracking(self,clock=None,*,force=False,monitor_rect=None):
        if monitor_rect is None and (area := _recording_monitor_area(self.session)) is not None:
            x,y,width,height=area
            monitor_rect=(x,y,x+width,y+height)
        selected=(self.target,self.target_pid,self._selected_window_title) if self.target_kind=='window' and self.target is not None else None
        query=partial(query_monitor_target,self.backend,selected,monitor_rect=monitor_rect)
        probe=self.monitor_tracking_probe
        try:
            if probe is None or self.session is None or force:
                _,candidate,selection_invalid,name=query()
            else:
                # A slow lookup holds at most this one slot. A later recording
                # never consumes a result from an earlier recording or selection.
                key=(self.session.session_id,self.target_kind,self.target,self.target_pid,monitor_rect)
                job=self._monitor_tracking_job
                if job is None:
                    self._monitor_tracking_job=(key,probe.submit(query))
                    return
                old_key,future=job
                if not future.done():return
                self._monitor_tracking_job=(key,probe.submit(query))
                if old_key!=key:return
                stamp,candidate,selection_invalid,name=future.result()
                if time.monotonic()-stamp>.5:return
        except (OSError,ValueError) as error:
            candidate=None;selection_invalid=False;name=None
            if not self.audio_finalize_notice:self.notice='창 추적 불가 · 전체 화면 녹화: '+str(error)
        else:
            if self.notice.startswith('창 추적 불가 · 전체 화면 녹화: '):self.notice=''
        if selection_invalid:
            self.target=None;self.target_pid=None;self.target_kind='active_window'
        key=(candidate.state.hwnd,candidate.state.pid) if candidate is not None else (None,None)
        now=clock.now_ns() if clock is not None else time.monotonic_ns()
        if not force and key==(self.tracking_hwnd,self.tracking_pid):
            if candidate is not None:self.tracked_window_title=candidate.title
            self._tracking_pending=None;return
        if not force and self.session is not None:
            self._tracking_pending, stable = _settle_window_candidate(self._tracking_pending, key, now, self.window_settle_ns)
            if not stable:return
            # One episode has one process-audio owner; keep video running while
            # bounded storage cannot yet accept the metadata boundary.
            if self.session.segment is not None and self.session._seal() is False:return
        if self.game_audio is not None and self.tracking_pid!=key[1]:
            audio=self.game_audio;audio.stop_capture();self.game_audio=None;self._retired_game_audio.append(audio)
        self.tracking_hwnd,self.tracking_pid=key;self._tracking_pending=None
        self.tracked_window_title=candidate.title if candidate is not None else ''
        self.tracking_name=name or ''
        from ..dataset.mixed import sanitize_game_name
        self.active_exe_key=sanitize_game_name(self.tracking_name) if self.tracking_name else None
        if self.session is not None:
            self.session.tracking_metadata=dict(hwnd=key[0],pid=key[1],process_name=self.tracking_name,title=self.tracked_window_title)
            self.session._log('tracking',**self.session.tracking_metadata)
            if self.game_audio is None:self._game_audio_start(clock)
            self.session.process_audio=self.game_audio
            self._collect_retired_game_audio()
    def _collect_retired_game_audio(self,*,session=None,all_done=False,discard_empty=False):
        session=self.session if session is None else session
        pending={id(getattr(segment.owner,'process_audio',None)) for segment,_ in session.pending_seals} if session is not None and not all_done else set()
        waiting=[]
        for audio in self._retired_game_audio:
            if id(audio) in pending:waiting.append(audio);continue
            spans=self._process_audio_spans.pop(id(audio),[])
            self._queue_audio_finalizer(audio,tuple(spans),session=session,discard_empty=discard_empty)
        self._retired_game_audio=waiting
    def record_error_snapshot(self,state):
        """One local diagnostic per changed error; never fails recording cleanup."""
        if state.get('status')!='error':self._last_error_snapshot=None;return
        key=(state.get('error'),state.get('tracking_mode'),state.get('target_kind'))
        if key==self._last_error_snapshot:return
        self._last_error_snapshot=key
        try:
            path=Path(self.output_dir)/'diagnostics/recorder_errors.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
            row=dict(time_ns=time.time_ns(),error=state.get('error'),capture_kind=state.get('target_kind'),tracking_mode=state.get('tracking_mode'),tracking_pid=state.get('tracking_pid'),capture=state.get('capture'))
            with path.open('a',encoding='utf8') as out:out.write(json.dumps(row,ensure_ascii=False)+'\n')
        except OSError:pass  # Preserve the actual capture error if diagnostics cannot be written.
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
        if self.session is None:return
        self._follow_open_failures=0;self._follow_has_bound=True
        if self.notice.startswith('창 연결 대기:'):self.notice=''
    def _shell_video_allowed(self):
        now=self._follow_clock.now_ns()
        if getattr(self.backend,'shell_has_focus',lambda:False)():
            self._shell_focus_ns=now
            return True
        foreground=getattr(self.backend,'foreground_handle',None)
        if (self._shell_focus_ns is not None and now-self._shell_focus_ns<=SHELL_FOCUS_GAP_NS
                and foreground is not None and foreground()==0):
            return True
        self._shell_focus_ns=None
        return False

    def _poll_follow(self):
        candidate=self._follow_foreground()
        session=self.session
        if candidate is None:
            self._follow_candidate=None
            if session is not None:
                shell_has_focus=getattr(self.backend,'shell_has_focus',None)
                session.finish_shell_gap(shell_has_focus,max_wait_ns=SHELL_FOCUS_GAP_NS)
                if self._shell_video_allowed():return 'shell_video'
                foreground=getattr(self.backend,'foreground_handle',None)
                if shell_has_focus is not None and foreground is not None and foreground()==0 and session.geometry is not None:
                    if session.stage_shell_gap(lambda:foreground()==0 or shell_has_focus()):return False
                else:
                    session._drop('focus_lost')
            self.status=TrayStatus.PAUSED_FOCUS;return False
        if session is not None:session.finish_shell_gap(None)
        self._shell_focus_ns=None
        key=(candidate.state.hwnd,candidate.state.pid)
        if self.session is None and not self._follow_has_bound and self._follow_open_failures==0:
            self._open_follow_window(candidate);return self.session is not None
        if self.session is not None and key==(self.target,self.target_pid):
            self._follow_candidate=None;self.tracked_window_title=candidate.title;return True
        if self.session is not None:self.session._drop('focus_lost')
        self.status=TrayStatus.PAUSED_FOCUS;now=self._follow_clock.now_ns()
        self._follow_candidate, stable = _settle_window_candidate(self._follow_candidate, key, now, self.window_settle_ns)
        if not stable:return False
        self._open_follow_window(candidate);return self.session is not None
    def list_windows(self):return self.backend.list_windows()

    def _check_storage(self,path,*,force=False):
        now=time.monotonic()
        if not force and now<self._storage_next_check:return True
        self._storage_next_check=now+recording_storage.CHECK_INTERVAL_S
        queued=sum(size for future,_,_,size in self._audio_jobs if not future.done())
        queued+=sum(size for _,_,_,size in self._audio_waiting)
        active=([self.game_audio] if self.game_audio is not None else [])+self._retired_game_audio
        try:
            reserve=recording_storage.stop_reserve_bytes(self.session,self.audio_sidecar,active,queued)
            free=recording_storage.free_bytes(path)
        except OSError:
            self.storage_free_bytes=None;self.storage_reserve_bytes=None
            self.storage_level='critical';self.storage_notice='녹화 저장 위치의 여유 공간을 확인할 수 없어요.'
            return False
        self.storage_free_bytes=free;self.storage_reserve_bytes=reserve
        if free<=reserve:
            self.storage_level='critical'
            self.storage_notice=f'저장 공간 부족 · 남은 {free/recording_storage.MIB:.0f} MiB'
            return False
        hysteresis=128*recording_storage.MIB if self.storage_level=='warning' else 0
        if free<=reserve+recording_storage.WARNING_HEADROOM_BYTES+hysteresis:
            self.storage_level='warning'
            self.storage_notice=f'저장 공간이 줄고 있어요 · 남은 {free/recording_storage.MIB:.0f} MiB'
        else:
            self.storage_level='';self.storage_notice=''
        return True

    def _stop_for_storage(self):
        self.storage_level='stopped';self.storage_notice+=' · 녹화 중단'
        try:
            if self.game_audio is not None:self.game_audio.stop_capture()
        finally:
            self.stop()

    def start(self):
        if self.stop_requested.is_set():return
        self._collect_cancel_video()
        if self._cancel_video is not None:
            self.notice='이전 영상 저장 중 · 완료 후 녹화 가능'
            return
        if self.session is None and not self._follow_requested and not self._check_storage(self.output_dir,force=True):
            self.storage_notice+=' · 녹화 시작 보류'
            return
        if self.target_kind == 'window' and self.session is None and self.monitor_backend is not None:
            try:
                selected = self.backend.status(self.target)
            except OSError:
                selected = None
            if (selected is None or not selected.valid or selected.pid != self.target_pid
                    or not selected.visible or selected.minimized or min(selected.width, selected.height) < 2):
                return self._start_capture(use_monitor_fallback=True)
        if self.uses_monitor_video() or self.target_kind!='active_window':return self._start_capture()
        if self._follow_requested:
            self.emergency.clear()
            if self.status!=TrayStatus.ERROR:self.status=TrayStatus.PAUSED_FOCUS
            return
        if self.observer is not None:raise RuntimeError('input observer teardown pending; stop before restarting')
        from ..capture.backend import QPCClock
        requested_at=time.perf_counter()
        self._shell_focus_ns=None
        self._follow_clock=(self.clock_factory or QPCClock)();self._follow_requested=True;self._follow_candidate=None;self._follow_has_bound=False;self._follow_open_failures=0
        self.target=None;self.target_pid=None;self.tracked_window_title='';self.active_game_name=None;self.active_exe_key=None
        self.emergency.clear();self.error='';self.status=TrayStatus.PAUSED_FOCUS
        self.last_drop_count=0;self.last_segments=0;self.committed_label_ticks=0;self.committed_valid_ticks=0;self.audio_finalize_errors.clear();self.audio_finalize_notice=''
        self.feedback_root=self.output_dir
        try:
            activate=getattr(self.backend,'activate_window_at_record',None)
            foreground=self._follow_foreground() if activate is not None else None
            with (activate(foreground.state) if foreground is not None else nullcontext()) as adopt:
                self.notice=self._cue('start')
                # One continuous mic/QPC epoch across per-window roots.
                self._audio_start(self._follow_clock)
                candidate=self._follow_foreground()
                if candidate is not None:self._open_follow_window(candidate)
                if self.session is not None:
                    profile=getattr(self.session,'performance',None)
                    if profile is not None:self.session.record_requested_at=requested_at
                    if adopt is not None and not self.stop_requested.is_set():
                        adopt(self.backend.status(self.target),profile)
        except BaseException as error:
            try:self.stop(cue=False,save_continuous_audio=False)
            finally:self.status=TrayStatus.ERROR;self.error=str(error)
            raise
    def _start_capture(self,*,clock=None,cue=True,internal=False,use_monitor_fallback=False):
        started_at=time.perf_counter()
        if self.session is not None:
            self.emergency.clear()
            return
        if self.observer is not None:raise RuntimeError('input observer teardown pending; stop before restarting')
        # The monitor owner can prepare its writer and input while the cue plays.
        # Keep an explicitly configured game-selection delay after the cue.
        delayed=self.auto_game_dir and self.auto_game_delay_s>0
        if cue and self.sound_player is not None and (self.uses_monitor_video() or use_monitor_fallback) and not delayed:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix='legamer-start-cue') as pool:
                return self._prepare_capture(started_at,clock=clock,cue=cue,internal=internal,cue_pool=pool,use_monitor_fallback=use_monitor_fallback)
        return self._prepare_capture(started_at,clock=clock,cue=cue,internal=internal,use_monitor_fallback=use_monitor_fallback)

    def _prepare_capture(self,started_at,*,clock,cue,internal,cue_pool=None,use_monitor_fallback=False):
        stages={} if os.environ.get('LEGAMER_CAPTURE_PROFILE')=='1' else None
        phase_start=started_at
        def mark_startup(stage):
            nonlocal phase_start
            if stages is not None:
                now=time.perf_counter()
                stages[stage]=now-phase_start
                phase_start=now
        from .session import UiCaptureSession,MonitorCaptureSession
        from ..capture.backend import QPCClock
        monitor_video=self.uses_monitor_video() or use_monitor_fallback
        cue_future=None
        if monitor_video:
            from ..capture.monitor import leftmost_monitor
            mark_startup('start_entry')
            cue_future=cue_pool.submit(self._cue,'start') if cue_pool is not None else None
            cue_error=self._cue('start') if cue and cue_future is None else ''
            mark_startup('start_chime_dispatch' if cue_future is not None else 'start_chime')
            if self.auto_game_dir and self.auto_game_delay_s>0:self.sleep_fn(self.auto_game_delay_s)
            monitor=leftmost_monitor(self.monitor_backend.monitors());handle=monitor.handle;backend=self.monitor_backend
            monitor_rect=(monitor.left,monitor.top,monitor.right,monitor.bottom)
            self._update_monitor_tracking(force=True,monitor_rect=monitor_rect)
            tracking_resolved=(self.tracking_pid is not None or hasattr(self.backend,'topmost_window'))
            capture_root=self._resolve_root(self.tracking_pid,monitor_rect=monitor_rect,resolved=tracking_resolved)
            factory=self.session_factory or MonitorCaptureSession
        else:
            if self.target is None:raise ValueError('select a target window')
            selected=self.backend.status(self.target)
            if not selected.valid or selected.pid!=self.target_pid:raise ValueError('selected window was replaced; select it again')
            mark_startup('start_entry')
            cue_error=self._cue('start') if cue else ''
            mark_startup('start_chime')
            handle=self.target;backend=self.backend;capture_root=self._resolve_root(selected.pid);factory=self.session_factory or UiCaptureSession
        capture_target='monitor' if monitor_video else 'window_client'
        capture_root=self._deployment_root(capture_root,capture_target)
        clock=clock or (self.clock_factory or QPCClock)()
        mark_startup('start_target')
        if Path(capture_root).resolve()!=Path(self.output_dir).resolve() and not self._check_storage(capture_root,force=True):
            if internal:self._stop_for_storage()
            else:self.storage_notice+=' · 녹화 시작 보류'
            return
        try:
            options={}
            from ..core.deployment import DeploymentContract
            if not self.capture_input and self.motion is not None and self.motion.motion_profile!='UI_PIXEL':raise ValueError('raw counts require input capture')
            recipe=dict(frame_size=LEGACY_SQUARE_HW,spatial_recipe='full-target-bilinear-square-v1')
            if getattr(backend,'spatial_recipe',None):
                from ..core.action import MotionSpec
                recipe=dict(frame_size=CANVAS_HW,spatial_recipe=backend.spatial_recipe,motion=self.motion or MotionSpec(axis_range=(8192.,8192.)))
            elif self.motion is not None:recipe['motion']=self.motion
            if recipe.get('motion') is not None:recipe['action_profile']=recipe['motion'].profile
            options.update(action_format=ACTION_WIRE_FORMAT,deployment_contract=DeploymentContract.for_capture(capture_target,**recipe).to_dict(),goal_source='user',motion=recipe.get('motion'))
            if self.capture_input:
                from ..capture.raw_input import RawInputObserver
                observer_options = dict(enabled=True, monitor_mode=monitor_video, action_format=ACTION_WIRE_FORMAT)
                if self.observer_factory is None and options.get('motion') is not None:
                    observer_options['motion_profile'] = options['motion'].motion_profile
                self.observer = (self.observer_factory or RawInputObserver)(
                    handle, backend, clock, **observer_options)
                if getattr(self.observer,'capture_input',False) is not True:raise ValueError('observer must support supervised input capture')
                if hasattr(self.observer,'start'):self.observer.start()
                options['observer']=self.observer
            mark_startup('start_input')
            self.session=factory(capture_root,handle,backend=backend,clock=clock,**options)
            if getattr(self.session,'performance',None) is not None:self.session.record_requested_at=started_at
            self.active_game_name=Path(capture_root).name
            self._feedback_start(capture_root)
            if monitor_video:
                self.session.monitor_capture_area=(monitor.left,monitor.top,monitor.width,monitor.height)
                self.session.tracking_metadata=dict(hwnd=self.tracking_hwnd,pid=self.tracking_pid,process_name=self.tracking_name,title=self.tracked_window_title)
            if not internal:
                self.emergency.clear();self.notice=''
                self.committed_label_ticks=0;self.committed_valid_ticks=0
            self.error='';self.last_drop_count=0;self.last_segments=0;self.score_hud=None;self.status=TrayStatus.RECORDING
            mark_startup('start_session')
            if cue_future is not None:
                cue_error=cue_future.result()
                mark_startup('start_chime_wait')
            if cue_error:self.notice=cue_error
            if not internal:
                from ..core.recording_profile import profile_scope
                with profile_scope(getattr(self.session,'performance',None)):
                    needs_dxgi_setup=getattr(backend,'needs_dxgi_setup',None) if monitor_video and self.live_subtitles and self.record_audio else None
                    self._audio_start(clock,defer_preview=needs_dxgi_setup is not None and needs_dxgi_setup(monitor))
            mark_startup('start_microphone')
            self._game_audio_start(clock)
            if use_monitor_fallback:
                fallback_notice='선택한 창을 사용할 수 없어 모니터 전체 녹화 중'
                self.notice=' · '.join(filter(None, (fallback_notice, self.notice)))
            mark_startup('start_game_audio')
            self.session.process_audio=self.game_audio
            if not internal:self.audio_finalize_errors.clear();self.audio_finalize_notice=''
            if getattr(self.session,'performance',None) is not None:
                self.session.performance.add('record_start',time.perf_counter()-started_at)
                if stages is not None:
                    for stage,seconds in stages.items():self.session.performance.add(stage,seconds)
        except BaseException as error:
            if internal:raise   # the follow owner cleans partial opens while retaining its mic
            try:self.stop(cue=False,save_continuous_audio=False)
            finally:self.status=TrayStatus.ERROR;self.error=str(error)
            raise
    def _cue(self,name):
        """Play a chime; a failed one is reported as notice text, never fails the recording."""
        if self.sound_player is None:return ''
        try:self.sound_player(name)
        except (OSError,RuntimeError) as error:return f'알림음 재생 실패: {error}'
        return ''
    def _close_observer(self,session):
        if self.observer is not None:
            # Keep the reference on failed teardown so stop() can retry it.
            if getattr(session,'observer',None) is self.observer and hasattr(session,'close_input'):
                session.close_input()
            else:
                self.observer.close()
            self.observer=None
    def set_record_audio(self,enabled):
        """I/O-owner command: an active sidecar finishes unchanged; next start reads this."""
        self.record_audio=bool(enabled)
    def _audio_start(self,clock,*,defer_preview=False):
        self.mic_error=''
        if not self.record_audio:return
        from ..runtime.voice_capture import RecordingAudioSidecar,WindowsMicSource
        try:
            source=(self.audio_source_factory or WindowsMicSource)()
            preview=None
            if self.live_subtitles:
                from ..runtime.live_subtitles import LiveSubtitlePreview,DEFAULT_MODEL
                preview=LiveSubtitlePreview(self.live_subtitle_model or DEFAULT_MODEL,deferred=defer_preview)
            self._collect_audio_finalizers()
            defer_exports=len(self._audio_jobs)+len(self._audio_waiting)>=self.tuning.audio_backlog
            self.audio_sidecar=RecordingAudioSidecar(source,spool_dir=Path(self.feedback_root)/'.audio-pending',clock=clock.now_ns,
                                                     live_preview=preview,defer_preview=defer_preview,defer_exports=defer_exports,indexed_session=True)
            if self.session is not None:self._bind_audio_export()
        except (OSError,ValueError) as error:self.mic_error=str(error);self.notice='Microphone unavailable: '+str(error);self.audio_sidecar=None
    def set_record_game_audio(self,enabled):self.record_game_audio=bool(enabled)
    def _game_audio_start(self,clock):
        if not self.record_game_audio:return
        pid=self.tracking_pid if self.uses_monitor_video() else self.target_pid
        if not pid:self.notice='전체 화면 녹화 중 · 프로세스 오디오 대기';return
        from ..runtime.game_audio import ProcessGameAudio
        try:self.game_audio=(self.game_audio_factory or ProcessGameAudio)(pid,self.feedback_root,clock.now_ns)
        except Exception as error:self.notice='게임 소리 녹음 불가: '+str(error);self.game_audio=None
    def _bind_audio_export(self):
        if self.audio_sidecar is None:self.session.audio_commit=None;return
        if hasattr(self.session,'use_audio_export_queue'):
            self.session.use_audio_export_queue(self.audio_sidecar.audio_exports)
            self.session.audio_commit=self.audio_sidecar.commit
        else:self.session.audio_commit=self.audio_sidecar.queue_commit
    def _collect_mic_export_errors(self,audio=None):
        audio=self.audio_sidecar if audio is None else audio
        queue=getattr(audio,'audio_exports',None)
        if queue is not None:
            for error in queue.take_errors():self._audio_finalize_failed(audio.path,error)
    def _feedback_start(self,root):
        self.feedback_root=root;self.feedback_segments=[];self._feedback_ends_ordered=True
        self.session.feedback_commit=self._feedback_committed
        self._bind_audio_export()
    def _feedback_committed(self,segment):
        coverage=getattr(segment,'label_coverage',None)
        if coverage is not None:
            self.committed_label_ticks+=coverage['total']
            self.committed_valid_ticks+=coverage['retained']
        span=(segment.episode_id,segment.meta.start_ns,segment.frames[-1]['available_ns'])
        if self.feedback_segments and span[2] < self.feedback_segments[-1][2]:
            self._feedback_ends_ordered = False
        self.feedback_segments.append(span)
        audio=getattr(getattr(segment,'owner',None),'process_audio',None)
        if audio is not None:self._process_audio_spans.setdefault(id(audio),[]).append(span)
        self.feedback.flush(self.feedback_root)
        if getattr(segment,'audio_commit_error',None):self.notice='Microphone sidecar not saved: '+segment.audio_commit_error
        elif self.audio_sidecar is not None and not getattr(segment,'audio_commit_done',False):
            # Custom session factories may own their commit lifecycle. Real
            # CaptureSession has already queued its independent audio export.
            try:self.audio_sidecar.queue_commit(self.feedback_root,segment.episode_id,start_ns=segment.meta.start_ns,end_ns=segment.frames[-1]['available_ns']);segment.audio_commit_done=True
            except (OSError,ValueError,RuntimeError) as error:self.notice='Microphone sidecar not saved: '+str(error)
    def mark_feedback(self,reward,*,event_tag,window_ms=4000,source='hotkey',score=None,outcome=None):
        if self.session is None or self.status!=TrayStatus.RECORDING or self.emergency.is_set():return False
        now=self.session.clock.now_ns();segment=self.session.segment
        cutoff = now - window_ms * 1_000_000
        spans = self.feedback_segments
        # CaptureSession commits segments in order. A custom session may not.
        if self._feedback_ends_ordered:
            spans = spans[bisect_left(spans, cutoff, key=lambda span: span[2]):]
        targets = [eid for eid, start, end in spans if start <= now and end >= cutoff]
        if segment is not None and segment.meta.start_ns <= now and now >= cutoff:
            targets.append(segment.episode_id)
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
        self._collect_mic_export_errors()
        if self.stop_requested.is_set() or self._cancel_video is not None:return
        if self.status==TrayStatus.ERROR:return
        if self.session is None and not self._follow_requested:
            if self.uses_monitor_video() and self.monitor_backend is not None:self._update_monitor_tracking(force=True)
            return
        try:
            from ..core.recording_profile import measure
            with measure('recording_storage_check'):
                room=self._check_storage(getattr(self.session,'root',self.output_dir))
            if not room:
                self._stop_for_storage()
                return
            if self.emergency.is_set():
                if self.session is not None and self.session.discontinuity!='emergency':self.session._drop('emergency')
                self.status=TrayStatus.PAUSED_FOCUS;return
            follow=True
            if self.uses_monitor_video() and self.session is not None:
                with measure('monitor_tracking'):self._update_monitor_tracking(self.session.clock)
            elif self._follow_requested:
                follow=self._poll_follow()
                if not follow:return
            if self.session is None or self.stop_requested.is_set():return
            with measure('feedback_drain'):self._drain_feedback()
            with measure('session_poll_call'):
                if self._follow_requested:
                    accepted=self.session.poll(shell_video=follow=='shell_video',shell_focus=self._shell_video_allowed)
                else:
                    accepted=self.session.poll()
            audio=self.audio_sidecar
            if accepted and audio is not None and getattr(audio,'preview_deferred',False) and not self.stop_requested.is_set():
                from ..core.recording_profile import profile_scope
                with profile_scope(getattr(self.session,'performance',None)), measure('subtitle_after_first_frame'):
                    audio.start_live_preview()
            self.status=TrayStatus.RECORDING if accepted else TrayStatus.PAUSED_FOCUS
            if self._retired_game_audio:
                with measure('retired_audio_collect'):self._collect_retired_game_audio()
            game=self.game_audio
            schedule=getattr(game,'queue_live_export',None)
            mic_queue=getattr(self.audio_sidecar,'audio_exports',None)
            if (schedule is not None and not self._audio_jobs and not getattr(self.session,'pending_seals',())
                    and (mic_queue is None or not mic_queue.pending)):
                with measure('game_audio_schedule'):
                    schedule(self._process_audio_spans.get(id(game),()))
        except OSError as error:
            if error.errno==errno.ENOSPC and self.session is not None and self.storage_level!='stopped':
                self.storage_notice='저장 공간 부족 · 쓰기 실패'
                try:self._stop_for_storage()
                except Exception as seal_error:self.status=TrayStatus.ERROR;self.error=str(seal_error)
                return
            self.status=TrayStatus.ERROR;self.error=str(error);return
        except Exception as error:self.status=TrayStatus.ERROR;self.error=str(error);return
        from ..capture.monitor import BLACK_REASON
        if self.session.discontinuity==BLACK_REASON:self.notice=BLACK_NOTICE   # kept until the next start: one plain line, not a flood
        self.last_drop_count=self.session.drop_count;self.last_segments=getattr(self.session,'committed_count',self.session.segment_index)
    @property
    def pending_audio_jobs(self):
        return self.audio_backlog()['queue_depth']

    def audio_backlog(self):
        now=time.perf_counter()
        active=[(queued,size) for future,_,queued,size in self._audio_jobs if not future.done()]
        active.extend((queued,size) for _,_,queued,size in self._audio_waiting)
        oldest=round(max((now-queued for queued,_ in active),default=0.)*1000)
        pending=len(active);raw_bytes=sum(size for _,size in active)
        queue=getattr(self.audio_sidecar,'audio_exports',None)
        if queue is not None:
            mic=queue.snapshot()
            pending+=mic['pending']
            if mic['pending'] or mic['deferred']:
                raw_bytes+=self.audio_sidecar.frames*2
                oldest=max(oldest,mic['oldest_ms'])
        return dict(queue_depth=pending,oldest_wait_ms=oldest,pending_raw_bytes=raw_bytes,
                    deferred_segments=mic['deferred'] if queue is not None else 0,
                    retained_jobs=self._audio_recovery_count,retained_raw_bytes=self._audio_recovery_bytes)
    def _audio_finalize_failed(self,raw,error):
        # Keep the cause inside the native tray's ~127-character tooltip budget.
        self.audio_finalize_notice=f'오디오 저장 실패: {str(error)[:48]} · {Path(raw).name}'
        self.audio_finalize_errors.append(f'{error} · {raw}');del self.audio_finalize_errors[:-8]
        self.notice=self.audio_finalize_notice
    def _submit_audio_finalizers(self):
        """I/O owner: one encoder, at most the configured number of submitted jobs; tiny FIFO descriptors wait."""
        from concurrent.futures import ThreadPoolExecutor
        while self._audio_waiting and len(self._audio_jobs)<self.tuning.audio_finalize_slots:
            audio,segments,queued,size=self._audio_waiting.popleft()
            try:
                if self._audio_executor is None:self._audio_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='legamer-audio-finalize')
                future=self._audio_executor.submit(audio.finalize,segments)
                self._audio_jobs.append((future,str(audio.path),queued,size))
            except Exception as error:self._audio_finalize_failed(audio.path,error)
    def _collect_audio_finalizers(self):
        pending=[]
        for future,raw,queued,size in self._audio_jobs:
            if not future.done():pending.append((future,raw,queued,size));continue
            try:future.result()
            except Exception as error:self._audio_finalize_failed(raw,error)
        self._audio_jobs=pending;self._submit_audio_finalizers()
    def _queue_audio_finalizer(self,audio,segments,*,episodes_only=False,session=None,discard_empty=False):
        session=self.session if session is None else session
        if session is not None and getattr(session,'performance',None) is not None:audio.performance=session.performance
        segments=tuple(segments);self._collect_audio_finalizers()
        # A failed video close can leave this source's episodes uncommitted.
        # Persist their clock/spans but do not run an empty/partial export that
        # would unlink the only raw audio needed to recover those episodes.
        unresolved=[]
        if session is not None:
            candidates=[segment for segment,_ in session.pending_seals]
            if session.segment is not None:candidates.append(session.segment)
            unresolved=[segment for segment in candidates if getattr(segment.owner,'process_audio',None) is audio or (getattr(audio,'audio_exports',None) is not None and getattr(segment.owner,'audio_exports',None) is audio.audio_exports)]
        has_indexed_spans=episodes_only and getattr(audio,'indexed_session',False) and audio.episode_exports
        if episodes_only and not unresolved and not has_indexed_spans and not audio.audio_exports.pending and not audio.deferred_path.exists():
            # Without queued output, cancelling may release the empty or unneeded spool immediately.
            try:audio.discard(replay_deferred=False)
            finally:self._collect_mic_export_errors(audio)
            return
        options = {'episodes_only': True} if episodes_only else {}
        recovery_spans = tuple((segment.episode_id, segment.meta.start_ns, segment.frames[-1]['available_ns'])
                               for segment in unresolved if segment.frames)
        try:
            if discard_empty and not segments and not unresolved:
                discard = getattr(audio, 'discard_unprepared', None)
                if discard is not None:
                    discard()
                    return
            audio.prepare_finalization(segments + recovery_spans, **options)
        except Exception as error:
            self._audio_finalize_failed(audio.path, error)
            return
        if unresolved:
            self._audio_finalize_failed(audio.path,'video not committed; raw audio and clock retained')
            if not hasattr(audio,'audio_exports'):return
            audio.commit_failed=True;audio.retain_for_recovery=True
        try:size=audio.raw_size() if hasattr(audio,'raw_size') else audio.path.stat().st_size
        except OSError:size=0
        # Preserve one stopped-source slot for the currently recording mic.
        reserve=self.audio_sidecar is not None and self.audio_sidecar is not audio
        if len(self._audio_jobs)+len(self._audio_waiting)>=self.tuning.audio_backlog-reserve:
            retain=getattr(audio,'retain_unqueued_finalization',None)
            if retain is not None:retain()
            self._audio_recovery_count+=1;self._audio_recovery_bytes+=size
            self.audio_finalize_notice='오디오 저장 대기 한도 · 원본과 복구 기록 보존'
            return
        self._audio_waiting.append((audio,segments,time.perf_counter(),size));self._submit_audio_finalizers()
    def wait_audio_finalizers(self,timeout=None):
        """Drain parked+submitted saves; timeout never cancels work or removes raw."""
        from concurrent.futures import wait,FIRST_COMPLETED
        deadline=None if timeout is None else time.monotonic()+timeout
        if self._cancel_video is not None:
            remaining=None if deadline is None else max(0.,deadline-time.monotonic())
            _,pending=wait([future for _,future in self._cancel_video.pending_seals],timeout=remaining)
            if pending:return False
            self._collect_cancel_video()
        while True:
            self._collect_audio_finalizers()
            if not self._audio_jobs and not self._audio_waiting:
                if self._audio_executor is not None:self._audio_executor.shutdown(wait=True);self._audio_executor=None
                return True
            remaining=None if deadline is None else max(0.,deadline-time.monotonic())
            if remaining==0:return False
            wait([item[0] for item in self._audio_jobs],timeout=remaining,return_when=FIRST_COMPLETED)
    def _close_capture_backends(self):
        backends=(self.backend,) if self.monitor_backend is self.backend else (self.backend,self.monitor_backend)
        for backend in backends:
            if hasattr(backend,'close'):backend.close()

    def _release_capture_devices(self,session):
        try:self._close_observer(session)
        finally:self._close_capture_backends()

    def _finish_capture(self,session,*,preserve_mic=False,save_continuous_audio=True,devices_stopped=False):
        """Close the writer and hand its audio spans to the existing save lane."""
        try:
            if session is not None:
                session.close()
                self.feedback.flush(self.feedback_root)
        finally:
            try:
                if self.game_audio is not None:
                    audio=self.game_audio;self.game_audio=None
                    if not devices_stopped:audio.stop_capture()
                    spans=self._process_audio_spans.pop(id(audio),[])
                    if self.monitor_backend is None:spans=self.feedback_segments
                    self._queue_audio_finalizer(audio,tuple(spans),session=session,discard_empty=not save_continuous_audio)
                self._collect_retired_game_audio(session=session,all_done=True,discard_empty=not save_continuous_audio)
            finally:
                if self.audio_sidecar is not None and not preserve_mic:
                    audio=self.audio_sidecar;self.audio_sidecar=None
                    self._queue_audio_finalizer(audio,(),episodes_only=not save_continuous_audio,session=session)

    def _defer_cancel_video(self,session):
        """Leave the old dataset and feedback context with its existing sealer."""
        self._drain_feedback()
        if self.audio_sidecar is not None:self.audio_sidecar.stop_capture()
        if self.game_audio is not None:self.game_audio.stop_capture()
        self._release_capture_devices(session)
        self._follow_requested=False;self._follow_candidate=None;self._follow_clock=None
        self.last_drop_count=session.drop_count;self.last_segments=session.committed_count
        self.session=None;self._cancel_video=session;self.score_hud=None
        self.status=TrayStatus.IDLE;self.stop_requested.clear()
        self.notice=self._cue('stop') or '이전 영상 백그라운드 저장 중'

    def _collect_cancel_video(self):
        session=self._cancel_video
        if session is None or any(not f.done() for _,f in session.pending_seals):return
        try:self._finish_capture(session,save_continuous_audio=False,devices_stopped=True)
        except Exception as error:
            self.status=TrayStatus.ERROR;self.error=str(error)
            return
        finally:
            self._cancel_video=None
            self.last_drop_count=session.drop_count;self.last_segments=session.committed_count
            self.stop_requested.clear()
        if self.notice in ('이전 영상 백그라운드 저장 중','이전 영상 저장 중 · 완료 후 녹화 가능'):
            self.notice=''

    def stop(self,*,cue=True,preserve_mic=False,save_continuous_audio=True):
        """Acknowledge stopped capture after mic input stops; saving continues with its own status."""
        if self._cancel_video is not None:
            self.stop_requested.clear()
            return
        if not preserve_mic:self.request_finalize()
        session=self.session;was_active=session is not None or self._follow_requested
        early_cue=cue and was_active and save_continuous_audio and not preserve_mic
        if not preserve_mic:self._follow_requested=False;self._follow_candidate=None;self._follow_clock=None
        try:
            try:
                if self.audio_sidecar is not None and not preserve_mic:self.audio_sidecar.stop_capture()
                if early_cue:self.notice=self._cue('stop') or self.notice
            finally:
                try:
                    if session is not None:self._drain_feedback()
                finally:self._finish_capture(session,preserve_mic=preserve_mic,save_continuous_audio=save_continuous_audio)
        except BaseException as error:
            self.status=TrayStatus.ERROR;self.error=str(error);raise
        else:
            self.status=TrayStatus.IDLE
        finally:
            if session is not None:
                self.last_drop_count=session.drop_count;self.last_segments=getattr(session,'committed_count',session.segment_index)
            self.session=None;self.score_hud=None
            try:
                self._release_capture_devices(session)
            except BaseException as error:
                self.status=TrayStatus.ERROR;self.error=str(error);raise
            finally:
                if not preserve_mic:self.stop_requested.clear()
        if was_active and cue and not early_cue:self.notice=self._cue('stop') or self.notice
    def cancel(self):
        self.request_finalize()
        if self.session is None:
            self.stop(save_continuous_audio=False);return None
        try:
            discarded=self.session.cancel_current_segment()
            if discarded:self.feedback.discard(discarded)
            session=self.session
            if any(not future.done() for _,future in getattr(session,'pending_seals',())):
                self._defer_cancel_video(session)
            return discarded
        except BaseException as error:
            # Preserve a refused/failed discard as pending data, never seal it as
            # a successful recording while releasing the writer and native hooks.
            try:
                if self.session.segment is not None:
                    self.session.segment.close();self.session.segment=None
            finally:
                try:self.stop(cue=False,save_continuous_audio=False)
                finally:self.status=TrayStatus.ERROR;self.error=str(error)
            raise
        finally:
            if self.session is not None:self.stop(save_continuous_audio=False)
    def snapshot(self):
        self._collect_cancel_video()
        self._collect_audio_finalizers()
        # The last session's folder name only names the target while that session runs; an idle re-pick must not show the old game.
        name=(self.active_game_name if self.auto_game_dir and self.session is not None else None) or self.game_name_override or self.exe_aliases.get(self.active_exe_key) or self.active_exe_key or ''
        monitor_video=self.uses_monitor_video()
        backend=self.monitor_backend if monitor_video else self.backend
        shown=(self.tracked_window_title or name)
        if monitor_video:
            label='모니터 전체'
            if self.tracking_pid is not None:label+=' · '+(self.tracked_window_title or self.tracking_name)
        else:
            label='활성 창 대기 중' if self.target is None else (f'{shown} · 창' if shown else '선택한 창')
        backlog=self.audio_backlog()
        return dict(tracked_window_title=self.tracked_window_title,tracked_game_name=name,tracked_target_label=label,pending_audio_jobs=backlog['queue_depth'],audio_backlog=backlog,audio_finalize_errors=list(self.audio_finalize_errors),audio_finalize_notice=self.audio_finalize_notice,game_name_override=self.game_name_override,active_game_name=self.active_game_name if self.session is not None else None,active_exe_key=self.active_exe_key,auto_game_dir=self.auto_game_dir,status=self.status.value,target=self.target,target_pid=self.target_pid,target_kind='monitor' if monitor_video else self.target_kind,
            capture=(self.session.hwnd,self.session.pid) if self.session is not None else None,recording_monitor_area=_recording_monitor_area(self.session),tracking_mode=self.target_kind,tracking_target=self.target,tracking_pid=self.tracking_pid,tracking_hwnd=self.tracking_hwnd,tracking_process_name=self.tracking_name,error=self.error,drop_count=self.last_drop_count,
            waiting_for_window_focus=bool(not monitor_video and self.status==TrayStatus.PAUSED_FOCUS and not self.emergency.is_set()
                and (self._follow_requested and self.session is None
                     or getattr(self.session,'discontinuity',None) in ('focus_lost','capture_focus_lost','post_capture_focus_lost'))),
            storage_backpressure=bool(self.session is not None and self.status==TrayStatus.PAUSED_FOCUS and self.session.discontinuity=='seal_backpressure'),
            storage_level=self.storage_level,storage_notice=self.storage_notice,
            pending_capture_notice=self.pending_capture_notice,
            storage_free_bytes=self.storage_free_bytes,storage_reserve_bytes=self.storage_reserve_bytes,
            input_state_ready=bool(getattr(self.session,'input_state_ready',False)),
            label_ticks=self.committed_label_ticks,valid_label_ticks=self.committed_valid_ticks,
            segment_count=self.last_segments,pending_video_segments=len(self._cancel_video.pending_seals) if self._cancel_video is not None else 0,saving=self.stop_requested.is_set(),active=self.session is not None or self._follow_requested,emergency=self.emergency.is_set(),notice=self.notice,score_hud=dict(self.score_hud) if self.score_hud else None,audio_recording=self.audio_sidecar is not None and self._cancel_video is None,record_audio_next=self.record_audio,mic_meter=self.audio_sidecar.meter() if self.audio_sidecar is not None else (dict(device='마이크 연결 오류',error=self.mic_error,rms_db=-120.,too_quiet=True) if self.mic_error else None),mic_error=self.mic_error,game_audio_recording=self.game_audio is not None and self._cancel_video is None,
            capture_backend=getattr(backend,'backend_name','gdi'),capture_fallback=getattr(backend,'fallback_reason',''),black_frame_active=getattr(getattr(backend,'detector',None),'active',False),input_recording=bool(self.session is not None and getattr(self.session,'input_enabled',False) and self.observer is not None and not getattr(self.observer,'closed',False) and not getattr(self.observer,'error',None)))
