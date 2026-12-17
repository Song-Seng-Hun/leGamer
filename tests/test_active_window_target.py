"""Follow-target state/ownership with synthetic windows and codecs; no live desktop."""
import os,json,threading,wave
from dataclasses import replace
from pathlib import Path
import pytest
os.environ['QT_QPA_PLATFORM']='offscreen';os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
from legamer.capture.backend import WindowState
from legamer.ui.state import SessionController
from test_step3 import FakeClock,FakeBackend

class Windows(FakeBackend):
    def __init__(self,clock):
        super().__init__(clock);self.current=None
        self.rows={123:WindowState(123,42,width=320,height=240),456:WindowState(456,84,width=320,height=240),
                   800:WindowState(800,os.getpid(),width=300,height=200),801:WindowState(801,99,width=300,height=200),
                   802:WindowState(802,98,width=1,height=1),803:WindowState(803,97,visible=False,width=300,height=200)}
        self.classes={801:'Shell_TrayWnd'};self.titles={123:'Game A',456:'Game B'}
    def status(self,hwnd):return replace(self.rows[hwnd],foreground=self.current==hwnd)
    def foreground_window(self):
        from legamer.capture.backend import ForegroundWindow
        if self.current is None:return None
        return ForegroundWindow(self.status(self.current),self.titles.get(self.current,''),self.classes.get(self.current,'GameWindow'))
    def process_name(self,pid):return {42:'game-a.exe',84:'game-b.exe'}.get(pid,'shell.exe')


@pytest.mark.parametrize('entry',['capture_race','null_before_shell'])
def test_shell_keeps_video_masks_input_and_preserves_app_switch_delay(tmp_path,entry):
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.capture.backend import CaptureTargetChanged
    from legamer.core.window_labels import SHELL_FOCUS_VIDEO_ONLY
    from legamer.dataset import ReplayEnv,list_episodes
    import pyarrow.parquet as pq

    observers=[]
    def observer_factory(hwnd,backend,clock,**kwargs):
        observer=BufferedInputObserver(hwnd,backend,clock,state_reader=lambda:([False]*112,[True]*112),
                                       action_format=kwargs['action_format'])
        observers.append(observer)
        return observer

    ctrl,clock,backend,_,_=setup(tmp_path,capture_input=True,observer_factory=observer_factory,action_format='action-v2')
    backend.shell_has_focus=lambda:backend.current==801
    backend.foreground_handle=lambda:backend.current or 0
    capture=backend.capture_client
    def capture_after_input(state,**kwargs):
        if entry=='capture_race' and clock.t-origin==200_000_000 and not kwargs:
            backend.current=801
            raise CaptureTargetChanged('focus_lost')
        return capture(state)
    backend.capture_client=capture_after_input
    backend.current=123
    ctrl.select_active_window()
    ctrl.start()
    try:
        session=ctrl.session
        origin=clock.t
        for ms in (0,50,100,150):
            clock.t=origin+ms*1_000_000;ctrl.poll()
        # A pending input is discarded when the shell takes focus.
        observers[0].emit('down','W')
        for ms in (200,250,300,350):
            if (ms==200 and entry=='null_before_shell') or ms==300:backend.current=None
            if ms in (250,350):backend.current=801
            clock.t=origin+ms*1_000_000;ctrl.poll()
            assert ctrl.session is session and ctrl.status.value=='recording'
            assert not observers[0].accepting
            if ms==200 and entry=='null_before_shell':
                assert session.captured_frames==4 and session.drop_count==0
            else:
                assert not session.segment.frames[-1]['cursor_valid']
        backend.current=123
        for ms in (400,450,500,550):
            clock.t=origin+ms*1_000_000;ctrl.poll()
        assert ctrl.session is session and session.captured_frames==12 and session.drop_count==0
        backend.current=456
        clock.t=origin+600_000_000;ctrl.poll()
        clock.t=origin+949_000_000;ctrl.poll()
        assert ctrl.session is session and ctrl.status.value=='paused_focus'
        clock.t=origin+950_000_000;ctrl.poll()
        assert ctrl.target==456 and ctrl.session is not session
    finally:
        finish(ctrl)
    root=tmp_path/'game-a'
    episode,=list_episodes(root)
    replay=ReplayEnv(root,episode)
    assert len(replay.frames)==12
    if entry=='null_before_shell':
        buffered=replay.frames[4]
        assert buffered['capture_ns']==origin+200_000_000
        assert buffered['available_ns']>=origin+250_000_000
        assert not buffered['cursor_valid']
    assert [e.value['reason'] for e in replay.raw if e.kind=='boundary']==[SHELL_FOCUS_VIDEO_ONLY]
    assert all(e.channel!='W' for e in replay.raw)
    rows=pq.read_table(root/'signals'/f'{episode}.parquet').to_pylist()
    assert all(not row['loss_mask'] for row in rows[4:8])
    assert any(row['loss_mask'] for row in rows[:4])
    assert any(row['loss_mask'] for row in rows[8:])


@pytest.mark.parametrize('next_window',[None,123,456])
def test_unconfirmed_shell_frame_is_never_written(tmp_path,next_window):
    from legamer.dataset import ReplayEnv,list_episodes

    ctrl,clock,backend,_,_=setup(tmp_path)
    backend.shell_has_focus=lambda:backend.current==801
    backend.foreground_handle=lambda:backend.current or 0
    backend.capture_client=lambda state,**kwargs:FakeBackend.capture_client(backend,state)
    backend.current=123
    ctrl.select_active_window()
    ctrl.start()
    session=ctrl.session
    try:
        origin=clock.t
        ctrl.poll()
        backend.current=None
        clock.t=origin+50_000_000;ctrl.poll()
        assert session.captured_frames==1 and session.drop_count==0
        backend.current=next_window
        clock.t=origin+100_000_000;ctrl.poll()
        assert session.drop_count>=1
    finally:
        finish(ctrl)
    root=tmp_path/'game-a'
    times=[row['capture_ns'] for episode in list_episodes(root) for row in ReplayEnv(root,episode).frames]
    assert times and origin+50_000_000 not in times


def test_null_foreground_grace_requires_recent_shell_and_expires(tmp_path):
    ctrl,clock,backend,_,_=setup(tmp_path)
    ctrl._follow_clock=clock
    backend.shell_has_focus=lambda:backend.current==801
    backend.foreground_handle=lambda:backend.current or 0
    assert not ctrl._shell_video_allowed()
    backend.current=801
    assert ctrl._shell_video_allowed()
    backend.current=None
    clock.t+=50_000_000
    assert ctrl._shell_video_allowed()
    clock.t+=26_000_000
    assert not ctrl._shell_video_allowed()
    backend.current=801
    assert ctrl._shell_video_allowed()
    backend.current=456
    assert not ctrl._shell_video_allowed()
    backend.current=None
    assert not ctrl._shell_video_allowed()


def setup(root,**kw):
    clock=FakeClock();backend=Windows(clock);clocks=[]
    def factory():clocks.append(clock);return clock
    cues=[];ctrl=SessionController(root,backend=backend,clock_factory=factory,auto_game_dir=True,sound_player=cues.append,**kw)
    return ctrl,clock,backend,cues,clocks


def frames(ctrl,clock):
    ctrl.poll();clock.t+=100_000_000;ctrl.poll()


def finish(ctrl):
    ctrl.stop();assert ctrl.wait_audio_finalizers(15)


@pytest.mark.parametrize('change,cls',[({},'GameWindow'),({'pid':os.getpid()},'GameWindow'),({},'Progman'),({},'WorkerW'),({},'Shell_SecondaryTrayWnd'),({},'NotifyIconOverflowWindow'),({'width':1},'GameWindow'),({'visible':False},'GameWindow'),({'minimized':True},'GameWindow')])
def test_foreground_filter(change,cls):
    from legamer.capture.backend import ForegroundWindow,capture_foreground
    state=replace(WindowState(1,42,width=320,height=240),**change)
    candidate=ForegroundWindow(state,'title',cls)
    assert (capture_foreground(candidate) is not None)==(not change and cls=='GameWindow')


def test_waiting_intent_then_valid_window_without_monitor_fallback(tmp_path):
    from legamer.ui.border import capture_area
    ctrl,clock,backend,cues,clocks=setup(tmp_path)
    try:
        ctrl.select_active_window();ctrl.start();state=ctrl.snapshot()
        assert state['active'] and state['status']=='paused_focus' and state['capture'] is None
        assert state['waiting_for_window_focus']
        assert state['tracked_target_label']=='활성 창 대기 중' and state['target_kind']=='active_window'
        class ForbiddenMonitor:
            def monitors(self):pytest.fail('active-window waiting must not fall back to monitor')
        assert capture_area(state,backend,ForbiddenMonitor()) is None
        backend.current=123;frames(ctrl,clock);state=ctrl.snapshot()
        assert state['status']=='recording' and state['target']==123 and state['target_pid']==42
        assert state['tracked_window_title']=='Game A' and state['active_game_name']=='game-a' and len(clocks)==1
        assert cues==['start']
    finally:finish(ctrl)
    assert cues==['start','stop']


def test_debounce_preserves_identity_pauses_self_and_switches_without_chimes(tmp_path):
    ctrl,clock,backend,cues,clocks=setup(tmp_path)
    try:
        backend.current=123;ctrl.select_active_window();ctrl.start();frames(ctrl,clock);old=ctrl.session
        backend.current=800;ctrl.poll();state=ctrl.snapshot()
        assert state['status']=='paused_focus' and state['target']==123 and state['tracked_window_title']=='Game A'
        backend.current=456;ctrl.poll();clock.t+=200_000_000;ctrl.poll()
        assert ctrl.session is old and ctrl.target==123
        backend.current=123;ctrl.poll();assert ctrl.session is old
        backend.current=456;ctrl.poll();clock.t+=349_000_000;ctrl.poll()
        assert ctrl.session is old and ctrl.target==123
        clock.t+=1_000_000;ctrl.poll();frames(ctrl,clock)
        assert old.closed and ctrl.target==456 and ctrl.target_pid==84 and ctrl.session.clock is clock
        assert ctrl.snapshot()['tracked_window_title']=='Game B' and cues==['start'] and len(clocks)==1
        from legamer.dataset import list_episodes
        assert list_episodes(tmp_path/'game-a') and ctrl.feedback_root==tmp_path/'game-b'
    finally:finish(ctrl)
    assert cues==['start','stop']


def test_switch_keeps_mic_clock_and_rebinds_observer_and_game_audio(tmp_path,monkeypatch):
    from test_step9g_voice_goals import FakeAudioSource
    from legamer.runtime.game_audio import ProcessGameAudio
    import legamer.runtime.game_audio as mod
    sources=[];games=[];order=[];release=threading.Event();original=mod.encode_pcm_flac
    def encode(*a,**kw):assert release.wait(20);return original(*a,**kw)
    monkeypatch.setattr(mod,'encode_pcm_flac',encode)
    def mic():source=FakeAudioSource();sources.append(source);return source
    from legamer.capture.input_observer import BufferedInputObserver
    class Observer(BufferedInputObserver):
        def __init__(self,hwnd,backend,clock,**kw):
            super().__init__(hwnd,backend,clock,state_reader=lambda:([False]*112,[True]*112))
        def start(self):order.append(('open',self.hwnd))
        def close(self):
            if not self.closed:order.append(('close',self.hwnd))
            super().close()
    class GameCapture:
        def __init__(self,**kw):self.path=kw['output_path']
        def start(self):pass
        def stop(self):
            with wave.open(self.path,'wb') as out:out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(b'\1\0'*64000)
    def game(pid,root,now):obj=ProcessGameAudio(pid,root,now,capture_factory=GameCapture);games.append(obj);return obj
    ctrl,clock,backend,cues,clocks=setup(tmp_path,record_audio=True,audio_source_factory=mic,capture_input=True,observer_factory=Observer,record_game_audio=True,game_audio_factory=game)
    try:
        backend.current=123;ctrl.select_active_window();ctrl.start();audio=ctrl.audio_sidecar;audio.pump();frames(ctrl,clock)
        backend.current=456;ctrl.poll();clock.t+=400_000_000;ctrl.poll();frames(ctrl,clock)
        assert ctrl.audio_sidecar is audio and not audio.closed and len(sources)==1 and len(clocks)==1
        assert order.index(('close',123))<order.index(('open',456)) and len(games)==2 and games[0].closed
        assert ctrl.pending_audio_jobs>=1 and cues==['start']
    finally:release.set();finish(ctrl)
    assert audio.closed and sources[0].stopped
    from legamer.dataset import list_episodes
    for folder in ('game-a','game-b'):
        ids=list_episodes(tmp_path/folder);assert ids
        for eid in ids:
            assert (tmp_path/folder/'audio'/f'{eid}.micref').is_file() and (tmp_path/folder/'game_audio'/f'{eid}.flac').is_file(), ctrl.audio_finalize_errors


def test_emergency_does_not_auto_resume_waiting_and_pref_is_opt_in(tmp_path):
    from legamer.ui.prefs import RecordingPrefs
    prefs=RecordingPrefs();assert prefs.capture_target=='monitor'
    prefs.set_capture_target('active_window');prefs.save(tmp_path/'prefs.json');assert RecordingPrefs.load(tmp_path/'prefs.json').capture_target=='active_window'
    assert RecordingPrefs.from_dict({'version':1}).capture_target=='monitor'
    with pytest.raises(ValueError):prefs.set_capture_target('anything')
    ctrl,clock,backend,cues,clocks=setup(tmp_path/'data')
    try:
        ctrl.select_active_window();ctrl.start();ctrl.request_emergency();backend.current=123;ctrl.poll()
        assert ctrl.session is None and ctrl.snapshot()['active'] and ctrl.status.value=='paused_focus'
        ctrl.start();ctrl.poll();assert ctrl.session is not None and cues==['start']
    finally:finish(ctrl)


def test_stop_during_switch_seal_never_opens_replacement(tmp_path):
    ctrl,clock,backend,cues,_=setup(tmp_path)
    try:
        backend.current=123;ctrl.select_active_window();ctrl.start();frames(ctrl,clock)
        old=ctrl.session;close=old.close
        def stop_while_sealing():close();ctrl.request_emergency()
        old.close=stop_while_sealing
        backend.current=456;ctrl.poll();clock.t+=400_000_000;ctrl.poll()
        assert old.closed and ctrl.session is None and ctrl.snapshot()['emergency']
        assert ctrl.target is None and cues==['start']
        ctrl.start();ctrl.poll();assert ctrl.session is None
        clock.t+=400_000_000;ctrl.poll();assert ctrl.target==456 and ctrl.session is not None
    finally:finish(ctrl)


def test_pid_replacement_and_mode_change_guard(tmp_path):
    ctrl,clock,backend,cues,_=setup(tmp_path)
    try:
        ctrl.select_active_window();ctrl.start()
        for choose in (ctrl.select_monitor,ctrl.select_active_window,lambda:ctrl.select_target(123)):
            with pytest.raises(RuntimeError,match='stop recording'):choose()
        backend.current=123;frames(ctrl,clock);old=ctrl.session
        backend.rows[123]=replace(backend.rows[123],pid=84)
        ctrl.poll();clock.t+=400_000_000;ctrl.poll();frames(ctrl,clock)
        assert old.closed and ctrl.target==123 and ctrl.target_pid==84
        assert ctrl.active_game_name=='game-b' and cues==['start']
    finally:finish(ctrl)


def test_tray_choice_persists_and_worker_command_routes(tmp_path,monkeypatch):
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import TrayApp,IoWorker
    from legamer.ui.prefs import RecordingPrefs
    app=QApplication.instance() or QApplication([])
    tray=TrayApp(tmp_path/'data',demo=True);tray.demo_timer.stop();tray.preview_timer.stop()
    tray.prefs_path=tmp_path/'prefs.json'
    tray.apply_state(dict(tray.state,active=False,status='idle'))
    try:
        tray.menu.windows.actions()[0].trigger()
        assert tray.state['target_kind']=='active_window' and tray.state['tracking_mode']=='active_window'
        assert RecordingPrefs.load(tray.prefs_path).capture_target=='active_window'
        assert '최상단 창 (자동)' in tray.menu.windows.title()
        # Active waiting intent disables changes exactly like an open capture.
        tray.apply_state(dict(tray.state,active=True,status='paused_focus'))
        tray.action('monitor');assert tray.prefs.capture_target=='active_window'
        tray.apply_state(dict(tray.state,active=False,status='idle'))
        tray.action('monitor');assert RecordingPrefs.load(tray.prefs_path).capture_target=='monitor'
        ctrl,clock,backend,_,_=setup(tmp_path/'worker');worker=IoWorker(ctrl)
        worker.command('active_window',None);assert ctrl.target_kind=='active_window'
        worker.command('record',None);assert ctrl.snapshot()['active'] and ctrl.session is None
        worker.command('save',None);assert not ctrl.snapshot()['active']
        # Restart reads persisted target before the I/O worker accepts record commands.
        import legamer.capture.backend as module
        import legamer.capture.monitor as monitor
        monkeypatch.setattr(module,'Win32Backend',lambda **kw:backend)
        monkeypatch.setattr(monitor,'MonitorBackend',lambda **kw:object())
        restored=IoWorker(ctrl,max_long_side=640,capture_target='active_window');restored.initialize()
        try:assert ctrl.target_kind=='active_window' and ctrl.status.value=='idle'
        finally:restored.shutdown()
    finally:tray.cleanup();app.processEvents()


def test_native_foreground_metadata_skips_own_title_and_rechecks_focus():
    from types import SimpleNamespace
    from legamer.capture.backend import Win32Backend
    backend=Win32Backend.__new__(Win32Backend)
    backend.status=lambda hwnd:WindowState(hwnd,os.getpid(),width=320,height=240)
    def forbidden(*args):pytest.fail('own GUI must not receive a synchronous title query')
    backend.u=SimpleNamespace(GetForegroundWindow=lambda:123,GetClassNameW=forbidden,GetWindowTextW=forbidden)
    assert backend.foreground_window() is None
    backend.process_name=lambda pid:'game.exe'
    backend._tracking_attributes=lambda hwnd:dict(ex_style=0,cloaked=False,owner=0)
    calls=iter((123,456));backend.status=lambda hwnd:WindowState(hwnd,42,width=320,height=240)
    def text(hwnd,out,size):out.value='Game A';return 6
    def kind(hwnd,out,size):out.value='GameWindow';return 10
    backend.u=SimpleNamespace(GetForegroundWindow=lambda:next(calls),GetClassNameW=kind,GetWindowTextW=text)
    assert backend.foreground_window() is None  # no stale candidate when focus changes during metadata read


def test_phone_snapshot_reports_waiting_and_bound_target_without_new_fields():
    from legamer.ui.phone_remote import status_snapshot
    waiting=status_snapshot(dict(active=True,status='paused_focus',target_kind='active_window',tracked_target_label='활성 창 대기 중'))
    assert waiting['active'] and waiting['target_label']=='활성 창 대기 중'
    bound=status_snapshot(dict(active=True,status='recording',target_kind='active_window',active_game_name='game-a',tracked_target_label='game-a · 창'))
    assert bound['target_label']=='game-a · 창'


def test_idle_poll_after_emergency_stop_stays_idle(tmp_path):
    ctrl,clock,backend,cues,_=setup(tmp_path)
    ctrl.select_active_window();ctrl.start();ctrl.request_emergency();ctrl.stop();ctrl.poll()
    assert ctrl.status.value=='idle' and not ctrl.snapshot()['active'] and cues==['start','stop']


@pytest.mark.parametrize('exe',['StartMenuExperienceHost.exe','SearchHost.exe','TextInputHost.exe','explorer.exe'])
def test_native_shell_process_is_not_a_capture_candidate(exe):
    from types import SimpleNamespace
    from legamer.capture.backend import Win32Backend
    backend=Win32Backend.__new__(Win32Backend);backend.status=lambda hwnd:WindowState(hwnd,42,width=320,height=240)
    backend.process_name=lambda pid:exe
    def forbidden(*args):pytest.fail('shell process must be excluded before title query')
    backend.u=SimpleNamespace(GetForegroundWindow=lambda:123,GetClassNameW=forbidden,GetWindowTextW=forbidden)
    assert backend.foreground_window() is None


def test_changed_foreground_during_seal_clears_target_and_settles_again(tmp_path):
    from legamer.ui.border import capture_area
    ctrl,clock,backend,cues,_=setup(tmp_path)
    backend.rows[789]=WindowState(789,126,width=320,height=240)
    try:
        backend.current=123;ctrl.select_active_window();ctrl.start();frames(ctrl,clock)
        old=ctrl.session;close=old.close
        def changed_while_sealing():close();backend.current=789
        old.close=changed_while_sealing
        backend.current=456;ctrl.poll();clock.t+=400_000_000;ctrl.poll()
        state=ctrl.snapshot()
        assert old.closed and state['active'] and state['capture'] is None and state['target'] is None
        assert state['tracked_window_title']=='' and state['active_game_name'] is None and state['tracked_target_label']=='활성 창 대기 중'
        assert capture_area(state,backend,None) is None
        ctrl.poll();clock.t+=100_000_000;ctrl.poll();assert ctrl.session is None
        clock.t+=300_000_000;ctrl.poll();assert ctrl.target==789 and ctrl.session is not None and cues==['start']
    finally:finish(ctrl)


def test_rebind_constructor_failure_keeps_mic_and_cleans_partial_observer(tmp_path):
    from test_step9g_voice_goals import FakeAudioSource
    from legamer.capture.input_observer import BufferedInputObserver
    observers=[]
    def observer(hwnd,backend,clock,**kw):
        obj=BufferedInputObserver(hwnd,backend,clock,state_reader=lambda:([False]*112,[True]*112));observers.append(obj);return obj
    ctrl,clock,backend,cues,clocks=setup(tmp_path,record_audio=True,audio_source_factory=FakeAudioSource,capture_input=True,observer_factory=observer)
    try:
        backend.current=123;ctrl.select_active_window();ctrl.start();mic=ctrl.audio_sidecar;mic.pump();frames(ctrl,clock)
        def failed(*args,**kw):raise OSError('window closed during open')
        ctrl.session_factory=failed
        backend.current=456;ctrl.poll();clock.t+=400_000_000;ctrl.poll()
        state=ctrl.snapshot()
        assert state['active'] and state['status']=='paused_focus' and state['error']=='' and state['target'] is None
        assert ctrl.audio_sidecar is mic and not mic.closed and len(clocks)==1 and all(o.closed for o in observers)
        assert 'window closed during open' in state['notice']
        ctrl.session_factory=None;ctrl.poll();assert ctrl.session is None
        clock.t+=400_000_000;ctrl.poll();frames(ctrl,clock)
        assert ctrl.target==456 and ctrl.status.value=='recording' and ctrl.audio_sidecar is mic and cues==['start']
    finally:finish(ctrl)
    assert mic.closed


def test_failed_fixed_selection_does_not_overwrite_persisted_auto_preference(tmp_path):
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import TrayApp,IoWorker
    from legamer.ui.prefs import RecordingPrefs
    app=QApplication.instance() or QApplication([])
    tray=TrayApp(tmp_path/'tray',demo=True);tray.demo_timer.stop();tray.preview_timer.stop()
    tray.apply_state(dict(tray.state,active=False,status='idle'));tray.prefs_path=tmp_path/'prefs.json'
    tray.action('active_window');ctrl,clock,backend,_,_=setup(tmp_path/'worker');ctrl.select_active_window()
    backend.rows[999]=WindowState(999,0,valid=False)
    worker=IoWorker(ctrl);worker.target_selected.connect(tray.capture_target_selected);worker.changed.connect(tray.apply_state)
    tray.command.connect(worker.command);tray.demo=False
    try:
        tray.action('select',999)
        assert RecordingPrefs.load(tray.prefs_path).capture_target=='active_window' and ctrl.target_kind=='active_window'
        tray.action('select',123)
        assert RecordingPrefs.load(tray.prefs_path).capture_target=='active_window' and ctrl.target_kind=='window'
    finally:tray.demo=True;tray.cleanup();app.processEvents()


def test_persistent_first_bind_failure_has_backoff_and_stops_after_three(tmp_path):
    calls=[];ctrl,clock,backend,cues,_=setup(tmp_path)
    def failed(*args,**kw):calls.append(clock.now_ns());raise OSError('output directory unavailable')
    ctrl.session_factory=failed;backend.current=123
    try:
        ctrl.select_active_window();ctrl.start();assert len(calls)==1
        for _ in range(30):clock.t+=50_000_000;ctrl.poll()
        assert len(calls)==3 and ctrl.status.value=='error' and '3' in ctrl.error
        assert all(b-a>=350_000_000 for a,b in zip(calls,calls[1:]))
        for _ in range(10):clock.t+=50_000_000;ctrl.poll()
        assert len(calls)==3 and cues==['start']
    finally:finish(ctrl)
