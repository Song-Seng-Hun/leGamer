"""Actual tray-controller-recorded labels and mic sidecars; no native hooks/devices."""
import os
from pathlib import Path
from dataclasses import replace
import json,subprocess,sys,wave
import pytest
import pyarrow.parquet as pq
from legamer.capture.input_observer import BufferedInputObserver,Win32InputObserver,KBDLLHOOKSTRUCT,MSLLHOOKSTRUCT
from legamer.capture.monitor import MonitorInfo
from legamer.ui.state import SessionController
from legamer.dataset import ReplayEnv,list_episodes
from legamer.dataset.window import LeGamerWindowDataset
from legamer.dataset.mixed import MixedGameDataset
from test_step3 import FakeClock,FakeBackend
from test_step6a_input_labels import ApiStub


class MonitorFake(FakeBackend):
    def monitors(self):
        s=self.state;return [MonitorInfo(123,s.origin_x,s.origin_y,s.origin_x+s.width,s.origin_y+s.height)]


class TrackingObserver(BufferedInputObserver):
    def __init__(self,handle,backend,clock,*,enabled,monitor_mode,action_format):
        assert enabled is True;self.monitor_mode=monitor_mode;self.starts=0;self.closes=0
        super().__init__(handle,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format=action_format)
    def start(self):self.starts+=1
    def close(self):self.closes+=1;super().close()


def controller(root,kind='window',**kwargs):
    c=FakeClock();b=MonitorFake(c);observers=[]
    def factory(*a,**kw):o=TrackingObserver(*a,**kw);observers.append(o);return o
    ctrl=SessionController(root,backend=b,monitor_backend=b,clock_factory=lambda:c,capture_input=True,observer_factory=factory,**kwargs)
    if kind=='window':ctrl.select_target(123)
    return ctrl,c,b,observers


def frames(ctrl,c,observer):
    origin=c.t;ctrl.poll()
    c.t=origin+60_000_000;observer.emit('down','W')
    c.t=origin+100_000_000;ctrl.poll()
    c.t=origin+120_000_000;observer.emit('move',value=(4,0));observer.emit('down','LMB');observer.emit('up','LMB')
    for delta in (150,200,250,300):c.t=origin+delta*1_000_000;ctrl.poll()


def test_monitor_native_parser_bounds_injection_geometry_and_headless_guard(monkeypatch):
    c=FakeClock();b=MonitorFake(c);o=Win32InputObserver(123,b,c,enabled=True,monitor_mode=True,api=ApiStub())
    o.poll(b.state,c);o.handle_window_event(3,999)
    key=KBDLLHOOKSTRUCT();key.scanCode=0x11;o.handle_keyboard(0x100,key)
    mouse=MSLLHOOKSTRUCT();mouse.pt.x=50;mouse.pt.y=60;o.handle_mouse(0x201,mouse)
    batch=o.poll(b.state,c);assert [(e.kind,e.channel) for e in batch]==[('down','W'),('down','LMB')]
    key.flags=0x10;o.handle_keyboard(0x100,key);batch=o.poll(b.state,c)
    assert any(e.value=='injected_keyboard' for e in batch) and not any(e.kind=='down' for e in batch)
    mouse.flags=1;o.handle_mouse(0x201,mouse);assert any(e.value=='injected_mouse' for e in o.poll(b.state,c))
    mouse.flags=0;mouse.pt.x=0;o.handle_mouse(0x201,mouse);assert not any(e.kind=='down' for e in o.poll(b.state,c))
    b.state=replace(b.state,cursor_x=0);o.handle_keyboard(0x100,key);batch=o.poll(b.state,c);assert not any(e.kind=='down' for e in batch) and not o.accepting
    b.state=replace(b.state,cursor_x=40);o.poll(b.state,c);b.state=replace(b.state,width=400)
    batch=o.poll(b.state,c);assert any(e.kind=='boundary' and e.value['reason']=='geometry_changed' for e in batch)
    o.close();native=Win32InputObserver(123,b,c,enabled=True,monitor_mode=True)
    with pytest.raises(PermissionError,match='headless'):native.start()
    assert native.thread is None


@pytest.mark.parametrize('kind',['window','monitor'])
def test_controller_records_supervised_ticks_and_both_loaders(tmp_path,kind):
    root=tmp_path/kind;ctrl,c,b,observers=controller(root,kind);ctrl.start();o=observers[0]
    assert o.starts==1 and o.monitor_mode is (kind=='monitor') and ctrl.snapshot()['input_recording']
    frames(ctrl,c,o);ctrl.stop();assert o.closed and o.closes>=1 and not ctrl.snapshot()['input_recording']
    eid=list_episodes(root)[0];replay=ReplayEnv(root,eid);metadata=json.loads(replay.marker['capture_json']);info=json.loads((root/'meta/info.json').read_text())
    assert metadata['supervised_input_enabled'] and info['schema_version']=='0.5'
    assert any(row['loss_mask'] for row in pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist())
    ds=LeGamerWindowDataset(root,split='train');assert any(ds[i]['action_loss_mask'].any() for i in range(len(ds)))
    mixed=MixedGameDataset({'game':root},keep_idle_ratio=1.);assert mixed.games['game']
    assert any(e.kind=='down' and e.channel=='W' for e in replay.raw)


def test_observer_closed_on_cancel_and_start_or_stop_failure(tmp_path,monkeypatch):
    ctrl,c,b,seen=controller(tmp_path/'cancel');ctrl.start();ctrl.poll();ctrl.cancel()
    assert seen[0].closed and not list_episodes(tmp_path/'cancel') and ctrl.session is None
    def broken(*args,**kwargs):raise OSError('session failed')
    ctrl,c,b,seen=controller(tmp_path/'failure',session_factory=broken)
    with pytest.raises(OSError,match='session failed'):ctrl.start()
    assert seen[0].closed and ctrl.session is None and ctrl.snapshot()['status']=='error'
    ctrl,c,b,seen=controller(tmp_path/'bad-start')
    def start_bad(self):raise OSError('hook refused')
    monkeypatch.setattr(TrackingObserver,'start',start_bad)
    with pytest.raises(OSError,match='hook refused'):ctrl.start()
    assert seen[0].closed and ctrl.session is None
    monkeypatch.undo()
    ctrl,c,b,seen=controller(tmp_path/'bad-stop');ctrl.start();session=ctrl.session
    original=session.close
    def close_bad():
        original();raise OSError('finalize failed')
    monkeypatch.setattr(session,'close',close_bad)
    with pytest.raises(OSError,match='finalize failed'):ctrl.stop()
    assert seen[0].closed and ctrl.session is None and ctrl.status.value=='error'


def test_failed_cancel_preserves_pending_without_commit_and_closes_observer(tmp_path,monkeypatch):
    ctrl,c,b,seen=controller(tmp_path/'bad-cancel');ctrl.start();ctrl.poll();segment=ctrl.session.segment
    monkeypatch.setattr(ctrl.session,'cancel_current_segment',lambda:(_ for _ in ()).throw(ValueError('refuse unexpected files')))
    with pytest.raises(ValueError,match='refuse'):ctrl.cancel()
    assert seen[0].closed and ctrl.session is None and segment.stage.is_dir() and not list_episodes(tmp_path/'bad-cancel')
    assert (tmp_path/'bad-cancel/.writer.lock').exists() == (os.name != 'nt')
    assert ctrl.status.value=='error'


def test_native_factory_failure_is_explicit_not_unlabeled_fallback(tmp_path):
    c=FakeClock();b=FakeBackend(c);ctrl=SessionController(tmp_path,backend=b,clock_factory=lambda:c,capture_input=True);ctrl.select_target(123)
    with pytest.raises(PermissionError):ctrl.start()
    assert ctrl.session is None and not ctrl.snapshot()['input_recording'] and ctrl.status.value=='error'
    assert not list_episodes(tmp_path)


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_tray_mic_preference_command_publishes_index_and_applies_next_start(tmp_path,app):
    from legamer.ui.app import TrayApp,IoWorker
    from legamer.ui.prefs import MicMode
    from test_step9g_voice_goals import FakeAudioSource
    root=tmp_path/'audio';sources=[]
    def source():s=FakeAudioSource();sources.append(s);return s
    ctrl,c,b,seen=controller(root,audio_source_factory=source);shell=TrayApp(root,demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    worker=IoWorker(ctrl);shell.controller=ctrl;shell.command.connect(worker.command)
    try:
        shell.set_mode('mic','off');assert not ctrl.record_audio
        shell.set_mode('mic','text_only');assert ctrl.record_audio and shell.prefs.mic==MicMode.TEXT_ONLY
        ctrl.start();sidecar=ctrl.audio_sidecar;sidecar.pump();frames(ctrl,c,seen[-1])
        shell.set_mode('mic','off');assert not ctrl.record_audio and ctrl.audio_sidecar is sidecar
        state=ctrl.snapshot();assert not state['record_audio_next'] and state['audio_recording']
        shell.demo=False;shell.apply_state(state);assert '입력 캡처 켜짐' in shell.tray.toolTip() and '다음 녹화부터' in shell.tray.toolTip();shell.demo=True
        ctrl.stop();assert ctrl.wait_audio_finalizers(15);eid=list_episodes(root)[0]
        from legamer.tools.stt_batch import read_mic_audio
        assert len(read_mic_audio(root/'audio'/f'{eid}.micref'))>0
        assert sources[0].stopped
        c.t+=1_000_000_000;ctrl.start();assert ctrl.audio_sidecar is None and len(sources)==1;ctrl.poll();ctrl.cancel()
        shell.cli_record_audio=True;shell.set_mode('mic','off');assert ctrl.record_audio
    finally:ctrl.stop();shell.cleanup()


def test_tray_cli_help_has_opt_out():
    repo=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/legamer_tray.py'),'--help'],capture_output=True,text=True,timeout=15)
    assert result.returncode==0 and '--no-input-capture' in result.stdout and '--record-audio' in result.stdout


@pytest.mark.parametrize('cli_audio,mic,enabled',[(False,'off',False),(False,'text_only',True),(True,'off',True)])
def test_normal_tray_constructor_uses_default_input_and_saved_mic(tmp_path,app,monkeypatch,cli_audio,mic,enabled):
    from types import SimpleNamespace
    from PySide6.QtCore import QAbstractNativeEventFilter
    from legamer.ui import app as ui
    from legamer.ui.prefs import RecordingPrefs
    import legamer.capture.backend as backend
    import legamer.capture.monitor as monitor
    prefs=RecordingPrefs();prefs.choose('mic',mic);path=tmp_path/'prefs.json';prefs.save(path)
    monkeypatch.setattr(ui,'native_allowed',lambda:True)
    monkeypatch.setattr(backend,'Win32Backend',lambda **kw:FakeBackend(FakeClock()))
    monkeypatch.setattr(monitor,'MonitorBackend',lambda **kw:MonitorFake(FakeClock()))
    monkeypatch.setattr(ui,'ReadOnlyInputPreview',lambda backend,api=None:SimpleNamespace(backend=backend,api=object()))
    monkeypatch.setattr(ui,'SideButtonToggle',lambda api:SimpleNamespace(poll=lambda mode:False))
    class Hotkeys:
        RECORD_ID=5
        def __init__(self,*a,**kw):self.errors={};self.record_key_failed=False;self.registered=set()
        def register(self):pass
        def close(self):pass
    class Filter(QAbstractNativeEventFilter):
        def __init__(self,*args):super().__init__()
        def nativeEventFilter(self,*args):return False,0
    monkeypatch.setattr(ui,'GlobalHotkeys',Hotkeys);monkeypatch.setattr(ui,'HotkeyFilter',Filter)
    # Only native initialization is stubbed; actual TrayApp/worker/QThread cleanup runs.
    monkeypatch.setattr(ui.IoWorker,'initialize',lambda self:None)
    shell=ui.TrayApp(tmp_path/'data',prefs_path=path,record_audio=cli_audio)
    try:
        assert shell.controller.capture_input is True and shell.controller.record_audio is enabled
    finally:shell.cleanup()


def test_controller_shutdown_on_io_worker_closes_input(tmp_path,app):
    from PySide6.QtCore import QThread,QMetaObject,Qt
    from legamer.ui.app import IoWorker
    ctrl,c,b,seen=controller(tmp_path);ctrl.start();worker=IoWorker(ctrl);thread=QThread();worker.moveToThread(thread);thread.start()
    try:
        QMetaObject.invokeMethod(worker,'shutdown',Qt.BlockingQueuedConnection)
        assert seen[0].closed and ctrl.session is None
    finally:thread.quit();assert thread.wait(2000)


def test_finish_quit_does_not_block_on_an_already_exiting_worker(tmp_path,app,monkeypatch):
    from types import SimpleNamespace
    from legamer.ui import app as ui
    shell=ui.TrayApp(tmp_path,demo=True);shell.demo_timer.stop();shell.preview_timer.stop();calls=[]
    # QThread.quit can leave isRunning true until the loop has actually returned.
    thread=SimpleNamespace(isRunning=lambda:True,quit=lambda:calls.append('quit'),wait=lambda ms:True)
    shell.thread=thread;shell.worker=object()
    monkeypatch.setattr(app,'quit',lambda:None)
    def invoke(*args):raise AssertionError('blocking queue to a worker whose event loop is exiting')
    monkeypatch.setattr(ui.QMetaObject,'invokeMethod',invoke)
    shell.finish_quit();shell.cleanup();assert calls==['quit','quit']
