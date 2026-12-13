"""Offscreen stop intent/feedback with a gated I/O owner; no native input/capture."""
import os,threading,time
from types import SimpleNamespace
import pytest
os.environ['QT_QPA_PLATFORM']='offscreen';os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
from PySide6.QtCore import QThread,Qt,QRect,QPoint
from PySide6.QtWidgets import QApplication,QSystemTrayIcon
from legamer.ui.app import TrayApp,IoWorker
from legamer.ui.state import SessionController,TrayStatus,overlays_wanted
from test_step3 import FakeClock,FakeBackend


@pytest.fixture(scope='module')
def app():return QApplication.instance() or QApplication([])


def wait_for(app,predicate,timeout=3):
    end=time.monotonic()+timeout
    while not predicate() and time.monotonic()<end:app.processEvents();time.sleep(.005)
    assert predicate()


# These fixtures inject an already-recording session and bypass initialize(); mark
# the I/O owner prepared explicitly so stop/retry readiness matches production.
def fake_controller(tmp_path,entered,release,fail=False):
    clock=FakeClock();backend=FakeBackend(clock);ctrl=SessionController(tmp_path,backend=backend,clock_factory=lambda:clock)
    polls=[];cues=[];ctrl.sound_player=cues.append;ctrl.feedback_root=tmp_path
    def close():
        entered.set();assert release.wait(10),'test finalizer not released'
        if fail:raise OSError('fixture save failure')
    ctrl.session=SimpleNamespace(hwnd=123,pid=42,clock=clock,close=close,cancel_current_segment=lambda:None,poll=lambda:polls.append(True) or True,drop_count=0,segment_index=0,discontinuity=None)
    ctrl.status=TrayStatus.RECORDING
    return ctrl,polls,cues


@pytest.mark.parametrize('route',['tray','menu','record_key','side_button','phone','cancel'])
def test_stop_feedback_precedes_blocked_io_and_stale_packets_cannot_revive_it(app,tmp_path,route):
    entered=threading.Event();release=threading.Event();ctrl,polls,cues=fake_controller(tmp_path/'data',entered,release)
    shell=TrayApp(tmp_path/'demo',demo=True);shell.demo_timer.stop();shell.preview_timer.stop();shell.controller=ctrl;shell.demo=False
    shell.current_area=lambda:(0,0,640,480);shell.icon_rect=lambda:QRect(0,0,24,24);shell.cursor_pos=lambda:QPoint(1,1)
    worker=IoWorker(ctrl);worker.prepared=True;thread=QThread();worker.moveToThread(thread);shell.command.connect(worker.command,Qt.QueuedConnection);worker.changed.connect(shell.apply_state)
    seen=[];shell.command.connect(lambda name,value:seen.append(name));thread.start()
    if route=='cancel':
        from legamer.core.recording_profile import RecordingProfile
        profile=RecordingProfile(tmp_path/'cancel.json')
        ctrl.session.performance=profile
    old=ctrl.snapshot();shell.apply_state(old);shell.border.show()
    for overlay in shell.overlays:overlay.show()
    try:
        if route=='tray':shell.tray.activated.emit(QSystemTrayIcon.Trigger)
        elif route=='menu':shell.menu.items['toggle'].trigger()
        elif route=='record_key':shell.hotkey_command('toggle')
        elif route=='side_button':
            shell.side_button=SimpleNamespace(poll=lambda mode:True);shell.side_button_tick();shell.side_button=None
        elif route=='phone':shell.phone_toggle.emit();app.processEvents()
        else:shell.hotkey_command('cancel')
        assert shell.state.get('saving') and ctrl.stop_requested.is_set()
        assert not shell.border.isVisible() and all(not overlay.isVisible() for overlay in shell.overlays)
        assert '저장 중' in shell.tray.toolTip() and '저장 중' in shell.menu.items['toggle'].text() and not shell.menu.items['toggle'].isEnabled()
        from legamer.ui.icons import tray_icon
        assert shell.tray.icon().pixmap(24,24).toImage()==tray_icon('idle').pixmap(24,24).toImage()
        during_save=[] if route=='cancel' else ['stop']
        wait_for(app,entered.is_set);assert not release.is_set() and cues==during_save
        shell.apply_state(dict(old,black_frame_active=True));shell.border_tick()
        assert shell.state['saving'] and not shell.border.isVisible() and not overlays_wanted(shell.state)
        shell.toggle_record();shell.action('record');shell.action('save');shell.action('cancel');shell.phone_toggle.emit();app.processEvents()
        assert seen==['cancel' if route=='cancel' else 'save']
        assert polls==[] and cues==during_save
        release.set();wait_for(app,lambda:not shell.state.get('saving'))
        assert shell.state['status']=='idle' and not shell.state['active'] and shell.menu.items['toggle'].isEnabled() and cues==['stop']
        if route=='cancel':
            import json
            wait_for(app,profile.path.is_file)
            stats=json.loads(profile.path.read_text())['stages']
            total=stats['cancel_request_to_complete']['p50_ms']
            queue=stats['cancel_request_to_worker']['p50_ms']
            worker_ms=stats['cancel_worker_to_complete']['p50_ms']
            assert queue>0 and worker_ms>0 and total==pytest.approx(queue+worker_ms)
    finally:
        release.set();thread.quit();assert thread.wait(10000)
        ctrl.stop(cue=False);shell.demo=True;shell.cleanup();app.processEvents()


def test_saving_clears_on_io_error_and_reports_cause(app,tmp_path):
    entered=threading.Event();release=threading.Event();ctrl,_,cues=fake_controller(tmp_path/'data',entered,release,fail=True)
    shell=TrayApp(tmp_path/'demo',demo=True);shell.demo_timer.stop();shell.preview_timer.stop();shell.controller=ctrl;shell.demo=False
    worker=IoWorker(ctrl);worker.prepared=True;thread=QThread();worker.moveToThread(thread);shell.command.connect(worker.command,Qt.QueuedConnection);worker.changed.connect(shell.apply_state);thread.start();shell.apply_state(ctrl.snapshot())
    try:
        shell.action('save');assert shell.state['saving'];wait_for(app,entered.is_set)
        release.set();wait_for(app,lambda:shell.state['status']=='error' and not shell.state.get('saving'))
        assert 'fixture save failure' in shell.state['error'] and not ctrl.stop_requested.is_set() and cues==['stop']
        assert shell.menu.items['toggle'].isEnabled() and not any(o.isVisible() for o in shell.overlays)
    finally:release.set();thread.quit();assert thread.wait(10000);shell.demo=True;shell.cleanup();app.processEvents()


def test_stop_intent_gates_queued_tick_and_record_without_new_status_enum(tmp_path):
    entered=threading.Event();release=threading.Event();release.set();ctrl,polls,_=fake_controller(tmp_path,entered,release)
    old=tuple(TrayStatus);ctrl.request_finalize();worker=IoWorker(ctrl);worker.tick()
    assert polls==[] and ctrl.snapshot()['saving']
    ctrl.stop(cue=False);assert not ctrl.stop_requested.is_set() and not ctrl.snapshot()['saving'] and tuple(TrayStatus)==old
    ctrl.request_finalize();worker.command('record',None)
    assert ctrl.session is None and ctrl.snapshot()['saving'];worker.command('save',None)
    assert not ctrl.snapshot()['saving']


@pytest.mark.parametrize('command',['save','cancel'])
def test_real_commit_or_cancel_stays_intact_and_cue_is_after_capture_close(tmp_path,command):
    from test_audio_async import controller,record,drain
    from legamer.dataset import list_episodes
    ctrl,clock,games,cues=controller(tmp_path)
    try:
        record(ctrl,clock);captures=ctrl.backend.captures;ctrl.request_finalize();IoWorker(ctrl).tick();assert ctrl.backend.captures==captures
        IoWorker(ctrl).command(command,None);drain(ctrl)
        assert not ctrl.snapshot()['saving'] and not ctrl.snapshot()['active'] and cues==['start','stop']
        ids=list_episodes(tmp_path)
        if command=='save':
            assert ids and all((tmp_path/'game_audio'/f'{eid}.flac').is_file() for eid in ids)
        else:assert ids==[]
    finally:ctrl.stop(cue=False);drain(ctrl)


def test_phone_saving_status_and_server_reject_duplicate_toggle():
    from legamer.ui.phone_remote import PhoneRemote,status_snapshot
    from test_phone_remote import call,WRITE
    calls=[];phone=PhoneRemote('test-token',lambda:calls.append(True),host='127.0.0.1',port=0);phone.start()
    try:
        phone.set_status(dict(status='recording',active=True,saving=True))
        assert phone.status()['saving'] and status_snapshot({})['saving'] is False
        headers={'X-LeGamer-Token':'test-token',**WRITE}
        assert call(phone.port,'POST','/api/toggle',headers)[0]==202 and calls==[]
        phone.set_status(dict(status='idle',active=False,saving=False))
        assert call(phone.port,'POST','/api/toggle',headers)[0]==202 and calls==[True]
    finally:phone.stop()
