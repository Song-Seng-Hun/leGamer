"""Async finalizer lifecycle with real files/codecs and fake capture; no devices."""
import os,time,threading,wave
from pathlib import Path
import pytest
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
from legamer.runtime.game_audio import ProcessGameAudio
from legamer.ui.state import SessionController


def controller(root):
    from test_step3 import FakeClock,FakeBackend
    clock=FakeClock();games=[];cues=[]
    class Capture:
        def __init__(self,**kw):self.path=kw['output_path'];self.stopped=False
        def start(self):pass
        def stop(self):
            self.stopped=True
            with wave.open(self.path,'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(b'\1\0'*16000)
    def factory(pid,root,now):
        game=ProcessGameAudio(pid,root,now,capture_factory=Capture);games.append(game);return game
    ctrl=SessionController(root,backend=FakeBackend(clock),clock_factory=lambda:clock,record_game_audio=True,game_audio_factory=factory,sound_player=cues.append)
    ctrl.select_target(123);return ctrl,clock,games,cues


def record(ctrl,clock):
    ctrl.start();ctrl.poll();clock.t+=100_000_000;ctrl.poll();return ctrl.session.segment.episode_id


def gate(monkeypatch):
    import legamer.runtime.game_audio as mod
    entered=threading.Event();release=threading.Event();original=mod.encode_pcm_flac
    def encode(*a,**kw):entered.set();assert release.wait(30),'test encoder was never released';return original(*a,**kw)
    monkeypatch.setattr(mod,'encode_pcm_flac',encode);return entered,release


def drain(ctrl):
    wait=getattr(ctrl,'wait_audio_finalizers',None)
    if wait is not None:assert wait(15)


def test_stop_returns_before_slow_encode_and_rerecord_is_independent(tmp_path,monkeypatch):
    ctrl,clock,games,cues=controller(tmp_path);entered,release=gate(monkeypatch)
    watchdog=threading.Timer(10.,release.set)
    try:
        first=record(ctrl,clock);watchdog.start();ctrl.stop()
        assert not release.is_set(),'stop waited for the gated FLAC encoder'
        watchdog.cancel()  # The watchdog only bounds the old synchronous-stop repro.
        assert entered.wait(1) and games[0].closed and games[0].capture is None and ctrl.game_audio is None and cues[-1]=='stop'
        assert ctrl.snapshot()['pending_audio_jobs']==1 and not ctrl.snapshot()['active']
        second=record(ctrl,clock);assert first!=second and games[0].path!=games[1].path
        ctrl.stop();assert ctrl.snapshot()['pending_audio_jobs']==2
        release.set();assert ctrl.wait_audio_finalizers(10)
        assert {p.stem for p in (tmp_path/'game_audio').glob('*.flac')}=={first,second}
        for game in games:assert not game.path.exists()
        assert not ctrl.snapshot()['audio_finalize_errors']
    finally:watchdog.cancel();release.set();ctrl.stop();drain(ctrl)


def test_wait_timeout_and_worker_shutdown_drain_inflight_exports(tmp_path,monkeypatch):
    from legamer.ui.app import IoWorker
    ctrl,clock,games,cues=controller(tmp_path);entered,release=gate(monkeypatch)
    try:
        record(ctrl,clock);ctrl.stop();assert entered.wait(1)
        assert not ctrl.wait_audio_finalizers(.02) and ctrl.snapshot()['pending_audio_jobs']==1
        timer=threading.Timer(.2,release.set);timer.start()
        start=time.monotonic();assert IoWorker(ctrl).shutdown();assert time.monotonic()-start>=.15
        timer.join();assert ctrl.snapshot()['pending_audio_jobs']==0 and not games[0].path.exists()
    finally:release.set();ctrl.stop();drain(ctrl)


def test_background_failure_retains_raw_and_surfaces_without_tray_error(tmp_path,monkeypatch):
    import legamer.runtime.game_audio as mod
    def fail(*a,**kw):raise RuntimeError('fixture encode failure')
    monkeypatch.setattr(mod,'encode_pcm_flac',fail)
    ctrl,clock,games,cues=controller(tmp_path)
    try:
        record(ctrl,clock);ctrl.stop();assert ctrl.wait_audio_finalizers(10)
        snapshot=ctrl.snapshot();assert snapshot['status']=='idle' and snapshot['pending_audio_jobs']==0
        assert games[0].path.is_file() and games[0].job_path.is_file() and 'fixture encode failure' in snapshot['notice'] and len(snapshot['audio_finalize_errors'])==1
        assert str(games[0].path) in snapshot['audio_finalize_errors'][0]
        assert cues[-1]=='stop'
    finally:ctrl.stop();drain(ctrl)


def test_submitted_jobs_are_bounded_and_overflow_is_parked_then_saved(tmp_path,monkeypatch):
    ctrl,clock,games,cues=controller(tmp_path);entered,release=gate(monkeypatch)
    try:
        for i in range(5):record(ctrl,clock);ctrl.stop()
        assert ctrl.pending_audio_jobs==5 and len(ctrl._audio_jobs)==4 and len(ctrl._audio_waiting)==1
        assert len(games)==5 and all(g.closed for g in games) and not ctrl.audio_finalize_errors
        import json
        info=json.loads(games[-1].job_path.read_text());assert info['origin_ns']==games[-1].origin_ns
        assert info['activation_end_ns']==games[-1].activation_end_ns and info['segments'] and info['raw_file']==games[-1].path.name
        release.set();assert ctrl.wait_audio_finalizers(15)
        assert all(not g.path.exists() and not g.job_path.exists() for g in games)
    finally:release.set();ctrl.stop();drain(ctrl)


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def test_idle_tick_clears_pending_tooltip_and_cleanup_waits(app,tmp_path,monkeypatch):
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import TrayApp,IoWorker
    ctrl,clock,games,cues=controller(tmp_path/'data');entered,release=gate(monkeypatch)
    shell=TrayApp(tmp_path/'demo',demo=True);shell.demo_timer.stop();shell.preview_timer.stop();shell.controller=ctrl
    worker=IoWorker(ctrl);worker.changed.connect(shell.apply_state)
    try:
        record(ctrl,clock);ctrl.stop();assert entered.wait(1);worker.tick()
        assert '게임 소리 압축 중 (1건)' in shell.tray.toolTip()
        release.set();assert ctrl.wait_audio_finalizers(10);worker.tick()
        assert '게임 소리 압축 중' not in shell.tray.toolTip()
        # Exercise direct cleanup path as well as IoWorker.shutdown coverage.
        entered.clear();release.clear();record(ctrl,clock);ctrl.stop();assert entered.wait(1)
        timer=threading.Timer(.2,release.set);timer.start();shell.cleanup();timer.join()
        assert ctrl.pending_audio_jobs==0 and not games[-1].path.exists()
    finally:release.set();ctrl.stop();drain(ctrl);shell.cleanup();QApplication.processEvents()


def test_shutdown_drains_old_audio_even_when_capture_close_fails(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from legamer.ui.app import IoWorker
    ctrl,clock,games,cues=controller(tmp_path);entered,release=gate(monkeypatch)
    try:
        record(ctrl,clock);ctrl.stop();assert entered.wait(1)
        def fail():raise OSError('fixture video close failure')
        ctrl.session=SimpleNamespace(close=fail,drop_count=0,segment_index=0)
        timer=threading.Timer(.2,release.set);timer.start()
        assert not IoWorker(ctrl).shutdown();timer.join()
        assert ctrl.snapshot()['status']=='error' and ctrl.pending_audio_jobs==0 and not games[0].path.exists()
        assert 'fixture video close failure' in ctrl.error
    finally:release.set();ctrl.stop();drain(ctrl)


def test_error_tooltip_shows_cause_first_and_history_is_bounded_then_cleared(app,tmp_path):
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import TrayApp
    ctrl,clock,games,cues=controller(tmp_path/'data')
    shell=TrayApp(tmp_path/'demo',demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    try:
        for i in range(12):ctrl._audio_finalize_failed(tmp_path/('long-folder-'*8)/f'raw-session-{i:032d}.wav',f'disk full {i}')
        state=ctrl.snapshot();shell.apply_state(state)
        assert len(state['audio_finalize_errors'])==8 and 'disk full 11' in shell.tray.toolTip()[:127]
        assert 'long-folder-' not in shell.tray.toolTip()[:127] and 'raw-session-' in shell.tray.toolTip()[:127]
        shell.apply_state(dict(state,status='error',error='capture stop failed'))
        assert 'capture stop failed' in shell.tray.toolTip()[:127]
        record(ctrl,clock);assert not ctrl.audio_finalize_errors and not ctrl.audio_finalize_notice
    finally:ctrl.stop();drain(ctrl);shell.cleanup();QApplication.processEvents()
