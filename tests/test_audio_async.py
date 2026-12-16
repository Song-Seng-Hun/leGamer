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
        for i in range(10):record(ctrl,clock);ctrl.stop()
        backlog=ctrl.snapshot()['audio_backlog']
        assert backlog['queue_depth']==8 and len(ctrl._audio_jobs)==4 and len(ctrl._audio_waiting)==4
        assert backlog['oldest_wait_ms']>0 and backlog['pending_raw_bytes']==sum(g.path.stat().st_size for g in games[:8])
        assert backlog['retained_jobs']==2 and backlog['retained_raw_bytes']==sum(g.path.stat().st_size for g in games[8:])
        assert len(games)==10 and all(g.closed for g in games) and not ctrl.audio_finalize_errors
        import json
        for game in games[8:]:
            info=json.loads(game.job_path.read_text());assert info['origin_ns']==game.origin_ns
            assert info['activation_end_ns']==game.activation_end_ns and info['segments'] and info['raw_file']==game.path.name
        release.set();assert ctrl.wait_audio_finalizers(15)
        assert all(not g.path.exists() and not g.job_path.exists() for g in games[:8])
        assert all(g.path.exists() and g.job_path.exists() for g in games[8:])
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
        assert '오디오 저장 중 (1건)' in shell.tray.toolTip()
        release.set();assert ctrl.wait_audio_finalizers(10);worker.tick()
        assert '오디오 저장 중' not in shell.tray.toolTip()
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


@pytest.mark.parametrize('operation', ['fsync', 'replace'])
def test_recovery_json_failure_keeps_audio_spools(tmp_path, monkeypatch, operation):
    from legamer.core import atomic_json
    from legamer.runtime.voice_capture import RecordingAudioSidecar
    from test_step9g_voice_goals import FakeAudioSource

    ctrl, clock, _, _ = controller(tmp_path)
    game = ctrl.game_audio_factory(42, tmp_path, clock.now_ns)
    game.stop_capture()
    mic = RecordingAudioSidecar(FakeAudioSource(), spool_dir=tmp_path/'mic',
                                clock=clock.now_ns, background=False)
    mic.stop_capture()
    wav = game.path.read_bytes()
    pcm = mic.path.read_bytes()
    previous = mic.meta_path.read_bytes()
    spans = [('ep0', clock.t, clock.t+100_000_000)]

    def fail(*args):
        raise OSError(f'injected {operation}')

    with monkeypatch.context() as patch:
        patch.setattr(atomic_json.os, operation, fail)
        for audio in (mic, game):
            with pytest.raises(OSError, match=f'injected {operation}'):
                audio.prepare_finalization(spans)

    assert mic.closed and mic.audio_exports.finished
    assert mic.path.read_bytes() == pcm and mic.meta_path.read_bytes() == previous
    assert game.path.read_bytes() == wav and not game.job_path.exists()
    assert not list(tmp_path.rglob('*.tmp'))
    game.prepare_finalization(spans)
    prepared = game.job_path.read_bytes()
    with pytest.raises(ValueError, match='already prepared'):
        game.prepare_finalization(())
    assert game.job_path.read_bytes() == prepared


def test_cancel_first_segment_does_not_start_audio_save(tmp_path,monkeypatch):
    from test_step9g_voice_goals import FakeAudioSource

    ctrl, clock, games, _ = controller(tmp_path)
    ctrl.record_audio = True
    ctrl.audio_source_factory = FakeAudioSource
    eid = record(ctrl, clock)
    mic = ctrl.audio_sidecar
    mic.pump()

    def unexpected_save(*args, **kwargs):
        pytest.fail('cancelled segment must not start audio save')

    for audio in (mic, games[0]):
        monkeypatch.setattr(audio, 'prepare_finalization', unexpected_save)
        monkeypatch.setattr(audio, 'finalize', unexpected_save)
    assert ctrl.cancel() == eid
    assert ctrl.wait_audio_finalizers(1)
    assert ctrl._audio_executor is None and ctrl.pending_audio_jobs == 0
    assert mic.closed and mic.audio_exports.finished
    assert not any(path.exists() for path in (mic.path, mic.meta_path, games[0].path, games[0].job_path))


@pytest.mark.parametrize('fail',[False, True])
def test_cancel_returns_while_previous_video_is_sealing(tmp_path,monkeypatch,fail):
    import json
    from legamer.capture.session import WindowSegment
    from legamer.dataset import list_episodes
    from test_step10b_tray_input_mic import TrackingObserver
    from test_step9g_voice_goals import FakeAudioSource

    entered=threading.Event();release=threading.Event()
    original=WindowSegment.finalize
    def slow(segment):
        entered.set()
        assert release.wait(10),'test video seal still blocked'
        if fail:raise OSError('fixture cannot seal video')
        return original(segment)
    monkeypatch.setattr(WindowSegment,'finalize',slow)
    ctrl,clock,games,cues=controller(tmp_path)
    ctrl.capture_input=True
    ctrl.observer_factory=TrackingObserver
    backend_closes=[]
    monkeypatch.setattr(ctrl.backend,'close',lambda:backend_closes.append(True),raising=False)
    ctrl.record_audio=True
    ctrl.audio_source_factory=FakeAudioSource
    rounds=1 if fail else 3
    try:
        for n in range(rounds):
            entered.clear();release.clear()
            first=record(ctrl,clock)
            session=ctrl.session;mic=ctrl.audio_sidecar;observer=ctrl.observer
            close=session.close
            def close_detached():
                assert ctrl.session is None
                return close()
            monkeypatch.setattr(session,'close',close_detached)
            mic.pump();assert session._seal()
            assert entered.wait(2)
            prior=session.pending_seals[0][0]
            clock.t+=100_000_000;ctrl.poll()
            discard=session.segment.episode_id
            assert ctrl.cancel()==discard
            assert not release.is_set()
            assert ctrl.snapshot()['pending_video_segments']==1
            assert not ctrl.snapshot()['active'] and not ctrl.stop_requested.is_set()
            assert session.lock.exists() and prior.rgb.is_file() and not (tmp_path/'.pending'/discard).exists()
            assert mic.capture_stopped and mic.path.exists() and games[n].closed
            assert observer.closes==1 and len(backend_closes)==n+1
            before=mic.path.read_bytes()
            ctrl.start()
            assert ctrl.session is None and len(games)==n+1
            assert not ctrl.wait_audio_finalizers(.01) and mic.path.read_bytes()==before
            seal_worker=session.sealer
            ctrl.request_finalize()
            release.set();assert ctrl.wait_audio_finalizers(15)
            assert not ctrl.stop_requested.is_set()
            assert observer.closes==1 and len(backend_closes)==n+1
            assert not ctrl.snapshot()['pending_video_segments'] and not ctrl.pending_audio_jobs
            assert session.closed and not session.lock.exists()
            assert all(not thread.is_alive() for thread in seal_worker._threads)
            assert ctrl._audio_executor is None
            if fail:
                assert ctrl.status.value=='error' and ctrl.error=='fixture cannot seal video'
                assert prior.rgb.is_file() and mic.path.read_bytes()==before
                assert games[n].path.is_file() and games[n].job_path.is_file()
                recovery_span = dict(episode_id=first, start_ns=prior.meta.start_ns,
                                     end_ns=prior.frames[-1]['available_ns'])
                assert json.loads(mic.meta_path.read_text('utf8'))['recovery_segments'] == [recovery_span]
                assert json.loads(games[n].job_path.read_text('utf8'))['segments'] == [recovery_span]
                assert first not in list_episodes(tmp_path)
            else:
                assert first in list_episodes(tmp_path) and discard not in list_episodes(tmp_path)
                assert (tmp_path/'audio'/f'{first}.micref').is_file()
                assert (tmp_path/'game_audio'/f'{first}.flac').is_file()
                assert not mic.path.exists() and not games[n].path.exists()
                assert not list((tmp_path/'.pending').iterdir())
                assert ctrl._retired_game_audio==[] and ctrl._process_audio_spans=={}
    finally:
        release.set();ctrl.stop(cue=False);ctrl.wait_audio_finalizers(15)
