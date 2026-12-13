"""Queue isolation and source lifetime, with actual tiny codecs and fake devices."""
import json,threading,time
import numpy as np,pytest
from legamer.runtime.voice_capture import RecordingAudioSidecar
from legamer.capture.session import CaptureSession
from test_step3 import FakeBackend,FakeClock


def test_blocked_audio_does_not_hold_video_sealer_or_capture(tmp_path):
    entered=threading.Event();release=threading.Event();drained=threading.Event()
    clock=FakeClock();session=CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock,async_seal=True,segment_max_frames=1,max_pending_seals=1)
    def slow(*a,**kw):entered.set();assert release.wait(10),'audio never released'
    session.audio_commit=slow
    waiter=None
    try:
        assert session.poll();assert entered.wait(5)
        waiter=threading.Thread(target=lambda:(session.drain_seals(wait=True),drained.set()),daemon=True);waiter.start()
        assert drained.wait(2),'video sealer waited on audio export'
        clock.t+=100_000_000;assert session.poll()
        session.drain_seals(wait=True)
        clock.t+=100_000_000;assert session.poll()
        assert session.drop_count==0 and session.audio_exports.pending>=1
    finally:
        release.set()
        if waiter:waiter.join(5)
        session.close()
    assert session.audio_exports.pending==0 and session.audio_exports.finished


def test_audio_error_is_visible_without_breaking_video(tmp_path):
    clock=FakeClock();session=CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock,async_seal=True,segment_max_frames=1)
    def fail(*a,**kw):raise OSError('fixture audio disk error')
    session.audio_commit=fail
    assert session.poll();clock.t+=100_000_000;assert session.poll();session.close()
    errors=session.audio_exports.take_errors()
    assert len(errors)==2 and all('fixture audio disk error' in e for e in errors)
    assert len(list((tmp_path/'meta/episodes').glob('*.parquet')))==2


def test_mic_meter_and_clip_reader_never_take_writer_disk_lock(tmp_path,monkeypatch):
    from legamer.dataset import video
    import pyarrow as pa,pyarrow.parquet as pq
    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'unused')
    class Source:
        def start(self):self.once=False
        def stop(self):pass
        def read_pcm16(self):
            if self.once:return b''
            self.once=True;return b'\1\0'*3200
    mic=RecordingAudioSidecar(Source(),spool_dir=tmp_path/'.audio-pending',background=False,clock=lambda:0);mic.pump()
    marker=tmp_path/'meta/episodes/e.parquet';marker.parent.mkdir(parents=True);pq.write_table(pa.Table.from_pylist([dict(meta_json='{}')]),marker)
    done=threading.Event();errors=[]
    def read():
        try:
            assert mic.meter()['rms_db']>-120
            mic.commit(tmp_path,'e',start_ns=0,end_ns=100_000_000)
        except Exception as e:errors.append(e)
        finally:done.set()
    mic.lock.acquire();worker=threading.Thread(target=read,daemon=True);worker.start()
    try:assert done.wait(2),'GUI meter or derived reader waited on microphone spool disk lock'
    finally:mic.lock.release();worker.join(5);mic.discard()
    assert not errors


def test_controller_uses_one_lane_through_handover_and_drains_before_source_release(tmp_path):
    from test_active_window_target import setup,frames
    from test_step9g_voice_goals import FakeAudioSource
    ctrl,clock,backend,_,_=setup(tmp_path,record_audio=True,audio_source_factory=FakeAudioSource)
    backend.current=123;ctrl.select_active_window();ctrl.start();mic=ctrl.audio_sidecar;mic.pump();frames(ctrl,clock)
    first=ctrl.session;assert first.audio_exports is mic.audio_exports
    backend.current=456;ctrl.poll();clock.t+=400_000_000;ctrl.poll();frames(ctrl,clock)
    assert first.closed and ctrl.session.audio_exports is mic.audio_exports and not mic.audio_exports.closing
    ctrl.stop();assert ctrl.wait_audio_finalizers(15)
    assert mic.closed and mic.audio_exports.finished and mic.session_export.is_file()
    assert mic.audio_exports.thread.name=='legamer-mic-export'


def test_empty_mic_with_queued_job_reports_error_and_retains_clock(tmp_path,monkeypatch):
    from legamer.dataset import video
    import pyarrow as pa,pyarrow.parquet as pq
    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'unused')
    class Source:
        def start(self):pass
        def stop(self):pass
        def read_pcm16(self):return b''
    mic=RecordingAudioSidecar(Source(),spool_dir=tmp_path/'.audio-pending',background=False,clock=lambda:0)
    marker=tmp_path/'meta/episodes/e.parquet';marker.parent.mkdir(parents=True);pq.write_table(pa.Table.from_pylist([dict(meta_json='{}')]),marker)
    mic.queue_commit(tmp_path,'e',start_ns=0,end_ns=100_000_000);mic.stop_capture();mic.prepare_finalization(())
    with pytest.raises(RuntimeError,match='episode audio export failed'):mic.finalize(())
    assert mic.closed and mic.path.exists() and mic.meta_path.exists()



def test_real_video_queue_backpressure_remains_visible(tmp_path):
    from legamer.capture.session import WindowSegment
    entered=threading.Event();release=threading.Event()
    class SlowVideo(WindowSegment):
        def finalize(self):
            self.close();entered.set();assert release.wait(5);return self.episode_id
    clock=FakeClock();session=CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock,async_seal=True,segment_max_frames=1,max_pending_seals=1)
    session.segment_class=SlowVideo
    try:
        assert session.poll();assert entered.wait(1)
        clock.t+=100_000_000;assert session.poll()
        clock.t+=100_000_000;assert not session.poll()
        assert session.discontinuity=='seal_backpressure' and session.drop_count==1
    finally:release.set();session.close()


def test_failed_video_keeps_audio_lane_visible_and_drains_before_retaining_raw(tmp_path):
    from types import SimpleNamespace
    from legamer.ui.state import SessionController
    from test_step9g_voice_goals import FakeAudioSource
    mic=RecordingAudioSidecar(FakeAudioSource(),spool_dir=tmp_path/'.audio-pending',background=False,clock=lambda:0);mic.pump();mic.stop_capture()
    entered=threading.Event();release=threading.Event()
    def fail(*a,**kw):entered.set();assert release.wait(5);raise OSError('derived export failure')
    mic.audio_exports.submit(fail,tmp_path,'committed',0,100_000_000);assert entered.wait(2)
    ctrl=SessionController(tmp_path)
    segment=SimpleNamespace(owner=SimpleNamespace(audio_exports=mic.audio_exports),episode_id='uncommitted',meta=SimpleNamespace(start_ns=0),frames=[dict(available_ns=100_000_000)])
    ctrl.session=SimpleNamespace(performance=None,pending_seals=[(segment,None)],segment=None)
    try:
        ctrl._queue_audio_finalizer(mic,());assert ctrl.pending_audio_jobs==1
    finally:release.set();assert ctrl.wait_audio_finalizers(10)
    assert mic.closed and mic.audio_exports.finished and mic.path.exists() and mic.meta_path.exists()
    assert mic.session_export is None and any('derived export failure' in e for e in ctrl.audio_finalize_errors)


def test_cancel_surfaces_queued_export_failure_and_retains_raw(tmp_path):
    from legamer.ui.state import SessionController
    from test_step9g_voice_goals import FakeAudioSource
    mic=RecordingAudioSidecar(FakeAudioSource(),spool_dir=tmp_path/'.audio-pending',background=False,clock=lambda:0);mic.pump()
    mic.queue_commit(tmp_path,'missing-marker',start_ns=0,end_ns=100_000_000)
    ctrl=SessionController(tmp_path);ctrl.audio_sidecar=mic
    ctrl.stop(cue=False,save_continuous_audio=False)
    assert ctrl.wait_audio_finalizers(10)
    assert mic.closed and mic.path.exists() and mic.meta_path.exists() and mic.audio_exports.finished
    assert any('audio requires a committed episode' in e for e in ctrl.audio_finalize_errors)


def test_mic_export_overflow_is_durable_and_replayed_after_stop(tmp_path,monkeypatch):
    from legamer.runtime import voice_capture
    from test_step9g_voice_goals import FakeAudioSource
    entered=threading.Event();release=threading.Event()
    encode=voice_capture.encode_pcm_flac
    def slow(*args,**kwargs):
        entered.set()
        assert release.wait(10)
        return encode(*args,**kwargs)
    monkeypatch.setattr(voice_capture,'encode_pcm_flac',slow)
    mic=RecordingAudioSidecar(FakeAudioSource(),spool_dir=tmp_path/'.audio-pending',background=False,clock=lambda:0)
    mic.audio_exports.max_pending=1
    markers=tmp_path/'meta/episodes';markers.mkdir(parents=True)
    mic.pump()
    original=mic.path.read_bytes()
    try:
        for name in ('first','second','third'):
            (markers/(name+'.parquet')).touch()
            mic.queue_commit(tmp_path,name,start_ns=0,end_ns=100_000_000)
            assert entered.wait(2)
        stats=mic.audio_exports.snapshot()
        assert stats['pending']==1 and stats['deferred']==2 and stats['oldest_ms']>0
        assert mic.path.read_bytes()==original
        assert [json.loads(line)['episode_id'] for line in mic.deferred_path.read_text().splitlines()]==['second','third']
        mic.stop_capture();mic.prepare_finalization(())
        assert json.loads(mic.meta_path.read_text())['deferred_episode_exports']==mic.deferred_path.name
        release.set();mic.finalize(())
        assert mic.audio_exports.finished and mic.session_export.is_file()
        assert {p.stem for p in (tmp_path/'audio').glob('*.flac')}=={'first','second','third'}
        assert not mic.path.exists() and not mic.deferred_path.exists()
    finally:
        release.set();mic.discard()


@pytest.mark.parametrize('cancel', [False, True])
def test_deferred_bad_episode_keeps_only_failed_job(tmp_path,cancel):
    from legamer.ui.state import SessionController
    from test_step9g_voice_goals import FakeAudioSource

    mic=RecordingAudioSidecar(FakeAudioSource(),spool_dir=tmp_path/'.audio-pending',
                              background=False,clock=lambda:0,defer_exports=True)
    markers=tmp_path/'meta/episodes';markers.mkdir(parents=True)
    mic.pump()
    for name in ('first','missing','last'):
        if name!='missing':(markers/(name+'.parquet')).touch()
        mic.queue_commit(tmp_path,name,start_ns=0,end_ns=100_000_000)
    ctrl=SessionController(tmp_path)
    ctrl.audio_sidecar=mic
    try:
        ctrl.stop(cue=False,save_continuous_audio=not cancel)
        assert ctrl.wait_audio_finalizers(10)
        assert {p.stem for p in (tmp_path/'audio').glob('*.flac')}=={'first','last'}
        assert mic.closed and mic.path.is_file()
        manifest=json.loads(mic.meta_path.read_text())
        assert manifest['deferred_episode_exports']==mic.deferred_path.name
        assert manifest['finalization']==('episode_exports_pending' if cancel else 'continuous_export_pending')
        assert [json.loads(line)['episode_id'] for line in mic.deferred_path.read_text().splitlines()]==['missing']
        assert any('audio requires a committed episode' in e for e in ctrl.audio_finalize_errors)
        assert (mic.session_export is None)==cancel
    finally:
        if not mic.closed:mic.discard()


@pytest.mark.parametrize('mismatch', [False, True])
def test_replay_skips_only_verified_existing_audio(tmp_path,monkeypatch,mismatch):
    from legamer.runtime import voice_capture
    from test_step9g_voice_goals import FakeAudioSource

    mic=RecordingAudioSidecar(FakeAudioSource(),spool_dir=tmp_path/'.audio-pending',
                              background=False,clock=lambda:0,defer_exports=True)
    markers=tmp_path/'meta/episodes';markers.mkdir(parents=True)
    (markers/'already.parquet').touch()
    mic.pump()
    mic.queue_commit(tmp_path,'already',start_ns=0,end_ns=100_000_000)
    path=mic.commit(tmp_path,'already',start_ns=0,end_ns=100_000_000)
    # The journal still refers to a published clip, as after an interrupted compaction.
    if mismatch:
        import numpy as np
        import soundfile as sf
        pcm,rate=sf.read(path,dtype='int16')
        pcm[0]=np.int16(int(pcm[0])^1)
        sf.write(path,pcm,rate,format='FLAC',subtype='PCM_16')
    saved=path.read_bytes()
    mic.stop_capture();mic.prepare_finalization((),episodes_only=True)
    original=mic.path.read_bytes()
    def unexpected_encode(*args,**kwargs):pytest.fail('replay attempted to overwrite published audio')
    monkeypatch.setattr(voice_capture,'encode_pcm_flac',unexpected_encode)
    if mismatch:
        with pytest.raises(RuntimeError,match='existing audio PCM does not match'):mic.finalize(())
        assert mic.path.read_bytes()==original and mic.deferred_path.is_file() and mic.meta_path.is_file()
    else:
        mic.finalize(())
        assert not mic.path.exists() and not mic.deferred_path.exists()
        assert len(mic.episode_exports)==1
    assert path.read_bytes()==saved and mic.closed


def test_repeated_cancel_finishes_with_encoder_blocked(tmp_path,monkeypatch):
    from legamer.runtime import voice_capture
    from legamer.ui.state import SessionController
    from test_step9g_voice_goals import FakeAudioSource

    entered=threading.Event();release=threading.Event()
    encode=voice_capture.encode_pcm_flac
    def slow(*args,**kwargs):
        entered.set()
        assert release.wait(10)
        return encode(*args,**kwargs)
    monkeypatch.setattr(voice_capture,'encode_pcm_flac',slow)
    ctrl=SessionController(tmp_path)
    markers=tmp_path/'meta/episodes';markers.mkdir(parents=True)
    mics=[]
    try:
        for i in range(3):
            mic=RecordingAudioSidecar(FakeAudioSource(),spool_dir=tmp_path/'.audio-pending',
                                      background=False,clock=lambda:0,defer_exports=True)
            ctrl.audio_sidecar=mic
            mic.pump()
            name=f'episode-{i}';(markers/(name+'.parquet')).touch()
            mic.queue_commit(tmp_path,name,start_ns=0,end_ns=100_000_000)
            ctrl.cancel()
            assert entered.wait(2)
            assert mic.capture_stopped and not mic.closed and not release.is_set()
            assert mic.path.is_file() and mic.deferred_path.is_file()
            mics.append((mic,mic.path.read_bytes()))
        assert ctrl.snapshot()['pending_audio_jobs']==3
        assert not ctrl.wait_audio_finalizers(.02)
        for mic,raw in mics:assert mic.path.read_bytes()==raw
    finally:
        release.set()
        assert ctrl.wait_audio_finalizers(10)
    assert ctrl._audio_executor is None and ctrl.pending_audio_jobs==0
    assert all(mic.closed and mic.audio_exports.finished and not mic.path.exists() for mic,_ in mics)
    assert not list((tmp_path/'.audio-pending').iterdir())
    assert len(list((tmp_path/'audio').glob('*.flac')))==3
    assert not (tmp_path/'audio_sessions').exists()


def test_closed_audio_lane_does_not_poison_committed_video(tmp_path):
    clock=FakeClock();session=CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock,segment_max_frames=1)
    session.audio_exports.close();session.audio_commit=lambda *a,**kw:None
    committed=[];session._on_committed=lambda segment:committed.append(segment)
    try:
        assert session.poll() and session.writer_error is None
        assert len(committed)==1 and 'closing' in committed[0].audio_commit_error
        assert len(list((tmp_path/'meta/episodes').glob('*.parquet')))==1
    finally:session.close()
