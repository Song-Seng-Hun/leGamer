"""Actual codecs/fake capture only. No desktop/microphone/GPU/network."""
import json,hashlib
from fractions import Fraction
import numpy as np,pytest,pyarrow.parquet as pq,soundfile as sf,av
from legamer.dataset.video import encode_video,decode_frames,ffmpeg_path
from legamer.runtime.voice_capture import RecordingAudioSidecar


@pytest.mark.parametrize('profile',['h264_yuv420p','lossless_rgb'])
def test_irregular_vfr_pts_and_exact_observation_count(tmp_path,profile):
    images=[np.full((16,16,3),v,np.uint8) for v in (0,60,120,180)]
    raw=tmp_path/'raw.rgb';raw.write_bytes(b''.join(x.tobytes() for x in images));dest=tmp_path/'vfr.mp4'
    times=[1_000_000_000,1_050_000_000,1_330_000_000,1_950_000_000]
    encode_video(raw,dest,ffmpeg=ffmpeg_path(),width=16,height=16,video_profile=profile,timestamps_ns=times)
    with av.open(str(dest)) as c:
        frames=list(c.decode(video=0));pts=[Fraction(f.pts)*f.time_base for f in frames]
        assert pts==[Fraction(t-times[0],10**9) for t in times]
        assert abs(float(c.streams.video[0].duration*c.streams.video[0].time_base)-1.)<.000002
    decoded=list(decode_frames(dest,ffmpeg=ffmpeg_path(),width=16,height=16))
    assert len(decoded)==4
    if profile=='lossless_rgb':assert all(np.array_equal(x.transpose(2,0,1),y) for x,y in zip(images,decoded))


def test_indexed_vfr_seek_matches_replay_and_rejects_bad_hash(tmp_path, monkeypatch):
    from legamer.capture.session import CaptureSession
    from legamer.dataset.replay import ReplayEnv
    from test_step3 import FakeBackend,FakeClock
    clock=FakeClock()
    capture=CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock)
    for i in range(24):
        if i:clock.t+=40_000_000+(i%3)*13_000_000
        assert capture.poll()
    eid=capture.segment.episode_id
    capture.close()
    index = tmp_path/'frames/screen'/f'{eid}.parquet'
    expected_rows = pq.read_table(index).to_pylist()
    read_bytes = type(index).read_bytes
    reads = []

    def count_index_reads(path):
        if path == index:
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(type(index), 'read_bytes', count_index_reads)
    replay=ReplayEnv(tmp_path,eid)
    assert reads == [index]
    assert replay.frames == expected_rows
    columnar = ReplayEnv(tmp_path, eid, _columnar_frames=True)
    assert reads == [index, index]
    assert list(columnar.frames) == expected_rows
    assert replay.indexed_video
    full=[item.image for item in replay.observations()]
    for start,stop in [(0,4),(9,13),(17,21),(23,24)]:
        actual=replay.indexed_images(start,stop)
        assert len(actual)==stop-start
        for image,expected in zip(actual,full[start:stop],strict=True):
            np.testing.assert_array_equal(image,expected)
    pts=replay.frames[18]['pts']
    replay.frames[18]['pts']=pts+1
    with pytest.raises(ValueError,match='presentation timestamp mismatch'):
        replay.indexed_images(17,21)
    replay.frames[18]['pts']=pts
    replay.frames[17]['decoded_image_sha256']='0'*64
    with pytest.raises(ValueError,match='frame checksum mismatch'):
        replay.indexed_images(17,21)

    # A parseable edit must still be rejected by the committed index hash.
    table = pq.read_table(index)
    pq.write_table(table.slice(1), index)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        ReplayEnv(tmp_path, eid)


def test_distinct_capture_times_can_collide_at_mux_precision(tmp_path):
    raw = tmp_path/'raw.rgb'
    raw.write_bytes(bytes(16*16*3*2))
    dest = tmp_path/'vfr.mp4'
    with pytest.raises(ValueError, match='collide at microsecond precision'):
        encode_video(raw,dest,ffmpeg=ffmpeg_path(),width=16,height=16,
                     timestamps_ns=[1_000_000_950,1_000_001_025])
    assert not dest.exists()


def test_cfr_synthetic_route_retained(tmp_path):
    raw=tmp_path/'raw.rgb';raw.write_bytes(bytes(16*16*3*4));dest=tmp_path/'cfr.mp4'
    encode_video(raw,dest,ffmpeg=ffmpeg_path(),width=16,height=16)
    with av.open(str(dest)) as c:
        frames=list(c.decode(video=0));assert len(frames)==4
        assert [float(f.pts*f.time_base) for f in frames]==[0.,.05,.1,.15]


def test_capture_index_and_training_availability_keep_actual_time(tmp_path):
    from legamer.capture.session import CaptureSession
    from test_step3 import FakeBackend,FakeClock
    clock=FakeClock();backend=FakeBackend(clock)
    c=CaptureSession(tmp_path,123,backend=backend,clock=clock)
    for t in (1_000_000_950,1_050_001_025,1_400_001_950):clock.t=t;assert c.poll()
    eid=c.segment.episode_id;c.close()
    rows=pq.read_table(tmp_path/'frames/screen'/f'{eid}.parquet').to_pylist()
    assert [r['video_index'] for r in rows]==[0,1,2]
    assert [r['pts'] for r in rows]==[0,50_000,400_001]
    assert all(r['time_base_den']==1_000_000 and r['available_ns']>=r['capture_ns'] for r in rows)
    meta=pq.read_table(tmp_path/'meta/episodes'/f'{eid}.parquet').to_pylist()[0]
    assert json.loads(meta['video_json'])['timing']=='capture-vfr-us-v1'
    from legamer.dataset.replay import ReplayEnv
    replay=ReplayEnv(tmp_path,eid)
    assert replay.validate()['frame_count']==3
    observed=list(replay.temporal_observations(frame_stack=4))
    assert len(observed)==3 and [r['capture_ns'] for r in replay.frames]==[r['capture_ns'] for r in rows]
    stop=json.loads(c.journal_path.read_text(encoding='utf8').splitlines()[-1])
    assert stop['drop_count']==0 and stop['long_intervals_over_100ms']==1 and stop['max_capture_interval_ns']==350_000_925


def test_temporal_replay_finishes_frame_count_check_and_closes_early(tmp_path, monkeypatch):
    from contextlib import closing
    from legamer.capture.session import CaptureSession
    from legamer.dataset import replay as module
    from test_step3 import FakeBackend, FakeClock

    clock = FakeClock()
    with CaptureSession(tmp_path, 123, backend=FakeBackend(clock), clock=clock) as capture:
        for _ in range(3):
            assert capture.poll()
            clock.t += 50_000_000
        eid = capture.segment.episode_id
    replay = module.ReplayEnv(tmp_path, eid)
    complete = [obs.image for obs in replay.observations()]
    closed = []

    def decode(pixels):
        try:
            yield from pixels
        finally:
            closed.append(True)

    for pixels, error in [
        (complete + complete[-1:], 'extra video frames'),
        (complete[:-1], 'missing video frames'),
    ]:
        monkeypatch.setattr(module, 'decode_frames', lambda *a, **kw: decode(pixels))
        with pytest.raises(ValueError, match=error):
            list(replay.temporal_observations())
        assert closed.pop()

    monkeypatch.setattr(module, 'decode_frames', lambda *a, **kw: decode(complete))
    with closing(replay.temporal_observations()) as clips:
        assert next(clips)['episode_id'] == eid
        assert not closed
    assert closed == [True]


def test_continuous_mic_silences_between_episode_crops(tmp_path,monkeypatch):
    from legamer.dataset import video
    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'unused')
    samples=np.arange(16000,dtype='<i2')
    class Source:
        def start(self):self.once=False
        def stop(self):pass
        def read_pcm16(self):
            if self.once:return b''
            self.once=True;return samples.tobytes()
    mic=RecordingAudioSidecar(Source(),spool_dir=tmp_path/'.audio-pending',background=False,clock=lambda:0)
    mic.pump()
    # The 200ms gap contains speech-like nonzero PCM that must not be published.
    for eid,a,b in [('ep0',0,400_000_000),('ep1',600_000_000,1_000_000_000)]:
        p=tmp_path/'meta/episodes'/f'{eid}.parquet';p.parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(__import__('pyarrow').Table.from_pylist([dict(meta_json=json.dumps(dict(start_ns=a,end_ns=b)))]),p)
        mic.commit(tmp_path,eid,start_ns=a,end_ns=b)
    mic.stop_capture();path=mic.commit_session();assert mic.commit_session()==path
    info=json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    expected=samples.copy();expected[6400:9600]=0
    got,rate=sf.read(path,dtype='int16');assert rate==16000 and np.array_equal(got,expected)
    assert info['frames']==16000 and info['pcm_sha256']==hashlib.sha256(expected.tobytes()).hexdigest()
    assert info['gap_policy']=='silence_outside_committed_crops'
    assert info['audio_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(info['episode_exports'])==2
    mic.discard();assert path.exists() and not mic.path.exists()


def test_failed_continuous_publish_retains_pcm(tmp_path,monkeypatch):
    from legamer.dataset import video
    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'unused')
    class Source:
        def start(self):self.once=False
        def stop(self):pass
        def read_pcm16(self):
            if self.once:return b''
            self.once=True;return b'\1\0'*1600
    mic=RecordingAudioSidecar(Source(),spool_dir=tmp_path/'.audio-pending',background=False,clock=lambda:0)
    mic.pump();mic.stop_capture()
    marker=tmp_path/'meta/episodes/ep0.parquet';marker.parent.mkdir(parents=True)
    pq.write_table(__import__('pyarrow').Table.from_pylist([dict(episode_id='ep0',finalized=True,meta_json=json.dumps(dict(start_ns=0,end_ns=100_000_000)))]),marker)
    mic.commit(tmp_path,'ep0',start_ns=0,end_ns=100_000_000)
    mic.prepare_finalization(())
    original=sf.SoundFile
    def fail(*a,**kw):raise RuntimeError('fixture disk failure')
    monkeypatch.setattr(sf,'SoundFile',fail)
    with pytest.raises(RuntimeError,match='fixture disk failure'):mic.commit_session()
    mic.discard();assert mic.path.exists() and mic.meta_path.exists()
    assert not list((tmp_path/'audio_sessions').glob('*.json'))
    monkeypatch.setattr(sf,'SoundFile',original)
    audio=tmp_path/'audio/ep0.flac'
    audio.unlink();audio.with_suffix('.json').unlink()
    assert RecordingAudioSidecar.recover_episode(mic.path,tmp_path,'ep0') == audio
    assert RecordingAudioSidecar.recover_episode(mic.path,tmp_path,'ep0') == audio
    assert mic.path.exists() and mic.meta_path.exists()
    replace_file = __import__('os').replace

    def fail_marker(src, dest):
        if dest == tmp_path/'audio_sessions'/f'{mic.path.stem}.json':
            raise OSError('fixture metadata failure')
        return replace_file(src, dest)

    monkeypatch.setattr('legamer.runtime.voice_capture.os.replace', fail_marker)
    mic.session_export = None
    with pytest.raises(OSError, match='fixture metadata failure'):
        mic.commit_session()
    assert not list((tmp_path/'audio_sessions').iterdir())
    assert mic.path.exists()


def test_decoder_uses_probed_passthrough_flag(tmp_path,monkeypatch):
    from legamer.dataset import video
    raw=tmp_path/'raw.rgb';raw.write_bytes(bytes(16*16*3*2));dest=tmp_path/'test.mp4';ffmpeg=ffmpeg_path()
    encode_video(raw,dest,ffmpeg=ffmpeg,width=16,height=16)
    calls=[];original=video.subprocess.Popen
    def popen(args,**kw):calls.append(args);return original(args,**kw)
    monkeypatch.setattr(video.subprocess,'Popen',popen)
    assert len(list(decode_frames(dest,ffmpeg=ffmpeg,width=16,height=16)))==2
    flag,value=video._decode_sync_args(ffmpeg)
    decoder_args=next(args for args in calls if '-i' in args)
    assert decoder_args[decoder_args.index(flag)+1]==value


@pytest.mark.parametrize('mode',['selected','follow'])
def test_aborted_start_never_archives_short_mic(tmp_path,monkeypatch,mode):
    from test_active_window_target import setup
    from test_step9g_voice_goals import FakeAudioSource
    ctrl,clock,backend,_,_=setup(tmp_path,record_audio=True,audio_source_factory=FakeAudioSource)
    seen=[];original=ctrl._audio_start
    def audio_start(c, **options):
        original(c, **options);seen.append(ctrl.audio_sidecar);ctrl.audio_sidecar.pump()
        if mode=='selected':raise ArithmeticError('fixture start abort after microphone')
    monkeypatch.setattr(ctrl,'_audio_start',audio_start)
    if mode=='follow':
        ctrl.select_active_window()
        def fail():raise ArithmeticError('fixture follow start abort')
        monkeypatch.setattr(ctrl,'_follow_foreground',fail)
    else:backend.current=123;ctrl.select_target(123)
    with pytest.raises(ArithmeticError):ctrl.start()
    assert seen[0].closed and not seen[0].path.exists()
    assert ctrl.pending_audio_jobs==0 and not list(tmp_path.rglob('audio_sessions'))


def test_long_mic_export_uses_existing_background_queue(tmp_path,monkeypatch):
    import threading
    from test_active_window_target import setup,frames
    from test_step9g_voice_goals import FakeAudioSource
    ctrl,clock,backend,_,_=setup(tmp_path,record_audio=True,audio_source_factory=FakeAudioSource)
    backend.current=123;ctrl.select_target(123);ctrl.start();mic=ctrl.audio_sidecar;mic.pump();frames(ctrl,clock)
    entered=threading.Event();release=threading.Event();original=mic.commit_session
    def slow():entered.set();assert release.wait(10),'owner waited for full mic compression';return original()
    monkeypatch.setattr(mic,'commit_session',slow)
    try:
        ctrl.stop()
        assert entered.wait(3) and ctrl.pending_audio_jobs==1 and mic.capture_stopped
        assert mic.path.exists() and json.loads(mic.meta_path.read_text(encoding='utf8'))['finalization']=='continuous_export_pending'
        assert ctrl.snapshot()['status']=='idle' and not mic.closed
    finally:release.set();assert ctrl.wait_audio_finalizers(15)
    assert mic.closed and not mic.path.exists() and mic.session_export.exists()


def test_follow_pause_handover_keeps_one_continuous_mic(tmp_path):
    from test_active_window_target import setup,frames
    from test_step9g_voice_goals import FakeAudioSource
    ctrl,clock,backend,_,_=setup(tmp_path,record_audio=True,audio_source_factory=FakeAudioSource)
    try:
        backend.current=123;ctrl.select_active_window();ctrl.start();mic=ctrl.audio_sidecar;mic.pump();frames(ctrl,clock)
        first=ctrl.session
        backend.current=800;ctrl.poll();assert ctrl.snapshot()['status']=='paused_focus' and ctrl.audio_sidecar is mic
        backend.current=123;clock.t+=100_000_000;ctrl.poll();assert ctrl.audio_sidecar is mic
        backend.current=456;ctrl.poll();clock.t+=400_000_000;ctrl.poll();frames(ctrl,clock)
        assert first.closed and ctrl.session is not first and ctrl.audio_sidecar is mic and not mic.capture_stopped
    finally:ctrl.stop();assert ctrl.wait_audio_finalizers(15)
    masters=list(tmp_path.rglob('audio_sessions/*.flac'));assert len(masters)==1
    info=json.loads(masters[0].with_suffix('.json').read_text(encoding='utf8'))
    assert info['frames']==mic.frames and len({e['dataset_root'] for e in info['episode_exports']})==2


@pytest.mark.parametrize('help_text,expected',[(b'-fps_mode[:stream] <string> mode',('-fps_mode','passthrough')),(b'-vsync <string> mode',('-vsync','0'))])
def test_old_and_new_ffmpeg_decode_capabilities(monkeypatch,help_text,expected):
    from types import SimpleNamespace
    from legamer.dataset import video
    def run(args,**kw):
        assert args[-2:]==['-h','full']
        return SimpleNamespace(returncode=0,stdout=help_text,stderr=b'')
    monkeypatch.setattr(video.subprocess,'run',run)
    assert video._decode_sync_args('fixture-missing-ffmpeg.exe')==expected


def test_old_finalize_cannot_remove_next_recording_spool_directory(tmp_path,monkeypatch):
    from pathlib import Path
    from legamer.dataset import video
    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'unused')
    class Source:
        def start(self):pass
        def stop(self):pass
        def read_pcm16(self):return b''
    folder=tmp_path/'.audio-pending'
    old=RecordingAudioSidecar(Source(),spool_dir=folder,background=False);old.stop_capture()
    original=Path.open;fired=[]
    def interleave(path,mode='r',*a,**kw):
        if path.parent==folder and mode=='x+b' and not fired:
            fired.append(True);old.discard()  # exactly after next mkdir, before its file open
        return original(path,mode,*a,**kw)
    monkeypatch.setattr(Path,'open',interleave)
    new=RecordingAudioSidecar(Source(),spool_dir=folder,background=False)
    assert fired and old.closed and new.path.exists()
    new.discard()
    assert folder.is_dir() and not list(folder.iterdir())
