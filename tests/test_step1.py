"""Contracts missing from the skeleton: causality, codec lifetime, media commit/replay."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import importlib
import pkgutil
import sys
from dataclasses import replace, fields
import numpy as np
import pytest
from legamer.core.codec import VirtualExecutor, Event, encode_chunk, decode_chunk
from legamer.core.action import ActionChunk, ActionStep
from legamer.core.profiles import ActionProfile, StreamSettings
from legamer.core.schema import TextEvent, PlanEvent, asof_text, asof_plans, FrameRecord, ObservationBundle
from legamer.envs.synthetic_ui import SyntheticUIEnv, OracleRelativePolicy
from legamer.dataset import EpisodeRecorder, ReplayEnv, list_episodes


def _fixture_action_chunk(*args, **kwargs):
    from legamer.core.action import ActionChunk as Chunk
    kwargs.setdefault('capabilities', (True,) * 112)
    return Chunk(*args, **kwargs)


def test_every_module_imports_without_torch():
    import subprocess
    from pathlib import Path
    code='''import sys,importlib,pkgutil
sys.path.insert(0,sys.argv[1])
assert 'torch' not in sys.modules
import legamer
for mod in pkgutil.walk_packages(legamer.__path__,legamer.__name__+'.'):
    if mod.name!='legamer.adapters.hnets':
        importlib.import_module(mod.name)
assert 'torch' not in sys.modules
'''
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(Path(__file__).resolve().parents[1]/'src')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr


def test_codec_release_is_not_permanent_stop_and_profiles():
    c=[0]*112; c[0]=1
    ex=VirtualExecutor()
    a=_fixture_action_chunk('a',(ActionStep('a',0,commands=tuple(c)),),1)
    assert decode_chunk(encode_chunk(a)) == a
    ex.submit(a); ex.advance(0)
    ex.submit(_fixture_action_chunk('b',(ActionStep('b',0,kind='ALL_RELEASED'),),1)); ex.advance(0)
    assert not any(ex.held) and not ex._closed
    ex.submit(_fixture_action_chunk('c',(ActionStep('c',0,dx=(1)),),1)); ex.advance(0)
    assert ex.history[-1].value == (1,0)
    with pytest.raises(ValueError): replace(a,profile='unknown')
    assert ActionProfile.GAME_RAW_COUNTS.value == 'game_raw_counts'
    with pytest.raises(ValueError): StreamSettings(False,True,False)


def test_revision_asof_and_plan_cancellation():
    a=TextEvent('t1','ep','u',1,'live_stt','partial','left',0,10,12)
    b=TextEvent('t2','ep','u',2,'live_stt','final','right',0,20,21,supersedes_text_event_id='t1')
    offline=TextEvent('t3','ep','u',1,'offline_stt','final','future',0,30,None,derivation_run_id='offline')
    assert asof_text([a,b,offline],'ep',15)[0].text == 'left'
    assert asof_text([a,b,offline],'ep',25)[0].text == 'right'
    p=PlanEvent('p1','ep','plan',1,'create','right',23,('t2',))
    revised=PlanEvent('p2','ep','plan',2,'revise','other target',26,('t2',),supersedes_plan_event_id='p1')
    c=PlanEvent('p3','ep','plan',3,'cancel','',30,(),supersedes_plan_event_id='p2')
    assert asof_plans([p,revised,c],'ep',25) == (p,)
    assert asof_plans([p,revised,c],'ep',27) == (revised,)
    assert asof_plans([p,revised,c],'ep',31) == ()
    with pytest.raises(ValueError): asof_text([a,replace(b,supersedes_text_event_id='missing')],'ep',25)
    with pytest.raises(ValueError): PlanEvent('q','ep','q',1,'create','',20,('t2',)).validate_sources([a,b])
    frame=FrameRecord('f','ep','screen',0,0,20,'v')
    with pytest.raises(ValueError): ObservationBundle('ep','epoch',10,(frame,))
    with pytest.raises(ValueError): FrameRecord('f','ep','screen',0,0,2**63,'v')


@pytest.mark.parametrize('task',['click','toggle','drag'])
def test_numpy_ui_and_oracle(task):
    e=SyntheticUIEnv(); a=e.reset(11,'train',task)
    assert a.image.dtype == np.uint8 and a.image.shape == (3,256,256)
    assert np.array_equal(a.image,e.reset(11,'train',task).image)
    boxes=[w.bbox for w in e.oracle_info().widgets]
    e.reset(11,'eval',task)
    assert boxes != [w.bbox for w in e.oracle_info().widgets]
    assert not {'widgets','target_widget_id','bbox'} & {f.name for f in fields(type(a))}
    for seed in range(12):
        e.reset(seed,'eval',task)
        stats=OracleRelativePolicy(overshoot_recovery=True).run(e)
        assert stats['success'] and stats['false_clicks']==0 and stats['stuck_holds']==0


@pytest.mark.parametrize('task',['click','toggle','drag'])
@pytest.mark.parametrize('profile',['h264_yuv420p','lossless_rgb'])
def test_record_finalize_replay_profile(tmp_path,task,profile):
    env=SyntheticUIEnv(); env.reset(3,'eval',task)
    recorder=EpisodeRecorder(tmp_path,env,video_profile=profile)
    assert list_episodes(tmp_path)==[]
    score=OracleRelativePolicy(overshoot_recovery=True).run(env,on_events=recorder.record_events)
    assert score['success']
    episode=recorder.finalize()
    assert list_episodes(tmp_path)==[episode]
    replay=ReplayEnv(tmp_path,episode)
    result=replay.validate()
    assert result['effects_equal'] and result['state_equal'] and result['frames_valid']
    assert result['frames_equal'] == (profile=='lossless_rgb')
    assert not (tmp_path/'.pending'/episode).exists()
    assert result['min_psnr_db']>=30
    import json
    info=json.loads((tmp_path/'meta'/'info.json').read_text(encoding='utf-8'))
    assert info['video_profile']==profile and info['gop']==10
    assert info['crf']==(20 if profile=='h264_yuv420p' else 0)
    assert info['pixel_format']==('yuv420p' if profile=='h264_yuv420p' else 'gbrp')
    assert result['task_done'] and result['event_count']>0
    assert not (tmp_path/'raw'/'audio').exists()
    assert not (tmp_path/'intents').exists()
    assert not (tmp_path/'derived').exists()
    assert not (tmp_path/'videos'/'webcam').exists()
    import pyarrow.parquet as pq
    assert pq.read_table(tmp_path/'signals'/f'{episode}.parquet').num_rows>0
    video=tmp_path/'videos'/'screen'/f'{episode}.mp4'
    raw_bytes=result['frame_count']*256*256*3
    assert 0<video.stat().st_size<raw_bytes/5
    print('VIDEO_METRICS',task,profile,'raw=',raw_bytes,'mp4=',video.stat().st_size,'ratio=',raw_bytes/video.stat().st_size,'psnr_min=',result['min_psnr_db'],'mae_mean=',result['mean_mae'])
    # Committed assets must be verified before returning policy data.
    with video.open('ab') as f: f.write(b'corruption')
    with pytest.raises(ValueError,match='checksum'): ReplayEnv(tmp_path,episode)


def test_replay_frame_cache_checks_assets_and_recovers_from_damage(tmp_path, monkeypatch):
    from legamer.dataset import replay as module

    monkeypatch.setattr(module, '_FRAME_CACHE_MIN_ROWS', 0)
    env = SyntheticUIEnv()
    env.reset(3, 'eval', 'drag')
    recorder = EpisodeRecorder(tmp_path, env)
    OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=recorder.record_events)
    episode = recorder.finalize()
    cold = ReplayEnv(tmp_path, episode, _columnar_frames=True)
    entry = tmp_path/'.replay-frame-cache'/f'{episode}.arrow'
    assert entry.is_file()

    def unexpected_validation(*args):
        pytest.fail('warm replay repeated frame metadata validation')

    with monkeypatch.context() as guard:
        guard.setattr(ReplayEnv, '_validate_frame_metadata', unexpected_validation)
        guard.setattr(ReplayEnv, '_load_raw_records', unexpected_validation)
        guard.setattr(ReplayEnv, '_verified_event_asset', unexpected_validation)
        warm = ReplayEnv(tmp_path, episode, _columnar_frames=True)
        assert {'raw', '_raw_index', 'outcomes'}.isdisjoint(vars(warm))
        np.testing.assert_array_equal(warm._frame_index.target_starts, cold._frame_index.target_starts)
        done = next(frame for frame, outcome in zip(cold.frames, cold.outcomes) if outcome['task_done'])
        assert done['event_stop'] > 0
        assert warm._terminal_ns == cold._terminal_ns == cold._input_events()[done['event_stop']-1].occurred_ns
        for relative in cold._asset_checksums:
            asset = tmp_path/relative
            original = asset.read_bytes()
            asset.write_bytes(original + b'broken')
            with pytest.raises(ValueError, match='asset checksum/path mismatch'):
                ReplayEnv(tmp_path, episode)
            asset.write_bytes(original)

    assert warm.raw == cold.raw and warm.outcomes == cold.outcomes
    stale_marker = dict(cold.marker, event_count=cold.marker['event_count']+1)
    with pytest.raises(ValueError, match='episode count mismatch'):
        ReplayEnv(tmp_path, episode, _marker=stale_marker)

    entry.write_bytes(b'corrupt cache')
    repaired = ReplayEnv(tmp_path, episode, _columnar_frames=True)
    np.testing.assert_array_equal(repaired._frame_index.target_starts, cold._frame_index.target_starts)
    assert entry.read_bytes() != b'corrupt cache'


def test_outcome_digest_reuse_keeps_strict_replay_and_detects_tampering(tmp_path, monkeypatch):
    import os
    from legamer.dataset import replay as module, video_digests
    from legamer.tools import stt_model_hash

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent sidecar hashes require fixed Windows NTFS')
    root = tmp_path/'data'
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(module, '_FRAME_CACHE_MIN_ROWS', 0)
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    env = SyntheticUIEnv()
    env.reset(3, 'eval', 'drag')
    with EpisodeRecorder(root, env) as recorder:
        OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=recorder.record_events)
        eid = recorder.finalize()
    outcome = root/'annotations/outcomes'/f'{eid}.parquet'
    cold = ReplayEnv(root, eid, _columnar_frames=True)
    reads = []

    def trace(function):
        def traced(path):
            if path == outcome:
                reads.append(path)
            return function(path)
        return traced

    monkeypatch.setattr(stt_model_hash, 'file_sha256', trace(stt_model_hash.file_sha256))
    monkeypatch.setattr(module, 'digest', trace(module.digest))
    cached_options = dict(_reuse_video_digest=True, _video_digest_read_only=True, _columnar_frames=True)
    ReplayEnv(root, eid, **cached_options)
    assert reads == [outcome]
    reads.clear()
    warm = ReplayEnv(root, eid, **cached_options)
    assert not reads and 'outcomes' not in vars(warm)
    assert warm._terminal_ns == cold._terminal_ns and warm.outcomes == cold.outcomes
    np.testing.assert_array_equal(warm._frame_index.target_starts, cold._frame_index.target_starts)
    ReplayEnv(root, eid)
    assert reads == [outcome]

    stamp = outcome.stat()
    original = outcome.read_bytes()
    outcome.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    os.utime(outcome, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert (outcome.stat().st_size, outcome.stat().st_mtime_ns) == (stamp.st_size, stamp.st_mtime_ns)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        ReplayEnv(root, eid, **cached_options)
    assert reads == [outcome, outcome]
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        warm.validate()
    assert reads == [outcome, outcome, outcome]


def test_terminal_cache_falls_back_to_current_marker_and_uses_first_done_frame(tmp_path, monkeypatch):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.dataset import replay as module
    from legamer.dataset.recorder import digest

    monkeypatch.setattr(module, '_FRAME_CACHE_MIN_ROWS', 0)
    env = SyntheticUIEnv()
    env.reset(3, 'train', 'drag')
    with EpisodeRecorder(tmp_path, env) as rec:
        OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=rec.record_events)
        eid = rec.finalize()

    marker_path = tmp_path/'meta'/'episodes'/f'{eid}.parquet'
    marker = pq.read_table(marker_path).to_pylist()[0]
    relative = f'annotations/outcomes/{eid}.parquet'
    outcomes = tmp_path/relative
    table = pq.read_table(outcomes)

    def write_done_flags(values):
        col = table.schema.get_field_index('task_done')
        pq.write_table(table.set_column(col, 'task_done', pa.array(values, type=pa.bool_())), outcomes)
        assets = json.loads(marker['assets_json'])
        assets[relative] = digest(outcomes)
        marker['assets_json'] = json.dumps(assets)
        pq.write_table(pa.Table.from_pylist([marker]), marker_path)

    write_done_flags([False]*len(table))
    initial = ReplayEnv(tmp_path, eid)
    assert initial._terminal_ns == initial.meta.end_ns
    meta = json.loads(marker['meta_json'])
    meta['end_ns'] += 50_000_000
    marker['meta_json'] = json.dumps(meta)
    pq.write_table(pa.Table.from_pylist([marker]), marker_path)

    def unexpected_validation(*args):
        pytest.fail('warm replay ignored the cached result for no task_done')

    with monkeypatch.context() as guard:
        guard.setattr(ReplayEnv, '_validate_frame_metadata', unexpected_validation)
        assert ReplayEnv(tmp_path, eid)._terminal_ns == meta['end_ns']

    write_done_flags([True]*len(table))
    completed = ReplayEnv(tmp_path, eid)
    assert completed.frames[0]['event_stop'] == 0
    assert completed._terminal_ns == completed.frames[0]['available_ns']
    with monkeypatch.context() as guard:
        guard.setattr(ReplayEnv, '_validate_frame_metadata', unexpected_validation)
        assert ReplayEnv(tmp_path, eid)._terminal_ns == completed._terminal_ns


def test_abort_and_failed_finalize_are_not_visible(tmp_path,monkeypatch):
    from legamer.dataset import recorder as module
    env=SyntheticUIEnv(); env.reset(0)
    rec=EpisodeRecorder(tmp_path,env)
    monkeypatch.setattr(module,'encode_video',lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('encoder failed')))
    with pytest.raises(RuntimeError): rec.finalize()
    assert list_episodes(tmp_path)==[]
    rec.close()
    assert list_episodes(tmp_path)==[]
    assert list((tmp_path/'.pending').iterdir())


@pytest.mark.parametrize('kind', ['synthetic', 'live', 'video', 'teacher'])
def test_rgb_spool_open_failure_closes_raw_and_preserves_writer_policy(tmp_path, monkeypatch, kind):
    from pathlib import Path
    from legamer.capture.session import CaptureSession
    from legamer.dataset.video_import import _VideoSegment
    from legamer.runtime.teacher_adapter import _TeacherRecorder, SyntheticUITeacherAdapter
    from test_step3 import FakeBackend, FakeClock

    opened_raw = []
    open_path = Path.open

    def fail_rgb(path, *args, **kwargs):
        if path.name == 'frames.rgb':
            raise OSError('RGB spool open failure')
        handle = open_path(path, *args, **kwargs)
        if path.suffix == '.jsonl' and path.parent.name == 'events':
            opened_raw.append(handle)
        return handle

    monkeypatch.setattr(Path, 'open', fail_rgb)
    env = SyntheticUIEnv()
    env.reset(2)
    lock = tmp_path/'.writer.lock'
    if kind == 'live':
        clock = FakeClock()
        with CaptureSession(tmp_path, 123, backend=FakeBackend(clock), clock=clock) as session:
            with pytest.raises(OSError, match='RGB spool open failure'):
                session.poll()
            assert lock.is_file() and session.segment is None
            assert len(opened_raw) == 1 and opened_raw[0].closed
    else:
        with pytest.raises(OSError, match='RGB spool open failure'):
            if kind == 'synthetic':
                EpisodeRecorder(tmp_path, env)
            elif kind == 'video':
                _VideoSegment(tmp_path, ffmpeg='unused', width=32, height=32, fps=20,
                              profile='ui_client_px', provenance={})
            else:
                _TeacherRecorder(tmp_path, env, dataset_id='teacher', adapter=SyntheticUITeacherAdapter(),
                                 teacher_name='test', seed=2, ffmpeg=None)
    assert len(opened_raw) == 1 and opened_raw[0].closed
    assert lock.exists() == (os.name != 'nt') and list_episodes(tmp_path) == []
    assert Path(opened_raw[0].name).is_file() == (kind != 'teacher')


def test_multiple_episodes_and_causal_tick_zero(tmp_path):
    for seed in (2,4):
        env=SyntheticUIEnv(); env.reset(seed)
        rec=EpisodeRecorder(tmp_path,env)
        rec.record_events((Event(0,'move',value=(1,0)),))
        episode=rec.finalize()
        import pyarrow.parquet as pq
        frames=pq.read_table(tmp_path/'frames'/'screen'/f'{episode}.parquet').to_pylist()
        signals=pq.read_table(tmp_path/'signals'/f'{episode}.parquet').to_pylist()
        assert signals[0]['frame_id']==frames[0]['frame_id']
        assert frames[1]['available_ns']>signals[0]['decision_ns']
    assert len(list_episodes(tmp_path))==2
    assert all(ReplayEnv(tmp_path,e).validate()['frames_valid'] for e in list_episodes(tmp_path))


def test_replay_validates_event_span_bounds_and_last_availability(tmp_path):
    import json
    import pyarrow.parquet as pq
    from legamer.dataset.recorder import digest, write_table

    env = SyntheticUIEnv()
    env.reset(2)
    with EpisodeRecorder(tmp_path, env) as recorder:
        recorder.record_events((Event(50, 'move', value=(1, 0)),))
        eid = recorder.finalize()

    replay = ReplayEnv(tmp_path, eid)
    first, second = replay.frames
    assert first['event_begin'] == first['event_stop'] == 0
    assert second['event_begin'] == 0 and second['event_stop'] == 1
    assert replay.raw[0].available_ns < second['available_ns']
    marker = dict(replay.marker)
    assets = json.loads(marker['assets_json'])

    events_rel = f'raw/events/{eid}.jsonl'
    event_path = tmp_path/events_rel
    original_events = event_path.read_bytes()
    event = json.loads(original_events)
    for available in (second['available_ns'], second['available_ns'] + 1):
        event['available_ns'] = available
        event_path.write_text(json.dumps(event) + '\n', encoding='utf8')
        assets[events_rel] = digest(event_path)
        marker['assets_json'] = json.dumps(assets)
        with pytest.raises(ValueError, match='post-effect frame available'):
            ReplayEnv(tmp_path, eid, _marker=marker)
    event_path.write_bytes(original_events)
    assets[events_rel] = digest(event_path)

    frames_rel = f'frames/screen/{eid}.parquet'
    frame_path = tmp_path/frames_rel
    rows = pq.read_table(frame_path).to_pylist()
    for stop, error in [(0, 'unreferenced raw events'), (2, 'frame/event/outcome FK mismatch')]:
        rows[-1]['event_stop'] = stop
        write_table(frame_path, rows)
        assets[frames_rel] = digest(frame_path)
        marker['assets_json'] = json.dumps(assets)
        with pytest.raises(ValueError, match=error):
            ReplayEnv(tmp_path, eid, _marker=marker)


def test_finalize_interruption_after_assets_preserves_prior_commit(tmp_path,monkeypatch):
    """A crash before the episode-index rename must not publish partial data."""
    import legamer.dataset.recorder as module
    e=SyntheticUIEnv(); e.reset(2)
    previous=EpisodeRecorder(tmp_path,e).finalize()
    e.reset(3)
    rec=EpisodeRecorder(tmp_path,e)
    original=module.os.replace
    def interrupt(src,dst):
        if str(dst).endswith(rec.episode_id+'.parquet') and dst.parent.name=='episodes':
            raise OSError('injected commit interruption')
        return original(src,dst)
    monkeypatch.setattr(module.os,'replace',interrupt)
    with pytest.raises(OSError,match='commit interruption'): rec.finalize()
    assert list_episodes(tmp_path)==[previous]
    assert ReplayEnv(tmp_path,previous).validate()['frames_valid']
    assert (tmp_path/'.writer.lock').exists() == (os.name != 'nt')


def test_ns_contract_bindings_and_evaluator_only_links():
    from legamer.core.schema import ActionProposal,ExecutionReceipt,PlanActionLink,RawInputEvent
    f=FrameRecord('f','ep','screen',0,0,0,'v')
    ob=ObservationBundle('ep','epoch',0,(f,))
    chunk=_fixture_action_chunk('c',(ActionStep('s',0),),1)
    p=ActionProposal('p','ep','epoch','snapshot',('f',),1,chunk)
    p.validate_observation(ob)
    ExecutionReceipt('r','ep','p','executed',2,('s',)).validate_proposal(p)
    with pytest.raises(ValueError): replace(p,observation_frame_ids=('missing',)).validate_observation(ob)
    with pytest.raises(ValueError): ExecutionReceipt('r','ep','p','executed',0,('s',)).validate_proposal(p)
    plan=PlanEvent('plan','ep','logical',1,'create','goal',0)
    event=RawInputEvent('e','ep',0,0,0,'move',value=(1,0))
    link=PlanActionLink('l','ep','plan',('e',),'completed')
    link.validate_sources([plan],[event])
    with pytest.raises(ValueError): link.validate_sources([plan],[])
    with pytest.raises(ValueError): ObservationBundle('other','epoch',0,(f,))


def test_real_process_exit_leaves_no_completed_episode(tmp_path):
    """Actual process exit, not a mock of a writer exception."""
    import subprocess
    from pathlib import Path
    source=str(Path(__file__).resolve().parents[1]/'src')
    program='import sys,os; sys.path.insert(0,sys.argv[1]); from legamer.envs.synthetic_ui import SyntheticUIEnv; from legamer.dataset import EpisodeRecorder; r=EpisodeRecorder(sys.argv[2],SyntheticUIEnv()); os._exit(7)'
    result=subprocess.run([sys.executable,'-I','-B','-c',program,source,str(tmp_path)],capture_output=True,timeout=20)
    assert result.returncode==7,result.stderr
    assert list_episodes(tmp_path)==[]
    from legamer.core.writer_lease import close_writer_lease, open_writer_lease
    lock = tmp_path/'.writer.lock'
    assert lock.exists() == (os.name != 'nt')
    fd = open_writer_lease(lock)
    close_writer_lease(lock, fd)


def test_video_profile_validation_and_quality_gate(tmp_path,monkeypatch):
    from legamer.dataset.video import video_settings
    from legamer.dataset import recorder as module
    with pytest.raises(ValueError): video_settings('unknown',20)
    with pytest.raises(ValueError): video_settings('h264_yuv420p',52)
    env=SyntheticUIEnv()
    rec=EpisodeRecorder(tmp_path,env,crf=21)
    assert rec.info['crf']==21
    # A real encode followed by a deliberately corrupted decoded frame must fail
    # the frozen quality gate, preserve staging, and publish no marker.
    monkeypatch.setattr(module,'decode_frames',lambda *a,**k: (np.full((3,256,256),255,dtype=np.uint8) for _ in range(1)))
    with pytest.raises(ValueError,match='quality'): rec.finalize()
    assert list_episodes(tmp_path)==[]
    assert rec.stage.exists()
