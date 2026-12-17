"""Named Step2 failures: future/padding, terminal masks, split leakage and optional imports."""
import json
import os,sys,subprocess
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pytest
from pathlib import Path
from legamer.core.schema import FrameRecord
from legamer.dataset.window import ObservationAssembler,LeGamerWindowDataset,DecodedFrameCache
from legamer.dataset import EpisodeRecorder
from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy


def test_training_signal_order_validates_chunks_and_legacy_values():
    import pyarrow as pa
    from legamer.dataset.window import _signal_order_matches

    start = 1_000_000_000
    times = [start + i * 50_000_000 for i in range(4)]
    first = pa.table({'episode_id': ['ep', 'ep'], 'tick_index': [0, 1], 'decision_ns': times[:2]})
    tail = pa.table({'episode_id': ['ep', 'ep'], 'tick_index': [2, 3], 'decision_ns': times[2:]})
    assert _signal_order_matches(pa.concat_tables([first, tail]), 'ep', start)
    for name, values in (
        ('episode_id', ['other', 'ep']),
        ('tick_index', [1, 3]),
        ('decision_ns', [times[2] + 1, times[3]]),
        ('decision_ns', [None, times[3]]),
    ):
        index = tail.schema.get_field_index(name)
        malformed = tail.set_column(index, name, pa.array(values, type=tail[name].type))
        assert not _signal_order_matches(pa.concat_tables([first, malformed]), 'ep', start)

    legacy = first.set_column(1, 'tick_index', pa.array([0., 1.]))
    assert _signal_order_matches(legacy, 'ep', start)
    high = 2**63 - 1
    wrapped = first.set_column(2, 'decision_ns', pa.array([high, high + 50_000_000 - 2**64]))
    assert not _signal_order_matches(wrapped, 'ep', high)


def test_video_stats_keep_high_pixel_squares_and_constant_channels(tmp_path):
    from types import SimpleNamespace

    first = np.full((3, 4, 4), 255, dtype=np.uint8)
    second = first.copy()
    first[0] = second[0] = 173
    second[1] = 0
    first[2] = 254
    dataset = LeGamerWindowDataset.__new__(LeGamerWindowDataset)
    dataset.split = 'train'
    dataset.episode_ids = ['a', 'b']
    dataset.episodes = {
        eid: {'replay': SimpleNamespace(observations=lambda image=image: iter([SimpleNamespace(image=image)]))}
        for eid, image in zip(dataset.episode_ids, (first, second), strict=True)
    }

    path = tmp_path/'stats.json'
    result = dataset.compute_stats(path)
    assert result == json.loads(path.read_text('utf8'))
    assert result['frame_count'] == 2 and result['episode_ids'] == ['a', 'b']
    assert result['mean'] == [173/255, .5, 509/510]
    assert result['std'] == [0., .5, 1/510]


def test_episode_rgb_stats_cache_rechecks_media_and_only_decodes_new_episodes(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing, nullcontext
    from legamer.dataset import episode_rgb_stats as stats_module
    from legamer.dataset.replay import ReplayEnv

    def record(seed):
        env = SyntheticUIEnv()
        env.reset(seed, 'train', 'drag')
        with EpisodeRecorder(tmp_path, env) as rec:
            OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=rec.record_events)
            return rec.finalize()

    first = record(0)
    data = LeGamerWindowDataset(tmp_path, split='train')
    assert data.compute_stats()['frame_count'] > 0
    original = ReplayEnv.observations
    opens = []

    def counted(replay):
        opens.append(replay.episode_id)
        return original(replay)

    monkeypatch.setattr(ReplayEnv, 'observations', counted)
    data.compute_stats()
    assert not opens
    second = record(101)
    both = LeGamerWindowDataset(tmp_path, split='train')
    incremental = both.compute_stats()
    assert opens == [second]
    with monkeypatch.context() as guard:
        guard.setattr(stats_module, 'episode_rgb_stats_cache', lambda _: nullcontext(None))
        assert both.compute_stats() == incremental
    assert opens[1:] == both.episode_ids

    for relative in (f'videos/screen/{first}.mp4', f'frames/screen/{first}.parquet'):
        asset = tmp_path/relative
        original_asset = asset.read_bytes()
        try:
            asset.write_bytes(original_asset + b'broken')
            with pytest.raises(ValueError, match='asset checksum/path mismatch'):
                both.compute_stats()
        finally:
            asset.write_bytes(original_asset)

    cache_path = tmp_path/'meta'/'.episode-rgb-stats.sqlite3'
    with closing(sqlite3.connect(cache_path)) as db, db:
        db.execute('UPDATE rgb_v1 SET payload=? WHERE episode=?', (b'invalid', first))
    opens.clear()
    assert both.compute_stats() == incremental
    assert opens == [first]

    with closing(sqlite3.connect(cache_path)) as db, db:
        db.execute('DELETE FROM rgb_v1')
    statements = []
    connect = sqlite3.connect

    def track(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if path == cache_path:
            db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, 'connect', track)
    opens.clear()
    assert both.compute_stats() == incremental
    assert opens == both.episode_ids
    assert statements.count('COMMIT') == 1
    opens.clear()
    assert both.compute_stats() == incremental
    assert not opens and statements.count('COMMIT') == 1


def test_warm_rgb_stats_reuses_video_hash_and_rejects_mutation(tmp_path, monkeypatch):
    from legamer.dataset import episode_rgb_stats, video_digests
    from legamer.tools import stt_model_hash

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent video digests require fixed Windows NTFS')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    root = tmp_path/'dataset'
    env = SyntheticUIEnv()
    env.reset(3, 'train', 'drag')
    with EpisodeRecorder(root, env) as recorder:
        OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=recorder.record_events)
        eid = recorder.finalize()
    dataset = LeGamerWindowDataset(root, split='train')
    expected = dataset.compute_stats()
    movie = root/'videos/screen'/f'{eid}.mp4'
    frame_index = root/'frames/screen'/f'{eid}.parquet'
    read_files = []

    def count(function):
        def traced(path):
            read_files.append(path)
            return function(path)
        return traced

    monkeypatch.setattr(stt_model_hash, 'file_sha256', count(stt_model_hash.file_sha256))
    monkeypatch.setattr(episode_rgb_stats, 'digest', count(episode_rgb_stats.digest))
    assert dataset.compute_stats() == expected
    assert read_files == [frame_index]

    before = movie.stat()
    with movie.open('r+b') as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first[0] ^ 1]))
    os.utime(movie, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (movie.stat().st_size, movie.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        dataset.compute_stats()
    assert read_files == [frame_index, movie]


@pytest.mark.parametrize('managed_stage', [False, True])
def test_training_video_digest_hits_and_rejects_same_stat_rewrite(tmp_path, monkeypatch, managed_stage):
    from legamer.dataset import video_digests
    from legamer.dataset.replay import ReplayEnv
    from legamer.tools import stt_model_hash

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent training MP4 digests require fixed Windows NTFS')
    source = tmp_path
    profile = tmp_path / 'profile'
    if managed_stage:
        source = tmp_path / 'stage' / 'game'
        source.parent.mkdir()
        (source.parent / 'staging_manifest.json').write_text('{}', encoding='utf8')
        monkeypatch.setenv('LOCALAPPDATA', str(profile))
        monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    for seed, episode_id in enumerate(('a-first', 'b-last')):
        env = SyntheticUIEnv()
        env.reset(seed, 'train', 'drag')
        with EpisodeRecorder(source, env, episode_id=episode_id) as recorder:
            OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=recorder.record_events)
            eid = recorder.finalize()
    movie = source/'videos'/'screen'/f'{eid}.mp4'
    direct = stt_model_hash.file_sha256
    reads = []

    def tracked(path):
        reads.append(path)
        return direct(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', tracked)
    cold = LeGamerWindowDataset(source, split='train')
    expected_reads = [source/'videos/screen'/f'{episode_id}.mp4' for episode_id in cold.episode_ids]
    assert reads == expected_reads
    import sqlite3

    readers = []
    connect = sqlite3.connect
    path = (profile / 'legamer/video-source-hashes-v1.sqlite3' if managed_stage
            else source / 'meta/.training-video-hashes-v1.sqlite3')

    def track_connect(database, *args, **kwargs):
        db = connect(database, *args, **kwargs)
        if database == path.as_uri() + '?mode=ro':
            readers.append(db)
        return db

    monkeypatch.setattr(sqlite3, 'connect', track_connect)
    warm = LeGamerWindowDataset(source, split='train')
    assert reads == expected_reads
    assert len(readers) == 1
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        readers[0].execute('SELECT 1')
    assert all(episode['replay']._cached_file_digest is None for episode in warm.episodes.values())
    assert cold.index[0] == warm.index[0]
    assert np.array_equal(cold[0]['images'], warm[0]['images'])
    strict = ReplayEnv(source, eid)
    np.testing.assert_array_equal(next(strict.observations()).image,
                                  next(warm.episodes[eid]['replay'].observations()).image)
    if managed_stage:
        assert (profile / 'legamer/video-source-hashes-v1.sqlite3').is_file()
        assert not (source / 'meta/.training-video-hashes-v1.sqlite3').exists()
        with monkeypatch.context() as scoped:
            inside_stage = source.parent / 'sibling-profile'
            scoped.setenv('LOCALAPPDATA', str(inside_stage))
            scoped.setattr(video_digests, 'file_sha256', tracked)
            assert len(LeGamerWindowDataset(source, split='train')) == len(warm)
            assert reads == expected_reads * 2
            del reads[len(expected_reads):]
            assert not inside_stage.exists()

    before = movie.stat()
    with movie.open('r+b') as handle:
        first = handle.read(1)
        handle.seek(0)
        handle.write(bytes([first[0] ^ 1]))
    os.utime(movie, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = movie.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        warm.episodes[eid]['replay'].validate()
    assert reads == expected_reads
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        LeGamerWindowDataset(source, split='train')
    assert reads == [*expected_reads, movie.resolve()]
    assert len(readers) == 2
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        readers[1].execute('SELECT 1')


def test_read_only_replay_reuses_external_video_hashes(tmp_path, monkeypatch):
    from legamer.dataset import video_digests
    from legamer.dataset.replay import ReplayEnv
    from legamer.tools import stt_model_hash

    source = tmp_path/'source'
    profile = tmp_path/'profile'
    monkeypatch.setenv('LOCALAPPDATA', str(profile))
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent video digests require fixed Windows NTFS')
    env = SyntheticUIEnv()
    env.reset(0, 'train', 'drag')
    with EpisodeRecorder(source, env) as recorder:
        OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=recorder.record_events)
        eid = recorder.finalize()
    movie = source/'videos/screen'/f'{eid}.mp4'
    read_hash = stt_model_hash.file_sha256
    before = {path: read_hash(path) for path in source.rglob('*') if path.is_file()}
    reads = []

    def tracked(path):
        reads.append(path)
        return read_hash(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', tracked)

    def open_replay(cached=None):
        return ReplayEnv(source, eid, _reuse_video_digest=True, _video_digest_read_only=True,
                         _cached_file_digest=cached)

    cold = open_replay()
    warm = open_replay()
    assert reads == [movie]
    cache = profile/'legamer/video-source-hashes-v1.sqlite3'
    assert cache.is_file()
    assert list(cold.frames) == list(warm.frames)
    assert {path: read_hash(path) for path in source.rglob('*') if path.is_file()} == before

    with monkeypatch.context() as scoped:
        scoped.setenv('LOCALAPPDATA', str(source))
        reads.clear()
        open_replay()
        assert reads == [movie] and not (source/'legamer').exists()

    reads.clear()
    import sqlite3

    readers = []
    direct = sqlite3.connect

    def track_connect(database, *args, **kwargs):
        db = direct(database, *args, **kwargs)
        if database == cache.as_uri()+'?mode=ro':
            readers.append(db)
        return db

    monkeypatch.setattr(sqlite3, 'connect', track_connect)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        with stt_model_hash.file_sha256_read_session() as cached:
            for _ in range(3):
                assert list(open_replay(cached).frames) == list(warm.frames)
            assert len(readers) == 1 and not reads
            stat = movie.stat()
            with movie.open('r+b') as stream:
                first = stream.read(1)
                stream.seek(0)
                stream.write(bytes([first[0] ^ 1]))
            os.utime(movie, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            assert (movie.stat().st_size, movie.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
            open_replay(cached)
    assert reads == [movie] and not (source/'meta/.training-video-hashes-v1.sqlite3').exists()
    assert len(readers) == 1
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        readers[0].execute('SELECT 1')


def test_asof_padding_age_and_no_future():
    rows=[FrameRecord('a','ep','screen',0,0,0,'v'),FrameRecord('b','ep','screen',1,100,110,'v')]
    pictures={'a':np.zeros((3,256,256),np.uint8),'b':np.full((3,256,256),255,np.uint8)}
    assemble=ObservationAssembler(offsets_ns=(-150,-100,-50,0))
    result=assemble.assemble('ep',100,rows,pictures.__getitem__,goal_text='goal')
    assert result['frame_ids']==(None,'a','a','a')
    assert result['frame_pad_mask'].tolist()==[True,False,True,True]
    assert result['frame_age_ns'].tolist()==[-1,0,50,100]
    assert result['images'].dtype==np.uint8 and result['images'].shape==(4,3,256,256)
    later=assemble.assemble('ep',110,rows,pictures.__getitem__)
    assert later['frame_ids'][-1]=='b'
    with pytest.raises(ValueError): assemble.assemble('other',110,rows,pictures.__getitem__)
    with pytest.raises(ValueError): ObservationAssembler(offsets_ns=(-10,1))


def test_frame_lookup_preserves_ties_and_causal_target_runs():
    rows = [
        FrameRecord('first','ep','screen',0,0,0,'same'),
        FrameRecord('middle','ep','screen',1,50_000_000,50_000_000,'other'),
        FrameRecord('late_tie','ep','screen',2,50_000_000,50_000_000,'same'),
        FrameRecord('future','ep','screen',3,60_000_000,100_000_000,'next'),
    ]
    get_image = lambda _: np.zeros((3,8,8),dtype=np.uint8)
    unordered = [rows[2], rows[0], rows[3], rows[1]]
    result = ObservationAssembler(frame_stack=4).assemble('ep',99_000_000,unordered,get_image)
    assert result['frame_ids']==('late_tie',)*4
    assert result['frame_pad_mask'].tolist()==[True,True,True,False]
    assert result['frame_sample_ns']==(50_000_000,)*4

    result = ObservationAssembler(offsets_ns=(-10**30,-49_000_000)).assemble('ep',99_000_000,unordered,get_image)
    assert result['frame_ids']==(None,'late_tie')
    assert result['target_version']=='same'


def test_dataset_live_equivalence_masks_and_train_stats(tmp_path,monkeypatch):
    for split,seed in [('train',0),('eval',101)]:
        e=SyntheticUIEnv(); e.reset(seed,split,'drag')
        with EpisodeRecorder(tmp_path,e) as writer:
            OracleRelativePolicy(overshoot_recovery=True).run(e,on_events=writer.record_events)
            writer.finalize()
    # Double-click inside one tick is a real raw/compiler collision; its target
    # must not become a valid BC label merely because the window is in bounds.
    from legamer.core.codec import Event
    e=SyntheticUIEnv(); e.reset(200,'train','click')
    with EpisodeRecorder(tmp_path,e) as writer:
        writer.record_events(tuple(Event(t,k,'LMB') for t,k in [(0,'down'),(10,'up'),(20,'down'),(30,'up')]))
        collision_episode=writer.finalize()
    validated = []
    validate = FrameRecord.__post_init__

    def count_validation(frame):
        validate(frame)
        validated.append((frame.episode_id, frame.frame_id))

    with monkeypatch.context() as patch:
        patch.setattr(FrameRecord, '__post_init__', count_validation)
        train=LeGamerWindowDataset(tmp_path,split='train',horizon=4,cache_bytes=4*1024*1024)
    indexed = [(frame.episode_id, frame.frame_id)
               for episode in train.episodes.values() for frame in episode['frame_index'].rows]
    assert indexed and validated == indexed
    collision_index=next(i for i,(eid,tick) in enumerate(train.index) if eid==collision_episode and tick==0)
    assert not train[collision_index]['action_loss_mask'][0]
    evaluate=LeGamerWindowDataset(tmp_path,split='eval',horizon=4)
    assert set(train.episode_ids).isdisjoint(evaluate.episode_ids)
    for i in (0,len(train)-1):
        sample=train[i]
        live=train.assembler.assemble(sample['episode_id'],sample['decision_ns'],train.episodes[sample['episode_id']]['frame_records'],
            lambda frame_id:train.frame_image(sample['episode_id'],frame_id),goal_text=sample['goal_text'],state=sample['state'])
        assert np.array_equal(live['images'],sample['images'])
        assert np.array_equal(live['frame_pad_mask'],sample['frame_pad_mask'])
        assert live['frame_ids']==sample['frame_ids']
    assert not train[len(train)-1]['action_loss_mask'][-1]
    opens=train.cache.decoder_opens
    train[0]; train[0]
    assert train.cache.decoder_opens==opens
    assert train.cache.bytes_used<=train.cache.budget
    training_replay = train.episodes[collision_episode]['replay']
    assert 'raw' not in vars(training_replay) and 'outcomes' not in vars(training_replay)
    from legamer.dataset.replay import ReplayEnv
    manifest = training_replay.marker['assets_json']
    loads = json.loads
    manifest_reads = 0

    def count_manifest(text, *args, **kwargs):
        nonlocal manifest_reads
        manifest_reads += int(text == manifest)
        return loads(text, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(json, 'loads', count_manifest)
        standalone = ReplayEnv(tmp_path, collision_episode)
        assert training_replay.raw == standalone.raw and training_replay.outcomes == standalone.outcomes
    assert manifest_reads == 1
    for attribute, relative in (
        ('raw', f'raw/events/{collision_episode}.jsonl'),
        ('outcomes', f'annotations/outcomes/{collision_episode}.parquet'),
    ):
        delattr(training_replay, attribute)
        path = tmp_path / relative
        original = path.read_bytes()
        try:
            path.write_bytes(original + b' ')
            with pytest.raises(ValueError, match='asset checksum/path mismatch'):
                getattr(training_replay, attribute)
        finally:
            path.write_bytes(original)
    stats=train.compute_stats()
    assert stats['split']=='train' and stats['episode_ids']==train.episode_ids
    with pytest.raises(ValueError): evaluate.compute_stats()
    small=DecodedFrameCache(budget=1)
    small.put(('ep',0),np.zeros((3,256,256),np.uint8))
    assert small.bytes_used<=1


def test_raw_replay_stream_checks_hash_before_caching_events(tmp_path):
    import hashlib
    from legamer.dataset.replay import ReplayEnv

    replay = ReplayEnv.__new__(ReplayEnv)
    replay.root = tmp_path
    replay.episode_id = 'ep'
    relative = 'raw/events/ep.jsonl'
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    expected = [
        dict(event_id=f'ev{i}', episode_id='ep', sequence=i, occurred_ns=i,
             available_ns=i, kind='text', value='한글 입력')
        for i in range(2)
    ]
    content = '\r\n'.join(json.dumps(row, ensure_ascii=False) for row in expected).encode('utf-8')
    replay._asset_checksums = {relative: hashlib.sha256(content).hexdigest()}

    damaged = content + b'\n{'
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        _ = replay.raw
    assert 'raw' not in vars(replay)

    replay._asset_checksums[relative] = hashlib.sha256(damaged).hexdigest()
    with pytest.raises(json.JSONDecodeError):
        _ = replay.raw
    assert 'raw' not in vars(replay)

    path.write_bytes(content)
    replay._asset_checksums[relative] = hashlib.sha256(content).hexdigest()
    assert [event.sequence for event in replay.raw] == [0, 1]
    assert [event.value for event in replay.raw] == ['한글 입력', '한글 입력']


def test_replay_raw_event_index_keeps_values_and_checks_source_on_hit(tmp_path, monkeypatch):
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.capture.session import CaptureSession
    from legamer.dataset import replay as module, video_digests
    from legamer.dataset.replay import ReplayEnv
    from legamer.tools import stt_model_hash
    from test_step3 import FakeBackend, FakeClock

    clock = FakeClock()
    backend = FakeBackend(clock)
    observer = BufferedInputObserver(123, backend, clock, state_reader=lambda:([False]*112,[True]*112))
    with CaptureSession(tmp_path, 123, backend=backend, clock=clock, observer=observer) as capture:
        assert capture.poll()
        origin = clock.t
        for i in range(1, 37):
            for j in range(40):
                clock.t = origin + (i-1)*50_000_000 + (j+1)*1_000_000
                observer.emit('move', value=(j, -.25))
            observer.emit('down', 'W')
            observer.emit('up', 'W')
            clock.t = origin + i*50_000_000
            assert capture.poll()
        eid = capture.segment.episode_id

    profile = tmp_path.parent/f'{tmp_path.name}-profile'
    monkeypatch.setenv('LOCALAPPDATA', str(profile))
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    raw = tmp_path/'raw'/'events'/f'{eid}.jsonl'
    use_cache = stt_model_hash._on_local_ntfs(raw)
    cold = ReplayEnv(tmp_path, eid)
    expected = cold.raw
    assert len(expected) > 1500

    direct_hash = stt_model_hash.file_sha256
    raw_reads = []

    def track(path):
        if path == raw:
            raw_reads.append(path)
        return direct_hash(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', track)
    assert ReplayEnv(tmp_path, eid).raw == expected
    if use_cache:
        assert raw_reads == [raw]
    raw_reads.clear()
    ranges = [(0, 50_000_000), (100_000_000, 250_000_000), (0, 1_000_000_000),
              (0, 1_050_000_000), (0, 975_000_000)]
    with monkeypatch.context() as patch:
        def unexpected_parse(*args):
            pytest.fail('warm replay parsed the original JSONL')
        patch.setattr(ReplayEnv, '_parse_raw_records', unexpected_parse)
        warm = ReplayEnv(tmp_path, eid, _columnar_frames=True)
        assert {'raw', '_raw_index', 'outcomes'}.isdisjoint(vars(warm))
        for start, end in ranges:
            found = [event for event in expected if start <= event.available_ns <= end]
            assert warm._input_events_between(start, end, limit=128) == (found[-128:], len(found))
        assert 'raw' not in vars(warm) and '_raw_index' in vars(warm)
        assert warm.raw == expected and isinstance(warm.raw, list)
        if use_cache:
            assert raw_reads == []

    original = raw.read_bytes()
    stamp = raw.stat()
    raw.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    os.utime(raw, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert (raw.stat().st_size, raw.stat().st_mtime_ns) == (stamp.st_size, stamp.st_mtime_ns)
    raw_reads.clear()
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        ReplayEnv(tmp_path, eid)
    if use_cache:
        assert raw_reads == [raw]
    del warm.raw
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        _ = warm.raw
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        warm.validate()
    raw.write_bytes(original)
    cache = tmp_path/'.replay-event-cache'/f'{eid}.arrow'
    cache.write_bytes(b'corrupt')
    assert ReplayEnv(tmp_path, eid).raw == expected

    from importlib.util import module_from_spec, spec_from_file_location

    code = Path(module.__file__).read_text(encoding='utf-8')

    def revision(name, old, new):
        updated = code.replace(old, new, 1)
        assert updated != code
        file = tmp_path/f'{name}.py'
        file.write_text(updated, encoding='utf-8')
        spec = spec_from_file_location(f'legamer.dataset.{name}', file)
        changed = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, changed)
        spec.loader.exec_module(changed)
        return changed

    neutral = revision('replay_video_change', '    def observations(self):',
                       '    # Revised video playback.\n    def observations(self):')
    changed_validator = revision('replay_validator_change', '        if late_event:',
                                  '        if late_event or episode_id:')
    changed_parser = revision('replay_parser_change', 'RawInputEvent(**json.loads(record))',
                               'RawInputEvent(**dict(json.loads(record)))')
    assert neutral._raw_event_cache_recipe() == module._raw_event_cache_recipe()
    assert neutral._frame_validation_recipe() == module._frame_validation_recipe()
    assert changed_validator._raw_event_cache_recipe() == module._raw_event_cache_recipe()
    assert changed_parser._raw_event_cache_recipe() != module._raw_event_cache_recipe()
    assert changed_parser._frame_validation_recipe() != module._frame_validation_recipe()

    def unexpected_work(*args):
        pytest.fail('cached replay repeated parsing or validation')

    with monkeypatch.context() as patch:
        patch.setattr(neutral.ReplayEnv, '_parse_raw_records', unexpected_work)
        patch.setattr(neutral.ReplayEnv, '_validate_frame_metadata', unexpected_work)
        patch.setattr(changed_validator.ReplayEnv, '_parse_raw_records', unexpected_work)
        reopened = neutral.ReplayEnv(tmp_path, eid, _columnar_frames=True)
        assert reopened.raw == expected and reopened._terminal_ns == warm._terminal_ns
        np.testing.assert_array_equal(reopened._frame_index.target_starts, warm._frame_index.target_starts)
        with pytest.raises(ValueError, match='post-effect frame'):
            changed_validator.ReplayEnv(tmp_path, eid)

    before = cache.read_bytes()
    assert changed_parser.ReplayEnv(tmp_path, eid).raw == expected
    assert cache.read_bytes() != before


def test_optional_hnets_boundary_in_fresh_process():
    root=str(Path(__file__).resolve().parents[1]/'src')
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer,legamer.core,legamer.dataset,legamer.envs,legamer.runtime;assert 'torch' not in sys.modules and 'hnets' not in sys.modules;print('CORE_TORCH_HNETS_FREE')"
    r=subprocess.run([sys.executable,'-I','-B','-c',code,root],capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr


def test_explicit_adapter_tiny_cpu_gradients():
    """Opt-in module loads H-nets only here; gradients traverse its frozen LM."""
    source=os.environ.get('LEGAMER_HNETS_SOURCE')
    if not source:
        raise RuntimeError('Set LEGAMER_HNETS_SOURCE for the required adapter CPU integration test')
    root=str(Path(__file__).resolve().parents[1]/'src')
    program=r'''
import sys,os,numpy as np
sys.path.insert(0,sys.argv[1])
import legamer
assert 'torch' not in sys.modules and 'hnets' not in sys.modules
from legamer.adapters.hnets import HNetBCPolicy
import torch
from hnets.model import HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec
from hnets.vision_hit import VisionHiTConfig
from legamer.core.action import ActionState,ActionStep,MotionSpec
cfg=HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.),),center=CenterSpec(dim=64,pattern='GA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8)
torch.set_num_threads(1);torch.manual_seed(1)
vc=VisionHiTConfig(patch_size=32,d_lv1=32,d_lv2=48,d_lv3=64,heads_lv1=4,heads_lv2=4,heads_lv3=4,num_slots=2,window_size=2,ffn_mult=2.)
p=HNetBCPolicy(HierarchicalHNetLM(cfg),vision_cfg=vc,vision_backend='hit')
s=dict(images=np.zeros((4,3,256,256),np.uint8),frame_ids=(None,None,None,'f'),goal_text='Click red.',state=ActionState(supported=(True,)+(False,)*111),target_steps=(ActionStep('a',0),ActionStep('b',50),ActionStep('c',100),ActionStep('d',150)),action_loss_mask=np.ones(4,dtype=bool), motion=MotionSpec(), channel_label_mask=((True,)+(False,)*111,)*4,training_capabilities=(True,)+(False,)*111)
r=p.loss(s);r['loss'].backward()
assert not any(x.grad is not None for x in p.lm.parameters())
assert any(x.grad is not None and x.grad.abs().sum()>0 for x in p.vision.parameters())
assert any(x.grad is not None and x.grad.abs().sum()>0 for x in p.fusion.parameters())
print('OPTIONAL_ADAPTER_CPU_GRADIENT_PASS')
'''
    r=subprocess.run([sys.executable,'-I','-B','-c',program,root],capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr


def test_recorded_microsteps_have_correct_cursor_labels(tmp_path):
    """Old chunk-end capture gives stale cursor to intermediate action targets."""
    from legamer.core.codec import Event
    e=SyntheticUIEnv();e.reset(3,'train','drag')
    with EpisodeRecorder(tmp_path,e) as writer:
        OracleRelativePolicy(overshoot_recovery=True).run(e,on_events=writer.record_events)
        writer.finalize()
    dataset=LeGamerWindowDataset(tmp_path,split='train')
    for i in range(len(dataset)):
        sample=dataset[i]; ep=dataset.episodes[sample['episode_id']]['replay']
        actual=SyntheticUIEnv();actual.reset(ep.meta.seed,ep.meta.split,ep.meta.task_type)
        actual.apply_events([Event(r.occurred_ns//1000000,r.kind,r.channel,r.value,r.step_id) for r in ep.raw if r.occurred_ns<sample['decision_ns']])
        assert np.allclose(np.array(sample['state'].cursor_uv)*255,actual.cursor,atol=1e-6)


def test_rollout_has_no_oracle_input_and_cleans_callback_failure():
    from legamer.runtime.synthetic_rollout import rollout
    from legamer.core.action import ActionStep
    e=SyntheticUIEnv();e.reset(0)
    calls=[]
    def predict(sample):
        assert not {'oracle','target_bbox','target_center'} & set(sample)
        calls.append(1)
        if len(calls)==2:raise RuntimeError('model failure')
        commands=[0]*112;commands[0]=1
        return ActionStep('hold',0,commands=tuple(commands))
    with pytest.raises(RuntimeError,match='model failure'):rollout(e,predict)
    assert not e._left_down


def test_supervised_action_label_with_missing_commands_fails_in_both_readers(tmp_path):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.dataset.mixed import filter_idle_ticks
    from legamer.dataset.recorder import digest
    from test_step9f_quality_feedback import record

    eid = record(tmp_path)
    signal_path = tmp_path / 'signals' / f'{eid}.parquet'
    signals = pq.read_table(signal_path)
    rows = signals.to_pylist()
    row = next(row for row in rows if row['loss_mask'])
    label = json.loads(row['action_json'])
    del label['step']['commands']
    row['action_json'] = json.dumps(label)

    with pytest.raises(ValueError, match='missing ActionStep fields'):
        filter_idle_ticks(rows, keep_idle_ratio=1)

    pq.write_table(pa.Table.from_pylist(rows, schema=signals.schema), signal_path)
    marker_path = tmp_path / 'meta/episodes' / f'{eid}.parquet'
    marker = pq.read_table(marker_path)
    updated = marker.to_pylist()
    assets = json.loads(updated[0]['assets_json'])
    assets[f'signals/{eid}.parquet'] = digest(signal_path)
    updated[0]['assets_json'] = json.dumps(assets)
    pq.write_table(pa.Table.from_pylist(updated, schema=marker.schema), marker_path)
    dataset = LeGamerWindowDataset(tmp_path, split='train')
    index = next(i for i, ref in enumerate(dataset.index) if ref == (eid, row['tick_index']))
    with pytest.raises(ValueError, match='missing ActionStep fields'):
        dataset[index]


def test_verified_parquet_signal_rows_decode_bounded_groups_and_keep_snapshot(tmp_path, monkeypatch):
    from collections import OrderedDict
    from hashlib import sha256
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.dataset.replay import _VerifiedSignalAsset
    from legamer.dataset import window

    relative='signals/example.parquet'
    path=tmp_path/relative
    path.parent.mkdir()
    table=pa.table({'tick_index':range(30),'action_json':[str(i)*100 for i in range(30)]})
    pq.write_table(table,path,row_group_size=5,compression='zstd')
    marker={'assets_json':json.dumps({relative:sha256(path.read_bytes()).hexdigest()})}
    asset=_VerifiedSignalAsset(tmp_path,'example',marker)
    opened=asset.open
    groups=[]
    supplied_footers=[]

    class Reader:
        def __init__(self, *, metadata=None):
            self.footer = metadata

        def __enter__(self):
            supplied_footers.append(self.footer)
            self.reader=opened(metadata=self.footer)
            self.metadata=self.reader.metadata
            return self

        def __exit__(self,*exc):
            self.reader.close()

        def read_row_group(self,index,**kwargs):
            groups.append(index)
            return self.reader.read_row_group(index,**kwargs)

    monkeypatch.setattr(asset,'open',Reader)
    cache=OrderedDict()
    footers=OrderedDict()
    monkeypatch.setattr(window, '_SIGNAL_FOOTER_CACHE_SIZE', 1)
    rows=window._ParquetSignalRows(asset,table.column_names,cache,footers)
    expected=table.to_pylist()
    assert not groups
    assert rows[4:7]==expected[4:7] and groups==[0,1]
    assert rows[6]==expected[6] and groups==[0,1]
    footer = footers[asset]
    assert supplied_footers == [None, footer, footer]

    another = _VerifiedSignalAsset(tmp_path,'example',marker)
    window._ParquetSignalRows(another,table.column_names,cache,footers)
    assert tuple(footers) == (another,)
    assert rows[10] == expected[10]
    assert supplied_footers[-1] is None and tuple(footers) == (asset,)
    assert rows[15] == expected[15]
    assert supplied_footers[-1] is footers[asset]
    path.write_bytes(b'changed after checking hash')
    assert rows[-1]==expected[-1] and rows[7:0:-2]==expected[7:0:-2]
    assert list(rows)==expected and groups[-1]==5
    assert len(cache)==4
    with pytest.raises(ValueError,match='checksum'):
        _VerifiedSignalAsset(tmp_path,'example',marker)
