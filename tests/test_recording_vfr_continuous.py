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
    assert all(image.flags.c_contiguous and image.flags.writeable for image in full)
    for start,stop in [(0,4),(9,13),(17,21),(23,24)]:
        actual=replay.indexed_images(start,stop)
        assert len(actual)==stop-start
        for image,expected in zip(actual,full[start:stop],strict=True):
            assert image.flags.c_contiguous and image.flags.writeable
            np.testing.assert_array_equal(image,expected)
    pts=replay.frames[18]['pts']
    replay.frames[18]['pts']=pts+1
    with pytest.raises(ValueError,match='presentation timestamp mismatch'):
        replay.indexed_images(17,21)
    replay.frames[18]['pts']=pts
    replay.frames[17]['decoded_image_sha256']='0'*64
    with pytest.raises(ValueError,match='frame checksum mismatch'):
        replay.indexed_images(17,21)
    with pytest.raises(ValueError,match='frame checksum mismatch'):
        list(replay.observations())

    # A parseable edit must still be rejected by the committed index hash.
    table = pq.read_table(index)
    pq.write_table(table.slice(1), index)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        ReplayEnv(tmp_path, eid)


def test_training_disk_frame_cache_reuses_verified_pixels_after_ram_eviction(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    import pyarrow as pa
    from legamer.capture.session import CaptureSession
    from legamer.dataset.replay import ReplayEnv
    from legamer.dataset.window import LeGamerWindowDataset
    from test_step3 import FakeBackend, FakeClock

    root = tmp_path/'recording'
    database = tmp_path/'blocks.sqlite'
    budget = 64*1024
    clock = FakeClock()
    with CaptureSession(root, 123, backend=FakeBackend(clock), clock=clock) as capture:
        for _ in range(12):
            assert capture.poll()
            clock.t += 50_000_000
        eid = capture.segment.episode_id

    def load(path=None):
        return LeGamerWindowDataset(root, split='train', frame_stack=4, cache_bytes=3*256**2,
                                    frame_disk_cache=path, frame_disk_cache_bytes=budget)

    plain = load()
    requests = (2, 7, 9, 3, 0)
    expected = {i: plain._frame_image_at(eid, i) for i in requests}
    expected_sample = plain[2]
    cold = load(database)
    for i in requests:
        np.testing.assert_array_equal(cold._frame_image_at(eid, i), expected[i])
    assert cold.cache.decoder_opens == 3 and cold.cache.disk_hits > 0
    assert database.stat().st_size <= budget

    with monkeypatch.context() as patch:
        def unexpected_read(*_):
            pytest.fail('warm disk cache opened the video decoder')
        patch.setattr(ReplayEnv, 'indexed_images', unexpected_read)
        warm = load(database)
        for i in requests:
            np.testing.assert_array_equal(warm._frame_image_at(eid, i), expected[i])
        sample = warm[2]
        np.testing.assert_array_equal(sample['images'], expected_sample['images'])
        assert sample['frame_ids'] == expected_sample['frame_ids']
        assert warm.cache.decoder_opens == 0

    # A valid compressed blob containing wrong RGB must be rejected against the frame index.
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('UPDATE rgb_blocks SET payload=?', (pa.Codec('zstd').compress(bytes(4*3*256**2)).to_pybytes(),))
    repaired = load(database)
    np.testing.assert_array_equal(repaired._frame_image_at(eid, 2), expected[2])
    assert repaired.cache.decoder_opens == 1 and repaired.cache.disk_hits == 0
    assert database.stat().st_size <= budget

    source = root/'videos'/'screen'/f'{eid}.mp4'
    with source.open('ab') as output:
        output.write(b'corrupt')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        load(database)


def test_indexed_training_reuses_resized_rgb_after_reopening_cache(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.capture.session import CaptureSession
    from legamer.dataset import window
    from legamer.dataset.replay import ReplayEnv
    from test_step3 import FakeBackend, FakeClock

    root = tmp_path/'recording'
    database = tmp_path/'rgb.sqlite'
    budget = 256 * 1024
    clock = FakeClock()
    with CaptureSession(root, 123, backend=FakeBackend(clock), clock=clock) as capture:
        for _ in range(12):
            assert capture.poll()
            clock.t += 50_000_000
        eid = capture.segment.episode_id

    def load(path=None):
        return window.LeGamerWindowDataset(
            root, split='train', frame_stack=4, frame_size=(128, 128), cache_bytes=1,
            frame_disk_cache=path, frame_disk_cache_bytes=budget,
        )

    indices = [0, 1, 2, 5]
    expected = load().load_chunk(indices)

    def matches(samples):
        for sample, baseline in zip(samples, expected, strict=True):
            np.testing.assert_array_equal(sample['images'], baseline['images'])
            assert sample['frame_ids'] == baseline['frame_ids']
            assert sample['target_steps'] == baseline['target_steps']

    matches(load(database).load_chunk(indices))
    with monkeypatch.context() as patch:
        original = window.resize_frame

        def reject_resize(image, size):
            assert image.shape[1:] == size
            return original(image, size)

        def reject_decoder(*args):
            pytest.fail('resized RGB cache hit opened the video decoder')

        patch.setattr(window, 'resize_frame', reject_resize)
        patch.setattr(ReplayEnv, 'indexed_images', reject_decoder)
        warm = load(database)
        matches(warm.load_chunk(indices))
        assert warm.cache.decoder_opens == 0 and warm.cache.disk_hits > 0

    frame_id = expected[0]['frame_ids'][0]
    frame_index = warm._frame_id_index(eid)[frame_id]
    key = warm.frame_disk_cache.resized_key(warm.episodes[eid]['replay'], frame_index, (128, 128))
    with closing(sqlite3.connect(database)) as sql, sql:
        assert sql.execute('UPDATE rgb_blocks SET payload=? WHERE key=?', (b'damaged', key)).rowcount == 1
    repaired = load(database)
    matches(repaired.load_chunk(indices))
    assert repaired.frame_disk_cache._read(key) != b'damaged'
    assert database.stat().st_size <= budget


def test_training_stack_plans_reuse_recent_episodes_and_evict_under_each_cap(tmp_path, monkeypatch):
    from legamer.capture.session import CaptureSession
    from legamer.dataset import window
    from test_step3 import FakeBackend, FakeClock

    root = tmp_path/'recording'
    episode_ids = []
    for episode_number in range(3):
        clock = FakeClock()
        with CaptureSession(root, 123, backend=FakeBackend(clock), clock=clock) as capture:
            for frame in range(9):
                assert capture.poll()
                clock.t += (50 + (episode_number + frame) % 2 * 10) * 1_000_000
            episode_ids.append(capture.segment.episode_id)

    def make_loader():
        return window.LeGamerWindowDataset(root, split='train', frame_stack=4, frame_size=(128, 128))

    baseline = make_loader()
    a, b, c = episode_ids
    rng = np.random.default_rng(32)
    available = {eid: [] for eid in episode_ids}
    for index, (eid, _) in enumerate(baseline.index):
        available[eid].append(index)
    indices = [int(rng.choice(available[eid])) for eid in (a, b, a, c, a, b)]
    expected = [baseline.load_chunk([i])[0] for i in indices]
    monkeypatch.setattr(window, 'MIN_STACK_ROWS', 1)
    imported = window.TrainingStackPlan
    reads = []

    def tracked(*args, **kwargs):
        reads.append(args[1].episode_id)
        return imported(*args, **kwargs)

    monkeypatch.setattr(window, 'TrainingStackPlan', tracked)

    def verify(loader):
        for i, original in zip(indices, expected, strict=True):
            sample = loader.load_chunk([i])[0]
            assert sample.keys() == original.keys()
            for key, value in sample.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(value, original[key])
                else:
                    assert value == original[key], key

    warm = make_loader()
    verify(warm)
    assert reads == [a, b, c]
    assert tuple(warm._stack_plans) == (c, a, b)
    sizes = {eid: plan.data.size for eid, plan in warm._stack_plans.items()}
    assert warm._stack_plan_bytes == sum(sizes.values())

    reads.clear()
    with monkeypatch.context() as patch:
        patch.setattr(window, '_STACK_PLAN_CACHE_ENTRIES', 2)
        verify(make_loader())
    assert reads == [a, b, c, b]

    reads.clear()
    cap = max(sizes.values())
    monkeypatch.setattr(window, '_STACK_PLAN_CACHE_BYTES', cap)
    bounded = make_loader()
    verify(bounded)
    assert reads == [a, b, a, c, a, b]
    assert tuple(bounded._stack_plans) == (b,) and bounded._stack_plan_bytes == sizes[b] <= cap


def test_training_stack_plan_preserves_pixels_padding_and_sample_metadata(tmp_path, monkeypatch):
    from legamer.capture.session import CaptureSession
    from legamer.dataset import window
    from legamer.dataset import frame_stack_cache
    from test_step3 import FakeBackend, FakeClock

    root = tmp_path/'recording'
    clock = FakeClock()
    with CaptureSession(root, 123, backend=FakeBackend(clock), clock=clock) as capture:
        for i in range(16):
            assert capture.poll()
            clock.t += (45 + i % 3 * 15) * 1_000_000
        eid = capture.segment.episode_id

    def loader():
        return window.LeGamerWindowDataset(root, split='train', frame_stack=4, frame_size=(128, 128))

    dataset = loader()
    indices = [len(dataset) - 1, 0, 3, 1, 3]
    reference = dataset.load_chunk(indices)
    monkeypatch.setattr(window, 'MIN_STACK_ROWS', 1)
    cache = root/'.replay-frame-cache'/f'{eid}.training-stack.arrow'

    def matches(rows):
        for actual, expected in zip(rows, reference, strict=True):
            assert actual.keys() == expected.keys()
            for key in actual:
                if isinstance(actual[key], np.ndarray):
                    np.testing.assert_array_equal(actual[key], expected[key])
                else:
                    assert actual[key] == expected[key], key

    matches(loader().load_chunk(indices))
    assert cache.is_file()
    with monkeypatch.context() as patch:
        def unexpected_selection(*args, **kwargs):
            pytest.fail('reopened loader recomputed its stack selection')

        patch.setattr(window, 'select_frame_stack', unexpected_selection)
        patch.setattr(frame_stack_cache.frame_stack, 'select_frame_stack', unexpected_selection)
        matches(loader().load_chunk(indices))

    cache.write_bytes(b'corrupt')
    matches(loader().load_chunk(indices))
    assert cache.stat().st_size > 7

    index = dataset.episodes[eid]['frame_index']
    replay = dataset.episodes[eid]['replay']
    plan = frame_stack_cache.TrainingStackPlan(
        root, index, replay.frames.table, sources=('publication-test',),
        count=len(index.rows), origin=replay.meta.start_ns, publications=True, latest_tail=True,
    )
    for position, timestamp in enumerate(index.times):
        stamp = int(timestamp)
        expected = window.select_frame_stack(index, stamp, latest_tail=True)
        actual = plan.select(position, stamp)
        assert actual[1:] == expected[1:]
        assert tuple(row.frame_id for row in actual[0]) == tuple(row.frame_id for row in expected[0])


def test_sequential_resized_cache_requires_current_full_decode_receipt(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset import EpisodeRecorder, window
    from legamer.dataset.replay import ReplayEnv
    from legamer.envs.synthetic_ui import OracleRelativePolicy, SyntheticUIEnv

    root = tmp_path/'sequential'
    path = tmp_path/'rgb.sqlite'
    env = SyntheticUIEnv()
    env.reset(101, 'train', 'drag')
    with EpisodeRecorder(root, env) as recorder:
        OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=recorder.record_events)
        eid = recorder.finalize()

    def load(db=None):
        return window.LeGamerWindowDataset(root, split='train', frame_stack=4, frame_size=(128, 128),
                                           cache_bytes=1, frame_disk_cache=db, frame_disk_cache_bytes=4*1024**2)

    baseline = load()
    indices = [0, len(baseline)-1, 0]
    expected = baseline.load_chunk(indices)

    def matches(samples):
        for sample, reference in zip(samples, expected, strict=True):
            np.testing.assert_array_equal(sample['images'], reference['images'])
            np.testing.assert_array_equal(sample['action_loss_mask'], reference['action_loss_mask'])
            assert sample['frame_ids'] == reference['frame_ids']
            assert sample['target_steps'] == reference['target_steps']

    cold = load(path)
    matches(cold.load_chunk(indices))
    assert cold.cache.decoder_opens == 1
    replay = cold.episodes[eid]['replay']
    disk = cold.frame_disk_cache
    receipt = disk.sequence_key(replay)
    resized_key = disk.resized_key(replay, 0, (128, 128), sequence=receipt)
    assert disk.sequence_verified(receipt) and disk._read(resized_key) is not None

    def no_decode(*args):
        pytest.fail('warm resized CFR batch opened decoder')

    original = window.resize_frame

    def no_resize(image, size):
        assert image.shape[1:] == size
        return original(image, size)

    with monkeypatch.context() as patch:
        patch.setattr(ReplayEnv, 'observations', no_decode)
        patch.setattr(window, 'resize_frame', no_resize)
        matches(load(path).load_chunk(indices))

    with closing(sqlite3.connect(path)) as db, db:
        db.execute('DELETE FROM rgb_blocks WHERE key=?', (receipt,))
    original_observations = ReplayEnv.observations

    def interrupted(replay):
        with closing(original_observations(replay)) as stream:
            yield next(stream)
            raise ValueError('interrupted CFR decode')

    with monkeypatch.context() as patch:
        patch.setattr(ReplayEnv, 'observations', interrupted)
        with pytest.raises(ValueError, match='interrupted CFR decode'):
            load(path).load_chunk(indices)
    assert not disk.sequence_verified(receipt)
    assert disk._read(resized_key) is not None

    repaired = load(path)
    matches(repaired.load_chunk(indices))
    assert repaired.cache.decoder_opens == 1 and disk.sequence_verified(receipt)
    changed = load(path)
    with monkeypatch.context() as patch:
        patch.setattr(changed.frame_disk_cache, 'sequence_key', lambda replay: b'new decoder identity')
        matches(changed.load_chunk(indices))
    assert changed.cache.decoder_opens == 1


def test_sequential_training_disk_cache_requires_complete_verified_decode(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset import EpisodeRecorder
    from legamer.dataset.replay import ReplayEnv
    from legamer.dataset.window import LeGamerWindowDataset
    from legamer.envs.synthetic_ui import OracleRelativePolicy, SyntheticUIEnv

    root = tmp_path/'sequential'
    db_path = tmp_path/'blocks.sqlite'
    budget = 4*1024**2
    env = SyntheticUIEnv()
    env.reset(101, 'train', 'drag')
    with EpisodeRecorder(root, env) as recorder:
        OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=recorder.record_events)
        eid = recorder.finalize()

    def load(path=None):
        return LeGamerWindowDataset(root, split='train', frame_stack=4, cache_bytes=1,
                                    frame_disk_cache=path, frame_disk_cache_bytes=budget)

    baseline = load()
    indices = [0, len(baseline)-1, 0]
    reference = [baseline[i] for i in indices]
    expected = reference[0]
    replay = baseline.episodes[eid]['replay']
    assert not replay.indexed_video
    original = ReplayEnv.observations

    from legamer.dataset import window

    transform = window.resize_frame
    actual_resizes = []

    def count_resize(image, size):
        if tuple(image.shape[1:]) != tuple(size):
            actual_resizes.append(size)
        return transform(image, size)

    resized = LeGamerWindowDataset(root, split='train', frame_stack=4, frame_size=(128, 128))
    with monkeypatch.context() as guard:
        guard.setattr(window, 'resize_frame', count_resize)
        cold_resized = resized.load_chunk(indices)
        assert actual_resizes
        actual_resizes.clear()
        warm_resized = resized.load_chunk(indices)
        assert not actual_resizes
    assert resized.cache.bytes_used <= resized.cache.budget
    for index, sample, warm in zip(indices, cold_resized, warm_resized, strict=True):
        direct = resized[index]
        np.testing.assert_array_equal(sample['images'], direct['images'])
        np.testing.assert_array_equal(warm['images'], direct['images'])
        assert warm['target_steps'] == direct['target_steps']
    first_id = replay.frames[0]['frame_id']
    np.testing.assert_array_equal(resized.frame_image(eid, first_id), baseline.frame_image(eid, first_id))

    def interrupted(replay):
        with closing(original(replay)) as stream:
            yield next(stream)
            raise ValueError('broken sequential decode')

    with monkeypatch.context() as guard:
        guard.setattr(ReplayEnv, 'observations', interrupted)
        with pytest.raises(ValueError, match='broken sequential decode'):
            load(db_path).load_chunk(indices)
    assert not db_path.exists()

    cold = load(db_path)
    cold_chunk = cold.load_chunk(indices)
    assert cold.cache.decoder_opens == 1
    for sample, direct in zip(cold_chunk, reference, strict=True):
        np.testing.assert_array_equal(sample['images'], direct['images'])
        np.testing.assert_array_equal(sample['action_loss_mask'], direct['action_loss_mask'])
        assert sample['frame_ids'] == direct['frame_ids']
        assert sample['target_steps'] == direct['target_steps']
    disk = cold.frame_disk_cache
    key = disk.sequence_key(replay)
    assert disk.sequence_verified(key) and db_path.stat().st_size <= budget
    from legamer.dataset.decoded_frame_disk_cache import FRAME_BLOCK_SIZE

    positions = cold._frame_id_index(eid)
    expected_keys = {key} | {
        disk._key(replay, (positions[frame_id] // FRAME_BLOCK_SIZE) * FRAME_BLOCK_SIZE)
        for sample in reference for frame_id in sample['frame_ids'] if frame_id is not None
    }
    with closing(sqlite3.connect(db_path)) as db:
        assert {item[0] for item in db.execute('SELECT key FROM rgb_blocks')} == expected_keys

    def unexpected_read(*args):
        pytest.fail('warm sequential frame cache opened decoder')

    connect = sqlite3.connect
    opened, closed, sequence_selects = [], [], []

    class Reader(sqlite3.Connection):
        def close(self):
            super().close()
            closed.append(self)

    def track(path, *args, **kwargs):
        if path == db_path.as_uri()+'?mode=ro':
            db = connect(path, *args, factory=Reader, **kwargs)
            opened.append(db)
            db.set_trace_callback(
                lambda sql: sequence_selects.append(sql)
                if f"x'{key.hex()}'" in sql.lower() else None
            )
            return db
        return connect(path, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(ReplayEnv, 'observations', unexpected_read)
        guard.setattr(sqlite3, 'connect', track)
        warm = load(db_path)
        sample = warm[0]
        np.testing.assert_array_equal(sample['images'], expected['images'])
        np.testing.assert_array_equal(sample['action_loss_mask'], expected['action_loss_mask'])
        assert sample['frame_ids'] == expected['frame_ids']
        assert sample['target_steps'] == expected['target_steps']
        assert warm.cache.decoder_opens == 0 and warm.cache.disk_hits > 0
        assert len(opened) == warm.cache.disk_hits and closed == opened

        opened.clear()
        closed.clear()
        sequence_selects.clear()
        initial_hits = warm.cache.disk_hits
        chunk = warm.load_chunk(indices)
        assert warm.cache.disk_hits - initial_hits > 1 and len(sequence_selects) == 1
        for sample, direct in zip(chunk, reference, strict=True):
            np.testing.assert_array_equal(sample['images'], direct['images'])
            np.testing.assert_array_equal(sample['action_loss_mask'], direct['action_loss_mask'])
            assert sample['frame_ids'] == direct['frame_ids']
            assert sample['target_steps'] == direct['target_steps']
        assert len(opened) == 1 and closed == opened
        assert warm.cache.decoder_opens == 0

        opened.clear()
        closed.clear()
        sequence_selects.clear()
        assemble = warm._sample

        def interrupt_chunk(*args, **kwargs):
            assemble(*args, **kwargs)
            raise RuntimeError('chunk interrupted')

        guard.setattr(warm, '_sample', interrupt_chunk)
        with pytest.raises(RuntimeError, match='chunk interrupted'):
            warm.load_chunk(indices)
        assert len(opened) == 1 and closed == opened
        assert len(sequence_selects) == 1

    for row_key in (key, disk._key(replay, 0)):
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute('UPDATE rgb_blocks SET payload=? WHERE key=?', (b'corrupt', row_key))
        repaired = load(db_path)
        np.testing.assert_array_equal(repaired._frame_image_at(eid, 0), baseline._frame_image_at(eid, 0))
        assert repaired.cache.decoder_opens == 1 and repaired.cache.disk_hits == 0
        assert db_path.stat().st_size <= budget

    with (root/'videos'/'screen'/f'{eid}.mp4').open('ab') as out:
        out.write(b'changed')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        load(db_path)


def test_decoded_frame_disk_cache_evicts_within_page_limit(tmp_path):
    from types import SimpleNamespace
    from legamer.dataset.decoded_frame_disk_cache import DecodedFrameDiskCache
    from legamer.dataset.replay import ReplayEnv

    images = np.random.default_rng(31).integers(0, 256, (12,3,48,48), dtype=np.uint8)
    rows = [dict(frame_width=48, frame_height=48,
                 decoded_image_sha256=hashlib.sha256(image.transpose(1,2,0).tobytes()).hexdigest())
            for image in images]
    replay = SimpleNamespace(episode_id='fixed', frames=rows, _check_image=ReplayEnv._check_image,
                             _asset_checksums={'videos/screen/fixed.mp4':'1'*64,
                                               'frames/screen/fixed.parquet':'2'*64})
    budget = 64*1024
    path = tmp_path/'frames.sqlite'
    cache = DecodedFrameDiskCache(path, budget)
    for start in (0, 4, 8):
        cache.write(replay, start, images[start:start+4])
        actual = cache.read(replay, start, start+4)
        np.testing.assert_array_equal(actual, images[start:start+4])
        assert path.stat().st_size <= budget
    assert cache.read(replay, 0, 4) is None

    from contextlib import closing
    import sqlite3

    batched = DecodedFrameDiskCache(tmp_path/'batch.sqlite', budget)
    with batched.buffered_writes() as enqueue:
        for start in (0, 4, 8):
            batched.write(replay, start, images[start:start+4], enqueue=enqueue)
    with closing(sqlite3.connect(path)) as expected, closing(sqlite3.connect(batched.path)) as actual:
        query = 'SELECT key,payload FROM rgb_blocks ORDER BY rowid'
        assert actual.execute(query).fetchall() == expected.execute(query).fetchall()
    assert batched.path.stat().st_size <= budget


def test_lowered_rgb_cache_budget_reuses_old_rows_without_writes(tmp_path):
    from legamer.dataset.decoded_frame_disk_cache import DecodedFrameDiskCache

    path = tmp_path/'oversized.sqlite'
    original = DecodedFrameDiskCache(path, 256*1024)
    original._write(b'old', b'x'*(96*1024))
    before = path.read_bytes()
    reduced = DecodedFrameDiskCache(path, 64*1024)
    assert reduced.read_only and len(before) > reduced.budget
    assert reduced._read(b'old') == b'x'*(96*1024)
    assert reduced._read(b'new') is None
    with reduced.buffered_writes() as enqueue:
        enqueue(b'new', b'result')
    assert path.read_bytes() == before and reduced._read(b'new') is None


def test_rgb_cache_tracks_legacy_rows_and_fifo_without_rescanning(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset.decoded_frame_disk_cache import DecodedFrameDiskCache

    path = tmp_path/'legacy.sqlite'
    connect = sqlite3.connect
    budget = 64 * 1024
    with closing(connect(path)) as db, db:
        db.execute('PRAGMA application_id=0x4C474652')
        db.execute('CREATE TABLE rgb_blocks (key BLOB UNIQUE, payload BLOB NOT NULL)')
        db.executemany('INSERT INTO rgb_blocks VALUES (?, ?)',
                       [(key, bytes(3800)) for key in (b'a', b'b', b'c')])

    calls = []

    def tracked_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(calls.append)
        return connection

    def check(keys, expected_pages):
        with closing(connect(path)) as db:
            assert db.execute('SELECT key FROM rgb_blocks ORDER BY rowid').fetchall() == [(k,) for k in keys]
            assert db.execute('SELECT used_pages FROM rgb_usage_v1').fetchone() == (expected_pages,)
        assert path.stat().st_size <= budget

    monkeypatch.setattr(sqlite3, 'connect', tracked_connect)
    cache = DecodedFrameDiskCache(path, budget)
    cache._write(b'a', bytes(8100))
    assert sum('SUM(' in sql for sql in calls) == 1
    check((b'b', b'c', b'a'), 7)

    # The supported old write sequence and a damaged block edit still update the counter.
    with closing(connect(path)) as db, db:
        db.execute('UPDATE rgb_blocks SET payload=? WHERE key=?', (bytes(8000), b'b'))
    check((b'b', b'c', b'a'), 8)
    other = DecodedFrameDiskCache(path, budget)
    other._write(b'd', bytes(15000))
    check((b'c', b'a', b'd'), 10)
    cache._write(b'e', bytes(15000))
    check((b'd', b'e'), 10)
    with closing(connect(path)) as db, db:
        db.execute('DELETE FROM rgb_blocks WHERE key=?', (b'd',))
        db.execute('INSERT INTO rgb_blocks VALUES (?, ?)', (b'f', bytes(3800)))
    other._write(b'g', bytes(5000))
    check((b'e', b'f', b'g'), 10)
    assert sum('SUM(' in sql for sql in calls) == 1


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
    from legamer.runtime import voice_capture

    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'unused')
    monkeypatch.setattr(voice_capture, 'PCM_BLOCK_BYTES', 2400)
    samples=np.arange(16001,dtype='<i2')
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
    expected=samples.copy();expected[6400:9600]=0;expected[16000:]=0
    got,rate=sf.read(path,dtype='int16');assert rate==16000 and np.array_equal(got,expected)
    assert info['frames']==len(samples) and info['pcm_sha256']==hashlib.sha256(expected.tobytes()).hexdigest()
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
    masters=list((tmp_path/'audio_sessions').glob('*.flac'));assert len(masters)==1
    aliases=list(tmp_path.rglob('audio_sessions/*.flac'))
    assert len(aliases)==3 and all(path.samefile(masters[0]) for path in aliases)
    assert len(list(tmp_path.rglob('audio/*.micref')))==2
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


@pytest.mark.parametrize('frame_size', [(256, 256), (448, 768)])
def test_temporal_replay_defaults_to_recorded_frame_size(tmp_path, monkeypatch, frame_size):
    from contextlib import closing
    from legamer.capture.session import CaptureSession
    from legamer.dataset.replay import ReplayEnv
    from test_step3 import FakeBackend, FakeClock

    clock = FakeClock()
    backend = FakeBackend(clock)
    height, width = frame_size
    image = np.full((3, height, width), 80, dtype=np.uint8)
    image[:, height // 4:height // 2, width // 4:width // 2] = 160
    monkeypatch.setattr(backend, 'capture_client', lambda state: image)
    with CaptureSession(tmp_path, 123, backend=backend, clock=clock) as capture:
        assert capture.poll()
        eid = capture.segment.episode_id
    replay = ReplayEnv(tmp_path, eid)
    with closing(replay.observations()) as observations:
        decoded = next(observations).image
    with closing(replay.temporal_observations()) as clips:
        clip = next(clips)
    assert clip['images'].shape == (4, 3, height, width)
    np.testing.assert_array_equal(clip['images'][-1], decoded)
    with closing(replay.temporal_observations(frame_size=(192, 320))) as clips:
        explicit = next(clips)
    assert explicit['images'].shape == (4, 3, 192, 320)
