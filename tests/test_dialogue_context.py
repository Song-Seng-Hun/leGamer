"""Recorded video context is causal and excludes evaluator-only fields."""
import base64
import pytest
from test_step12b_lumine2_distill import source as replay_source
from legamer.dataset.dialogue_context import RecordedDialogueContext

def test_real_video_context_only_prior_frames_actions_and_no_outcomes(replay_source):
    from legamer.dataset.replay import ReplayEnv
    env=ReplayEnv(replay_source,'failed');t=env.frames[6]['available_ns']
    context=RecordedDialogueContext(replay_source)('failed',t)
    assert context and all(v<=t for v in context['frame_times'])
    assert all(v['available_ns']<=t for v in context['actions'])
    assert base64.b64decode(context['image_url'].split(',',1)[1]).startswith(b'\x89PNG')
    assert not any(k in context for k in ('outcomes','reward','target','state_json'))
    assert RecordedDialogueContext(replay_source)('failed',env.frames[-1]['available_ns']+2_000_000_000) is None


def test_context_time_window_preserves_ties_event_cap_and_redaction(tmp_path):
    from types import MethodType, SimpleNamespace
    from legamer.dataset.replay import ReplayEnv
    import hashlib
    import io
    import numpy as np
    from PIL import Image

    tick = 4_000_000_000
    first = tick - 2_000_000_000
    earlier = tick - 500_000_000
    earlier_tie = [first - 1, first, earlier, earlier, tick, tick + 1]
    frames = [dict(available_ns=t, capture_ns=t, video_index=i)
              for i, t in enumerate(earlier_tie)]
    raw = [
        SimpleNamespace(available_ns=t, occurred_ns=t, kind='text' if i == 130 else 'key',
                        channel=i, value=f'event-{i}')
        for i, t in enumerate([first - 1, first] + [tick] * 130 + [tick + 1])
    ]
    images = [np.full((3, 4, 4), i, dtype=np.uint8) for i in range(len(frames))]
    context = RecordedDialogueContext(tmp_path)
    context.sources['e'] = SimpleNamespace(
        frames=frames, raw=raw, indexed_video=False,
        observations=lambda: (SimpleNamespace(image=image) for image in images),
    ), None, None
    source = context.sources['e'][0]
    source._input_events = lambda: raw
    source._input_events_between = MethodType(ReplayEnv._input_events_between, source)
    result = context('e', tick)
    assert result['frame_times'] == [earlier, tick]
    expected = Image.new('RGB', (8, 4))
    expected.paste((3, 3, 3), (0, 0, 4, 4))
    expected.paste((4, 4, 4), (4, 0, 8, 4))
    buffer = io.BytesIO()
    expected.save(buffer, format='PNG')
    assert result['image_sha256'] == hashlib.sha256(buffer.getvalue()).hexdigest()
    assert result['action_events_total'] == 131 and result['actions_truncated']
    assert result['actions'] == [
        dict(available_ns=tick, kind=e.kind, channel=e.channel,
             value=None if e.kind == 'text' else e.value)
        for e in raw[4:132]
    ]
    edge = context('e', first)
    assert edge['action_events_total'] == 2 and not edge['actions_truncated']
    assert context('e', tick + 1_000_000_002) is None


def test_vfr_context_matches_sequential_and_keeps_frame_verification(tmp_path, monkeypatch):
    import pytest
    from legamer.capture.session import CaptureSession
    from legamer.dataset.replay import ReplayEnv
    from test_step3 import FakeBackend, FakeClock, FakeObserver

    clock = FakeClock()

    class MovingBackend(FakeBackend):
        def capture_client(self, state):
            image = super().capture_client(state)
            image[:, :16, :16] = self.captures * 8
            return image

    with CaptureSession(tmp_path, 123, backend=MovingBackend(clock), clock=clock,
                        observer=FakeObserver()) as capture:
        for i in range(24):
            clock.t += 40_000_000 + (i % 3) * 13_000_000
            assert capture.poll()
        eid = capture.segment.episode_id

    sequential = RecordedDialogueContext(tmp_path)
    replay = ReplayEnv(tmp_path, eid)
    assert replay.indexed_video
    sequential.sources[eid] = replay, None, None
    ticks = [replay.frames[i]['available_ns'] for i in (0, 21, 22, 23, 23, 22)]
    with monkeypatch.context() as patch:
        patch.setattr(replay, 'indexed_video', False)
        expected = [sequential(eid, tick) for tick in ticks]
    assert [len(row['frame_times']) for row in expected] == [1, 2, 2, 2, 2, 2]

    context = RecordedDialogueContext(tmp_path)
    assert context(eid, ticks[0]) == expected[0]
    replay, path, _ = context.sources[eid]
    assert expected[-1]['actions']

    calls = []
    iter_indexed_images = replay.iter_indexed_images

    def tracked_range(start, stop):
        calls.append((start, stop))
        return iter_indexed_images(start, stop)

    def reject_sequential():
        pytest.fail('indexed context must not start the sequential decoder')

    monkeypatch.setattr(replay, 'iter_indexed_images', tracked_range)
    monkeypatch.setattr(replay, 'observations', reject_sequential)
    assert [context(eid, tick) for tick in ticks[1:]] == expected[1:]
    first_start = calls[0][0]
    assert 0 < first_start < 21
    assert calls == [(first_start, 22), (22, 23), (23, 24),
                     (first_start + 1, first_start + 2)]

    # An intermediate frame still participates in integrity checks on a hit.
    intermediate = 20
    checksum = replay.frames[intermediate]['decoded_image_sha256']
    replay.frames[intermediate]['decoded_image_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='decoded frame checksum mismatch'):
        context(eid, ticks[-1])
    replay.frames[intermediate]['decoded_image_sha256'] = checksum

    # Physical asset replacement cannot reuse pixels from the original video.
    with path.open('ab') as video:
        video.write(b'corruption')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        context(eid, ticks[-1])

def test_private_scene_image_cache_reuses_pixels_but_selects_current_actions(replay_source, tmp_path, monkeypatch):
    from contextlib import closing
    import os
    import sqlite3
    from legamer.dataset import replay as replay_module
    from legamer.dataset.replay import ReplayEnv
    from legamer.tools import stt_model_hash

    database = tmp_path/'scene-images.sqlite'
    eid = 'failed'
    env = ReplayEnv(replay_source, eid)
    tick = env.frames[6]['available_ns']
    uncached = RecordedDialogueContext(replay_source)
    expected = [uncached(eid, time) for time in (tick, tick+1)]
    cold = RecordedDialogueContext(replay_source, scene_image_cache=database)
    assert cold(eid, tick) == expected[0] and database.is_file()
    assert expected[1]['frame_times'] == expected[0]['frame_times']
    index = replay_source/'meta/.training-video-hashes-v1.sqlite3'
    video = replay_source/'videos/screen'/f'{eid}.mp4'
    assert not index.exists()
    ReplayEnv(replay_source, eid, _reuse_video_digest=True)
    use_cache = stt_model_hash._on_local_ntfs(video)
    index_before = index.read_bytes() if use_cache else None
    reads = []

    def track(function):
        def measured(path):
            if path == video:
                reads.append(path)
            return function(path)
        return measured

    monkeypatch.setattr(replay_module, 'digest', track(replay_module.digest))
    monkeypatch.setattr(stt_model_hash, 'file_sha256', track(stt_model_hash.file_sha256))
    connect = sqlite3.connect
    readers = []

    def track_reader(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if path == database.as_uri()+'?mode=ro':
            readers.append(db)
        return db

    with monkeypatch.context() as patch:
        def no_decode(*args):
            pytest.fail('a warm scene image cache must not start a decoder')

        patch.setattr(ReplayEnv, 'observations', no_decode)
        patch.setattr(ReplayEnv, 'iter_indexed_images', no_decode)
        warm = RecordedDialogueContext(replay_source, scene_image_cache=database)
        assert [warm(eid, time) for time in (tick, tick+1)] == expected
        if use_cache:
            assert reads == [] and index.read_bytes() == index_before
        patch.setattr(sqlite3, 'connect', track_reader)
        with pytest.raises(RuntimeError, match='interrupted'):
            with warm.read_session() as context:
                assert [context(eid, time) for time in (tick, tick+1)] == expected
                assert len(readers) == 1
                raise RuntimeError('interrupted')
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            readers[0].execute('SELECT 1')

    with closing(sqlite3.connect(database)) as db, db:
        db.execute('UPDATE scene_images_v1 SET png=?', (b'bad',))
    assert RecordedDialogueContext(replay_source, scene_image_cache=database)(eid, tick) == expected[0]

    before = video.stat()
    with video.open('r+b') as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first[0] ^ 1]))
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (video.stat().st_size, video.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    reads.clear()
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        warm(eid, tick)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        RecordedDialogueContext(replay_source, scene_image_cache=database)(eid, tick)
    assert reads == [video]
    if use_cache:
        assert index.read_bytes() == index_before


def test_augmentation_shares_scene_png_reader_and_keeps_teacher_inputs(replay_source, tmp_path, monkeypatch):
    import sqlite3
    from legamer.dataset import dialogue_augmentation
    from legamer.dataset.replay import ReplayEnv
    from test_dialogue_augmentation import Fake, profiles

    eid = 'failed'
    frames = ReplayEnv(replay_source, eid).frames
    ticks = [frames[i]['available_ns'] for i in (5, 6)]
    planned = {'jobs': [dict(id=f'fill-{i}', kind='fill', pieces=[{'episode_id':eid}], start_ns=at,
                            end_ns=at+4_000_000_000, past_dialogue=[])
                        for i, at in enumerate(ticks)]}
    monkeypatch.setattr(dialogue_augmentation, 'plan_augmentation', lambda *args, **kwargs: planned)
    cfg = profiles(tmp_path)
    db_path = tmp_path/'scene.sqlite'

    class Recorder(Fake):
        def __init__(self):
            super().__init__()
            self.messages = []

        def request(self, messages, **kwargs):
            self.messages.append(messages)
            return super().request(messages, **kwargs)

    def run(name, provider):
        teacher = Recorder()
        state = dialogue_augmentation.run_augmentation(replay_source, tmp_path/name, cfg, teacher,
                                                       model='fake', terms_ref='fixture', max_requests=4,
                                                       context_provider=provider, images=True)
        assert state['status'] == 'complete' and len(teacher.messages) == 2
        return state['rows'], teacher.messages

    expected = run('reference', RecordedDialogueContext(replay_source))
    connect = sqlite3.connect
    readers = []
    writers = []

    def track(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if path == db_path.as_uri()+'?mode=ro':
            readers.append(db)
        if path == db_path:
            writers.append(db)
        return db

    monkeypatch.setattr(sqlite3, 'connect', track)
    assert run('seed', RecordedDialogueContext(replay_source, scene_image_cache=db_path)) == expected
    assert len(writers) == 1 and not readers
    assert run('warm', RecordedDialogueContext(replay_source, scene_image_cache=db_path)) == expected
    assert len(writers) == 1
    assert len(readers) == 1
    for db in (readers[0], writers[0]):
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            db.execute('SELECT 1')


def test_scene_png_batch_respects_byte_limit_and_flushes_on_exit(replay_source, tmp_path, monkeypatch):
    from legamer.dataset import dialogue_context as module
    from legamer.dataset.replay import ReplayEnv

    eid = 'failed'
    env = ReplayEnv(replay_source, eid)
    ticks = [env.frames[i]['available_ns'] for i in (5, 6)]
    reference = RecordedDialogueContext(replay_source)
    expected = [reference(eid, tick) for tick in ticks]
    sizes = [len(base64.b64decode(ctx['image_url'].split(',', 1)[1])) for ctx in expected]
    limit = sum(sizes) - 1
    assert max(sizes) <= limit
    monkeypatch.setattr(module, '_SCENE_WRITE_BATCH_BYTES', limit)
    batch_sizes = []
    write_rows = module._write_scene_rows

    def track(cache, rows):
        rows = list(rows)
        batch_sizes.append(sum(len(png) for _, png, _ in rows))
        write_rows(cache, rows)

    def no_compose(*args):
        pytest.fail('cached PNG was composed again')

    monkeypatch.setattr(module, '_write_scene_rows', track)
    database = tmp_path/'bounded.sqlite'
    context = RecordedDialogueContext(replay_source, scene_image_cache=database)
    with pytest.raises(RuntimeError, match='interrupted'):
        with context.read_session() as scene:
            assert scene(eid, ticks[0]) == expected[0]
            with monkeypatch.context() as scope:
                scope.setattr(context, '_compose_png', no_compose)
                assert scene(eid, ticks[0]) == expected[0]
            assert not database.exists()
            assert scene(eid, ticks[1]) == expected[1]
            assert batch_sizes == sizes[:1]
            raise RuntimeError('interrupted')
    assert batch_sizes == sizes
    monkeypatch.setattr(context, '_compose_png', no_compose)
    assert [context(eid, tick) for tick in ticks] == expected


def test_dialogue_source_cache_evicts_and_reverifies_assets(tmp_path):
    import pytest
    from legamer.capture.session import CaptureSession
    from test_step3 import FakeBackend, FakeClock, FakeObserver

    episode_ids=[]
    for _ in range(3):
        clock=FakeClock()
        with CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock,observer=FakeObserver()) as capture:
            for _ in range(3):
                clock.t+=50_000_000
                assert capture.poll()
            episode_ids.append((capture.segment.episode_id,clock.t))

    first, second, third=episode_ids
    context=RecordedDialogueContext(tmp_path)
    expected=context(*first)
    assert expected is not None
    first_replay=context.sources[first[0]][0]
    context(*second)
    assert context(*first)==expected
    context(*third)
    assert tuple(context.sources)==(first[0],third[0])
    assert context.sources[first[0]][0] is first_replay

    context(*second)
    assert first[0] not in context.sources
    assert context(*first)==expected
    assert context.sources[first[0]][0] is not first_replay
    context(*third)
    context(*second)
    assert first[0] not in context.sources
    raw_events=tmp_path/'raw'/'events'/f'{first[0]}.jsonl'
    with raw_events.open('ab') as stream:
        stream.write(b'corruption')
    with pytest.raises(ValueError,match='asset checksum/path mismatch'):
        context(*first)
    assert first[0] not in context.sources


@pytest.mark.parametrize('indexed', [False, True])
def test_dialogue_reuses_training_rgb_on_a_scene_png_miss(replay_source, tmp_path, monkeypatch, indexed):
    from contextlib import closing
    from itertools import islice
    import sqlite3
    from legamer.capture.session import CaptureSession
    from legamer.dataset.decoded_frame_disk_cache import DecodedFrameDiskCache, FRAME_BLOCK_SIZE
    from legamer.dataset.replay import ReplayEnv
    from test_step3 import FakeBackend, FakeClock

    if indexed:
        root = tmp_path/'capture'
        clock = FakeClock()
        with CaptureSession(root, 123, backend=FakeBackend(clock), clock=clock) as capture:
            for _ in range(24):
                clock.t += 50_000_000
                assert capture.poll()
            eid = capture.segment.episode_id
    else:
        root, eid = replay_source, 'failed'
    replay = ReplayEnv(root, eid)
    assert replay.indexed_video == indexed
    tick = replay.frames[min(18, len(replay.frames)-1)]['available_ns']
    expected = RecordedDialogueContext(root)(eid, tick)
    database = tmp_path/'training.sqlite'
    writer = DecodedFrameDiskCache(database)
    with writer.buffered_writes() as put, closing(replay.observations()) as frames:
        for start in range(0, len(replay.frames), FRAME_BLOCK_SIZE):
            take = min(FRAME_BLOCK_SIZE, len(replay.frames)-start)
            block = [obs.image for obs in islice(frames, take)]
            assert len(block) == take
            writer.write(replay, start, block, enqueue=put)
        assert next(frames, None) is None
        writer.mark_sequence_verified(writer.sequence_key(replay), enqueue=put)

    before = database.read_bytes()
    scene = tmp_path/'scene.sqlite'
    with monkeypatch.context() as scope:
        def reject_decode(*args):
            pytest.fail('verified RGB hit must not start a decoder')
        scope.setattr(ReplayEnv, 'observations', reject_decode)
        scope.setattr(ReplayEnv, 'iter_indexed_images', reject_decode)
        reader = RecordedDialogueContext(root, frame_disk_cache=database, scene_image_cache=scene)
        assert reader(eid, tick) == expected
    assert scene.is_file() and database.read_bytes() == before
    assert all(at <= tick for at in expected['frame_times'])

    with pytest.raises(ValueError, match='distinct'):
        RecordedDialogueContext(root, scene_image_cache=database, frame_disk_cache=database)

    # No scene receipt here. Invalid RGB bytes, or a missing CFR receipt,
    # must continue through the verified source decoder.
    first = next(i for i, row in enumerate(replay.frames)
                 if row['available_ns'] == expected['frame_times'][0])
    key = (writer._key(replay, first // FRAME_BLOCK_SIZE * FRAME_BLOCK_SIZE)
           if indexed else writer.sequence_key(replay))
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('UPDATE rgb_blocks SET payload=? WHERE key=?', (b'corrupt', key))
    fallback = RecordedDialogueContext(root, frame_disk_cache=database)
    assert fallback(eid, tick) == expected

    video = root/'videos/screen'/f'{eid}.mp4'
    with video.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        fallback(eid, tick)
