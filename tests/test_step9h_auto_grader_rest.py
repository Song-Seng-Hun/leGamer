"""ROI/backend contracts and real CPU collect-score-update. Never downloads models."""
from pathlib import Path
import sys,subprocess,json,types
import numpy as np
import pytest
from legamer.runtime.roi_detector import RoiBox,RoiTemplate,RoiStateDetector,extract_roi_patch,roi_similarity,save_roi_templates,load_roi_templates
from legamer.adapters.auto_grader import GradeRule,grade_episode_offline
from legamer.dataset.feedback import read_episode_feedback


def test_imports_roi_background_flat_debounce_and_pack(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.runtime.roi_detector,legamer.adapters.auto_grader,legamer.adapters.rest;assert 'torch' not in sys.modules and 'PyQt5' not in sys.modules and 'PySide6' not in sys.modules and 'transformers' not in sys.modules"
    p=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True);assert p.returncode==0,p.stderr
    box=RoiBox(.25,.25,.75,.75);frame=np.zeros((3,64,64),np.uint8);frame[:,16:48,16:48]=255
    template=RoiTemplate('win',box,extract_roi_patch(frame,box),threshold=.99)
    detector=RoiStateDetector([template],min_consecutive=2)
    assert detector.update(frame,0) is None
    changed=np.full_like(frame,100);changed[:,16:48,16:48]=255
    assert detector.update(changed,1).name=='win' and detector.update(frame,2) is None
    black=np.zeros_like(frame);assert detector.update(black,3) is None and detector.update(black,4) is None
    assert detector.update(frame,5) is None and detector.update(frame,6).name=='win'
    assert roi_similarity(np.zeros((32,32)),np.zeros((32,32)))==1 and roi_similarity(np.ones((32,32)),np.zeros((32,32)))==0
    # Compare cached/NCC refactor against the original uncached formula.
    rng=np.random.default_rng(88)
    for _ in range(20):
        a=rng.random((32,32),dtype=np.float32);b=rng.random((32,32),dtype=np.float32)
        aa=a-a.mean();bb=b-b.mean();den=float(np.sqrt(np.sum(aa*aa)*np.sum(bb*bb)))
        expected=.7*float(1-np.abs(a-b).mean())+.3*(float(np.sum(aa*bb)/den)+1)/2
        assert np.isclose(roi_similarity(a,b),expected,rtol=0,atol=1e-6)
    pack=tmp_path/'roi.json';save_roi_templates(pack,[template]);loaded=load_roi_templates(pack);assert loaded[0].roi==box and np.array_equal(loaded[0].patch_gray,template.patch_gray)
    with pytest.raises(ValueError):RoiBox(1,0,.5,1)
    with pytest.raises(ValueError):detector.update(frame,0)


def test_roi_shares_frame_work_by_box_and_sample_shape(monkeypatch):
    from legamer.runtime import roi_detector

    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (3, 64, 64), dtype=np.uint8)
    box = RoiBox(0, 0, .5, .5)
    other_box = RoiBox(.5, .5, 1, 1)
    patch = extract_roi_patch(frame, box, (16, 16))
    templates = [
        RoiTemplate('first', box, patch),
        RoiTemplate('tie', box, patch),
        RoiTemplate('flat', box, np.zeros_like(patch)),
        RoiTemplate('large', box, extract_roi_patch(frame, box)),
        RoiTemplate('other', other_box, extract_roi_patch(frame, other_box)),
    ]
    detector = RoiStateDetector(templates, min_consecutive=2)
    regions = []
    original_extract = roi_detector._extract

    def count_extract(image, indices):
        regions.append(indices)
        return original_extract(image, indices)

    monkeypatch.setattr(roi_detector, '_extract', count_extract)
    assert detector.update(frame, 10) is None
    match = detector.update(frame, 20)
    assert match.name == 'first' and match.timestamp_ns == 20
    assert match.similarity == roi_similarity(patch, patch)
    assert len(regions) == 6
    assert all(a is b for a, b in zip(regions[:3], regions[3:], strict=True))

    detector.reset()
    resized = frame.repeat(2, axis=1).repeat(2, axis=2)
    assert detector.update(resized, 30) is None
    match = detector.update(resized, 40)
    assert match.name == 'first' and match.timestamp_ns == 40
    assert match.similarity == roi_similarity(patch, patch)
    assert len(regions) == 12
    assert all(a is not b for a, b in zip(regions[:3], regions[6:9], strict=True))


class StubEmbedder:
    def __init__(self):self.closed=False
    def embed_images(self,frames):return np.tile([1.,0.],(len(frames),1))
    def embed_texts(self,texts):return np.tile([1.,0.],(len(texts),1))
    def close(self):self.closed=True


def test_roi_and_stub_embedding_feedback_cooldown_originals(tmp_path, monkeypatch):
    from legamer.adapters import auto_grader
    from test_step9f_quality_feedback import record,originals
    from legamer.dataset.replay import ReplayEnv
    root=tmp_path/'data';eid=record(root);before=originals(root);embedder=StubEmbedder()
    rules=[GradeRule('win',prompts=('victory',),threshold=.9,reward=1,outcome='win',cooldown_ms=100000)]

    class NoMatch(StubEmbedder):
        def embed_images(self, frames):
            return np.tile([0., 1.], (len(frames), 1))

    sidecar = root / 'feedback' / f'{eid}.parquet'
    assert grade_episode_offline(root, eid, rules, embedder=NoMatch(), sample_stride=1)['added_events'] == 0
    assert sidecar.is_file() and read_episode_feedback(root, eid) == []
    with monkeypatch.context() as warm:
        def reject_empty_rewrite(*args):
            pytest.fail('unchanged empty feedback was rewritten')

        warm.setattr(auto_grader, 'write_episode_feedback', reject_empty_rewrite)
        assert grade_episode_offline(root, eid, rules, embedder=NoMatch(), sample_stride=1)['added_events'] == 0

    report=grade_episode_offline(root,eid,rules,embedder=embedder,sample_stride=1)
    assert report['matched_events']==1 and report['positive']==1 and originals(root)==before
    assert read_episode_feedback(root,eid)[0]['event_tag']=='episode_summary'
    again=grade_episode_offline(root,eid,rules,embedder=embedder,sample_stride=1);assert again['added_events']==0 and len(read_episode_feedback(root,eid))==1
    replay=ReplayEnv(root,eid);frame=next(replay.observations()).image;box=RoiBox(.8,.8,1,1)
    detector=RoiStateDetector([RoiTemplate('bad',box,extract_roi_patch(frame,box),threshold=.99)],min_consecutive=2)
    report=grade_episode_offline(root,eid,[GradeRule('bad',reward=-2.,window_ms=4000)],roi_detector=detector,sample_stride=1)
    assert report['negative']>=1 and originals(root)==before and ReplayEnv(root,eid).validate()['frames_valid']
    assert {r['reward'] for r in read_episode_feedback(root,eid)}=={-2.}
    report=grade_episode_offline(root,eid,rules,embedder=NoMatch(),sample_stride=1)
    assert report['matched_events']==0 and read_episode_feedback(root,eid)==[]


def test_grade_frame_cache_reuses_verified_vectors_and_rejects_changed_media(tmp_path, monkeypatch):
    import os
    from legamer.adapters import auto_grader
    from test_step9f_quality_feedback import record
    from legamer.dataset.replay import ReplayEnv
    from legamer.dataset.window import LeGamerWindowDataset
    from legamer.tools import stt_model_hash

    class CountingEmbedder(StubEmbedder):
        image_cache_identity = 'model-v1'

        def __init__(self):
            self.image_calls = 0

        def embed_images(self, frames):
            self.image_calls += 1
            return super().embed_images(frames)

    eid = record(tmp_path)
    video = tmp_path/'videos'/'screen'/f'{eid}.mp4'
    reads = []
    direct = stt_model_hash.file_sha256
    uses_cache = stt_model_hash._on_local_ntfs(video.resolve())

    def track_video_hash(path):
        if path == video.resolve():
            reads.append(path)
        return direct(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', track_video_hash)
    assert LeGamerWindowDataset(tmp_path, split='train').episode_ids == [eid]
    assert reads == [video.resolve()]
    embedder = CountingEmbedder()
    rules = [GradeRule('win', prompts=('victory',), threshold=.9, reward=1., cooldown_ms=100_000)]
    cold = grade_episode_offline(tmp_path, eid, rules, embedder=embedder, sample_stride=1)
    assert embedder.image_calls and cold['matched_events'] == 1
    assert len(reads) == (1 if uses_cache else 2)
    feedback = read_episode_feedback(tmp_path, eid)
    with monkeypatch.context() as patch:
        def unexpected_decode(self):
            pytest.fail('warm cache decoded the video')

        patch.setattr(ReplayEnv, 'observations', unexpected_decode)
        warm_model = CountingEmbedder()
        sidecar = tmp_path / 'feedback' / f'{eid}.parquet'
        before_bytes = sidecar.read_bytes()
        with monkeypatch.context() as warm_hit:
            def reject_feedback_rewrite(*args):
                pytest.fail('unchanged feedback was rewritten')

            warm_hit.setattr(auto_grader, 'write_episode_feedback', reject_feedback_rewrite)
            warm = grade_episode_offline(tmp_path, eid, rules, embedder=warm_model, sample_stride=1)
        assert warm['matched_events'] == cold['matched_events'] and warm['added_events'] == 0
        assert read_episode_feedback(tmp_path, eid) == feedback
        assert sidecar.read_bytes() == before_bytes
        revised_rules = [GradeRule('win', prompts=('victory',), threshold=.9, reward=2., cooldown_ms=100_000)]
        assert grade_episode_offline(tmp_path, eid, revised_rules, embedder=warm_model,
                                     sample_stride=1)['added_events'] == 1
        assert warm_model.image_calls == 0

    changed_model = CountingEmbedder()
    changed_model.image_cache_identity = 'model-v2'
    grade_episode_offline(tmp_path, eid, rules, embedder=changed_model, sample_stride=1)
    assert changed_model.image_calls
    from legamer.adapters.grade_embedding_cache import _grade_input_key
    key = _grade_input_key(ReplayEnv(tmp_path, eid), 'legamer-grade-vectors-v1', 'model-v2', 1, 1)
    cache_path, = (path for path in (tmp_path/'.grade-embeddings').glob(f'{eid}*.bin')
                   if path.read_bytes()[:32] == key)
    cache_path.write_bytes(b'corrupt')
    repaired = CountingEmbedder()
    repaired.image_cache_identity = 'model-v2'
    grade_episode_offline(tmp_path, eid, rules, embedder=repaired, sample_stride=1)
    assert repaired.image_calls

    before = video.stat()
    with video.open('r+b') as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first[0] ^ 1]))
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = video.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    reads.clear()
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        grade_episode_offline(tmp_path, eid, rules, embedder=repaired, sample_stride=1)
    assert reads == [video.resolve()]


def test_grade_match_cache_keeps_live_manual_feedback(tmp_path, monkeypatch):
    from dataclasses import replace
    from legamer.adapters import auto_grader, grade_embedding_cache
    from legamer.dataset.feedback import FeedbackEvent, write_episode_feedback
    from test_step9f_quality_feedback import record

    class PinnedEmbedder(StubEmbedder):
        image_cache_identity = 'match-cache-test'

    eid = record(tmp_path)
    rule = GradeRule('win', prompts=('victory',), threshold=.9, reward=1., cooldown_ms=100_000)

    def grade(rule=rule):
        return grade_episode_offline(tmp_path, eid, [rule], embedder=PinnedEmbedder(), sample_stride=1)

    expected = grade()
    auto_rows = read_episode_feedback(tmp_path, eid)
    assert expected['matched_events'] == len(auto_rows) == 1
    manual = FeedbackEvent(eid, auto_rows[0]['occurred_ns'], 'hotkey', -1., event_tag='user')
    write_episode_feedback(tmp_path, eid, [manual])
    monkeypatch.setattr(grade_embedding_cache, '_MIN_GRADE_MATCH_SAMPLES', 1)
    assert grade() == expected
    assert read_episode_feedback(tmp_path, eid)[1:] == auto_rows

    real_scan = auto_grader._scan_grade_matches
    scans = []

    def counted(*args, **kwargs):
        scans.append(True)
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(auto_grader, '_scan_grade_matches', counted)
    later = replace(manual, event_tag='later')
    write_episode_feedback(tmp_path, eid, [later])
    assert grade()['added_events'] == 1 and not scans
    rows = read_episode_feedback(tmp_path, eid)
    assert rows[0]['event_tag'] == 'later' and rows[1:] == auto_rows

    from legamer.dataset.feedback import compute_tick_weights
    legacy = dict(auto_rows[0], source='posthoc')
    manual_summary = replace(manual, source='posthoc', event_tag='episode_summary', reward=0.)
    write_episode_feedback(tmp_path, eid, [later, manual_summary, legacy])
    assert grade(replace(rule, reward=-2.))['added_events'] == 1 and len(scans) == 1
    rows = read_episode_feedback(tmp_path, eid)
    assert [(r['source'], r['reward']) for r in rows] == [
        ('hotkey', -1.), ('posthoc', 0.), ('posthoc', 1.), ('auto_grade', -2.),
    ]
    assert compute_tick_weights([{'decision_ns': rows[-1]['occurred_ns']}], rows).tolist() == [1.]

    receipt = tmp_path/'.grade-matches'/f'{eid}.bin'
    receipt.write_bytes(b'broken')
    assert grade(replace(rule, reward=-2.))['added_events'] == 0 and len(scans) == 2
    with (tmp_path/'videos/screen'/f'{eid}.mp4').open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        grade(replace(rule, reward=2.))
    assert len(scans) == 2


def test_offline_grading_reuses_verified_signal_hash(tmp_path, monkeypatch):
    import os
    import numpy as np
    from legamer.adapters import auto_grader
    from legamer.dataset import replay, video_digests
    from legamer.tools import stt_model_hash
    from test_step9f_quality_feedback import record

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent sidecar hashes require fixed Windows NTFS')
    root = tmp_path/'game'
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    eid = record(root)
    signal = root/'signals'/f'{eid}.parquet'

    class Embedder:
        def embed_texts(self, prompts):
            return np.ones((len(prompts), 2), dtype=np.float32)

        def embed_images(self, frames):
            return np.ones((len(frames), 2), dtype=np.float32)

    rules = [auto_grader.GradeRule('fixture', prompts=('visible',), reward=1.)]
    options = dict(embedder=Embedder(), write_sidecar=False)
    reads = []

    def observe(function):
        def traced(path):
            if path == signal:
                reads.append(path)
            return function(path)
        return traced

    monkeypatch.setattr(replay, 'digest', observe(replay.digest))
    monkeypatch.setattr(video_digests, 'file_sha256', observe(video_digests.file_sha256))
    monkeypatch.setattr(stt_model_hash, 'file_sha256', observe(stt_model_hash.file_sha256))
    expected = auto_grader.grade_dataset_offline(root, rules, **options)
    assert reads == [signal]
    reads.clear()
    assert auto_grader.grade_dataset_offline(root, rules, **options) == expected
    assert auto_grader.grade_episode_offline(root, eid, rules, **options) == expected['details'][0]
    assert not reads
    cached_replay = replay.ReplayEnv(root, eid, _reuse_signal_digest=True)
    assert not reads
    replay.ReplayEnv(root, eid)
    assert reads == [signal]
    reads.clear()
    stat = signal.stat()
    with signal.open('r+b') as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first[0] ^ 1]))
    os.utime(signal, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert signal.stat().st_size == stat.st_size and signal.stat().st_mtime_ns == stat.st_mtime_ns
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        auto_grader.grade_dataset_offline(root, rules, **options)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        cached_replay.validate()
    assert reads == [signal, signal]


def test_grade_input_key_reuses_importer_decoder_digest_and_rejects_old_key(tmp_path, monkeypatch):
    import hashlib
    import os
    from legamer.adapters.grade_embedding_cache import _grade_input_key
    from legamer.dataset import video_digests, video_import
    from legamer.tools import stt_model_hash

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent decoder digests require fixed Windows NTFS')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    exe = tmp_path/'ffmpeg.exe'
    exe.write_bytes(b'original')
    replay = types.SimpleNamespace(ffmpeg=exe, episode_id='e', _asset_checksums={
        'videos/screen/e.mp4': 'video', 'frames/screen/e.parquet': 'frames',
    })
    direct = stt_model_hash.file_sha256
    reads = []

    def track(path):
        reads.append(path)
        return direct(path)

    def expected():
        bits = ('vectors', 'judge', direct(exe), 'video', 'frames', 1, 2)
        return hashlib.sha256(json.dumps(bits, separators=(',', ':')).encode()).digest()

    monkeypatch.setattr(stt_model_hash, 'file_sha256', track)
    video_import._cfr_encoding_id(exe)
    assert reads == [exe.resolve()]
    video_digests._tool_digest_for_revision.cache_clear()
    first = _grade_input_key(replay, 'vectors', 'judge', 1, 2)
    assert first == expected() and reads == [exe.resolve()]

    before = exe.stat()
    exe.write_bytes(b'modified')
    os.utime(exe, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = exe.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert _grade_input_key(replay, 'vectors', 'judge', 1, 2) == expected() != first
    assert reads == [exe.resolve()]*2


def test_grade_frame_cache_keeps_bounded_exact_sampling_recipes(tmp_path, monkeypatch):
    import os
    from legamer.dataset.replay import ReplayEnv
    from test_step9f_quality_feedback import record

    class CountingEmbedder(StubEmbedder):
        image_cache_identity = 'batch-sensitive-embedding'

        def __init__(self):
            self.batches = []

        def embed_images(self, frames):
            self.batches.append(len(frames))
            return np.tile([1., 0.] if len(frames) == 1 else [0., 1.], (len(frames), 1))

    eid = record(tmp_path)
    rules = [GradeRule('win', prompts=('victory',), threshold=.9, reward=1.)]
    feedback = tmp_path/'feedback'/f'{eid}.parquet'

    def grade(stride, batch, *, cached=True):
        embedder = CountingEmbedder()
        if not cached:
            embedder.image_cache_identity = None
        result = grade_episode_offline(tmp_path, eid, rules, embedder=embedder, sample_stride=stride,
                                       image_batch_size=batch)
        rows = read_episode_feedback(tmp_path, eid)
        feedback.unlink(missing_ok=True)
        return (result, rows), embedder.batches

    recipes = ((1, 1), (2, 2), (1, 2), (3, 2), (4, 2))
    exact = {recipe: grade(*recipe, cached=False)[0] for recipe in recipes}
    assert exact[(1, 1)] != exact[(1, 2)]
    grade_expected = {stride: grade(stride, 1, cached=False)[0] for stride in (2, 3, 4)}

    for recipe in recipes[:4]:
        actual, batches = grade(*recipe)
        assert actual == exact[recipe] and batches

    with monkeypatch.context() as patch:
        def unexpected_decode(self):
            pytest.fail('retained grading recipe decoded the video')
        patch.setattr(ReplayEnv, 'observations', unexpected_decode)
        for recipe in reversed(recipes[:4]):
            assert grade(*recipe) == (exact[recipe], [])
        for stride in (2, 3, 4):
            assert grade(stride, 1) == (grade_expected[stride], [])

    folder = tmp_path/'.grade-embeddings'
    first = folder/f'{eid}.bin'
    assert first.is_file()
    os.utime(first, ns=(1_000_000_000, 1_000_000_000))
    actual, batches = grade(*recipes[4])
    assert actual == exact[recipes[4]] and batches
    assert len(list(folder.glob(f'{eid}*.bin'))) == 4
    assert grade(*recipes[1]) == (exact[recipes[1]], [])
    actual, batches = grade(*recipes[0])
    assert actual == exact[recipes[0]] and batches
    assert len(list(folder.glob(f'{eid}*.bin'))) == 4


def test_roi_score_cache_reuses_overlaps_across_strides(tmp_path, monkeypatch):
    from contextlib import closing
    from legamer.dataset.replay import ReplayEnv
    from test_step9f_quality_feedback import record

    class UncachedDetector(RoiStateDetector):
        pass

    eid = record(tmp_path, tail_frames=4)
    replay = ReplayEnv(tmp_path, eid)
    n = len(replay.frames)
    assert n >= 5
    with closing(replay.observations()) as frames:
        image = next(frames).image
    box = RoiBox(.8,.8,1,1)
    template = RoiTemplate('roi', box, extract_roi_patch(image, box), threshold=.7)
    rule = GradeRule('roi', reward=2., cooldown_ms=100)
    feedback = tmp_path/'feedback'/f'{eid}.parquet'

    def grade(stride, cls=RoiStateDetector):
        value = grade_episode_offline(tmp_path, eid, [rule], sample_stride=stride,
                                      roi_detector=cls([template], min_consecutive=2))
        rows = read_episode_feedback(tmp_path, eid)
        feedback.unlink()
        return value, rows

    expected = {stride: grade(stride, UncachedDetector) for stride in (1, 2, 4)}
    grade(2)
    observations, scores = [], []
    popen = subprocess.Popen
    fromiter = np.fromiter
    movie = str(tmp_path/'videos/screen'/f'{eid}.mp4')

    def observed(args, *rest, **kwargs):
        if movie in args and 'rawvideo' in args:
            observations.append(eid)
        return popen(args, *rest, **kwargs)

    def scored(*args, **kwargs):
        scores.append(1)
        return fromiter(*args, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', observed)
    monkeypatch.setattr(np, 'fromiter', scored)

    assert grade(4) == expected[4]
    assert not observations and not scores
    assert grade(1) == expected[1]
    assert observations == [eid] and len(scores) == n//2
    observations.clear()
    scores.clear()
    assert grade(2) == expected[2] and grade(1) == expected[1]
    assert not observations and not scores


def test_roi_score_cache_reapplies_rules_and_verifies_episode(tmp_path, monkeypatch):
    from contextlib import closing
    from dataclasses import replace
    from legamer.dataset.replay import ReplayEnv
    from test_step9f_quality_feedback import record

    class UncachedDetector(RoiStateDetector):
        pass

    eid = record(tmp_path)
    with closing(ReplayEnv(tmp_path, eid).observations()) as frames:
        frame = next(frames).image
    box = RoiBox(.8,.8,1,1)
    patch = extract_roi_patch(frame, box)
    template = RoiTemplate('roi', box, patch, threshold=.99)
    revised = replace(template, threshold=.8)
    rule = GradeRule('roi', reward=2., cooldown_ms=0)
    options = dict(sample_stride=1)
    feedback = tmp_path/'feedback'/f'{eid}.parquet'
    grade_episode_offline(tmp_path, eid, [rule], roi_detector=RoiStateDetector([template]), **options)
    assert feedback.is_file()
    feedback.unlink()
    expected = grade_episode_offline(tmp_path, eid, [rule],
                                     roi_detector=UncachedDetector([revised], min_consecutive=1), **options)
    expected_rows = read_episode_feedback(tmp_path, eid)
    assert expected_rows
    feedback.unlink()
    popen = subprocess.Popen
    movie = str(tmp_path/'videos/screen'/f'{eid}.mp4')
    with monkeypatch.context() as p:
        def unexpected_decode(args, *rest, **kwargs):
            if movie in args and 'rawvideo' in args:
                pytest.fail('warm ROI cache decoded the video')
            return popen(args, *rest, **kwargs)

        p.setattr(subprocess, 'Popen', unexpected_decode)
        warm = grade_episode_offline(tmp_path, eid, [rule],
                                     roi_detector=RoiStateDetector([revised], min_consecutive=1), **options)
        assert warm == expected and read_episode_feedback(tmp_path, eid) == expected_rows
        video = tmp_path/'videos'/'screen'/f'{eid}.mp4'
        before = video.read_bytes()
        video.write_bytes(before + b'tampered')
        with pytest.raises(ValueError, match='asset checksum/path mismatch'):
            grade_episode_offline(tmp_path, eid, [rule], roi_detector=RoiStateDetector([template]), **options)
        video.write_bytes(before)

    calls = []

    def observed(args, *rest, **kwargs):
        if movie in args and 'rawvideo' in args:
            calls.append(eid)
        return popen(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', observed)
    cache_path = tmp_path/'.grade-roi-scores'/f'{eid}.bin'
    cache_path.write_bytes(b'broken')
    grade_episode_offline(tmp_path, eid, [rule], roi_detector=RoiStateDetector([template]), **options)
    assert calls == [eid] and cache_path.stat().st_size > len(b'broken')
    changed = replace(template, patch_gray=1-patch)
    grade_episode_offline(tmp_path, eid, [rule], roi_detector=RoiStateDetector([changed]), **options)
    assert calls == [eid, eid]
    cache_path.unlink()
    (tmp_path/'staging_manifest.json').write_text('{}')
    grade_episode_offline(tmp_path, eid, [rule], roi_detector=RoiStateDetector([template]), **options)
    assert calls == [eid, eid, eid] and not cache_path.exists()


def test_roi_score_cache_tracks_similarity_source_but_not_debounce(tmp_path, monkeypatch):
    from contextlib import closing
    from importlib.util import module_from_spec, spec_from_file_location
    from legamer.adapters import auto_grader
    from legamer.dataset.replay import ReplayEnv
    from legamer.runtime import roi_detector
    from test_step9f_quality_feedback import record

    eid = record(tmp_path)
    with closing(ReplayEnv(tmp_path, eid).observations()) as images:
        frame = next(images).image
    rule = GradeRule('roi', reward=1.)
    box = RoiBox(.8, .8, 1, 1)
    patch = extract_roi_patch(frame, box)
    code = Path(roi_detector.__file__).read_text(encoding='utf-8')

    def variant(name, old, new):
        source = code.replace(old, new, 1)
        assert source != code
        file = tmp_path/f'{name}.py'
        file.write_text(source, encoding='utf-8')
        spec = spec_from_file_location(f'legamer.runtime.{name}', file)
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    debounce = variant('roi_debounce_revision', 'if score>=template.threshold:', 'if score>=2.0:')
    scoring = variant('roi_similarity_revision', 'l1=max(0.,min(1.,1.-float(np.abs(a-b).mean())))',
                      'return 0.')
    originals = subprocess.Popen
    movie = str(tmp_path/'videos/screen'/f'{eid}.mp4')
    decodes = []

    def observed(args, *rest, **kwargs):
        if movie in args and 'rawvideo' in args:
            decodes.append(1)
        return originals(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', observed)

    def grade(module, force_decode=False):
        template = module.RoiTemplate('roi', module.RoiBox(.8, .8, 1, 1), patch, threshold=.8)
        detector_type = module.RoiStateDetector
        if force_decode:
            class Uncached(detector_type):
                pass
            detector_type = Uncached
        monkeypatch.setattr(auto_grader, 'roi', module)
        return grade_episode_offline(tmp_path, eid, [rule], sample_stride=1, write_sidecar=False,
                                     roi_detector=detector_type([template], min_consecutive=1))

    assert grade(roi_detector)['matched_events'] > 0 and decodes == [1]
    expected = grade(debounce, force_decode=True)
    assert expected['matched_events'] == 0 and decodes == [1, 1]
    assert grade(debounce) == expected and decodes == [1, 1]
    assert grade(scoring) == expected and decodes == [1, 1, 1]


def test_dataset_grading_reuses_references_without_sharing_episode_cooldown(tmp_path):
    from legamer.adapters.auto_grader import grade_dataset_offline
    from test_step9f_quality_feedback import record

    class CountingEmbedder(StubEmbedder):
        def __init__(self):
            super().__init__()
            self.text_batches, self.image_batches = [], []

        def embed_images(self, frames):
            self.image_batches.append(len(frames))
            return super().embed_images(frames)

        def embed_texts(self, texts):
            self.text_batches.append(tuple(texts))
            return super().embed_texts(texts)

    root = tmp_path/'data'
    episodes = sorted([record(root), record(root)])
    patch = np.zeros((3, 32, 32), np.uint8)
    rules = [GradeRule('win', prompts=('victory',), reference_patches=(patch, patch),
                       threshold=.9, reward=1., outcome='win', cooldown_ms=100_000)]
    baseline = CountingEmbedder()
    expected = [grade_episode_offline(root, eid, rules, embedder=baseline, sample_stride=1, image_batch_size=1)
                for eid in episodes]
    expected_feedback = [read_episode_feedback(root, eid) for eid in episodes]
    for eid in episodes:
        (root/'feedback'/f'{eid}.parquet').unlink()

    embedder = CountingEmbedder()
    result = grade_dataset_offline(root, rules, embedder=embedder, sample_stride=1, image_batch_size=8)
    assert result['details'] == expected and result['events'] == 2
    assert [read_episode_feedback(root, eid) for eid in episodes] == expected_feedback
    assert baseline.text_batches == [('victory',)] * 2
    assert embedder.text_batches == [('victory',)]
    assert baseline.image_batches == [
        size for row in expected for size in [2] + [1] * row['sampled_frames']
    ]
    expected_batches = [2]
    for row in expected:
        full, tail = divmod(row['sampled_frames'], 8)
        expected_batches.extend([8] * full)
        if tail:
            expected_batches.append(tail)
    assert embedder.image_batches == expected_batches

    again = grade_dataset_offline(root, rules, embedder=embedder, sample_stride=1, image_batch_size=8)
    assert all(row['matched_events'] == 1 and row['added_events'] == 0 for row in again['details'])
    assert embedder.text_batches == [('victory',)] * 2
    assert embedder.image_batches == expected_batches * 2


def test_image_batch_tail_keeps_temporal_scores_and_feedback(monkeypatch):
    from legamer.adapters import auto_grader

    decoded = []
    written = []

    class Replay:
        frames = [{'available_ns': i * 100_000_000} for i in range(37)]

        def __init__(self, *args, **kwargs):
            pass

        def observations(self):
            for i in range(len(self.frames)):
                decoded.append(i)
                yield types.SimpleNamespace(image=np.full((3, 4, 4), i, dtype=np.uint8))

    class PixelsEmbedder(StubEmbedder):
        def __init__(self):
            self.batches = []

        def embed_images(self, frames):
            ids = frames[:, 0, 0, 0].tolist()
            self.batches.append(ids)
            return np.array([[1., 0.] if i % 6 == 0 else [0., 1.] for i in ids])

    monkeypatch.setattr(auto_grader, 'ReplayEnv', Replay)
    monkeypatch.setattr(auto_grader, 'read_episode_feedback', lambda *args: [])
    monkeypatch.setattr(auto_grader, 'write_episode_feedback', lambda *args: written.append(args[-1]))
    rule = GradeRule('gradient', prompts=('bright',), threshold=1., cooldown_ms=900, reward=1.)
    singleton, batched = PixelsEmbedder(), PixelsEmbedder()
    original = grade_episode_offline('.', 'ep0', [rule], embedder=singleton,
                                     sample_stride=2)
    grouped = grade_episode_offline('.', 'ep0', [rule], embedder=batched, sample_stride=2, image_batch_size=8)
    assert decoded == list(range(37)) * 2
    assert grouped == original and grouped['sampled_frames'] == 19
    assert [len(batch) for batch in batched.batches] == [8, 8, 3]
    assert [i for batch in batched.batches for i in batch] == list(range(0, 37, 2))
    assert written[0] == written[1]
    assert [row['occurred_ns'] for row in written[1]] == [0, 1_200_000_000, 2_400_000_000, 3_600_000_000]


@pytest.fixture
def fake_embeddinggemma(monkeypatch):
    import importlib.metadata
    import torch

    version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, 'version',
                        lambda name: 'test-gemma-1' if name == 'transformers' else version(name))
    calls=[]
    class Batch(dict):
        def to(self,device):return self
    class Processor:
        @classmethod
        def from_pretrained(cls,path,**kwargs):calls.append(('processor',kwargs));return cls()
        def apply_chat_template(self,conversations,**kwargs):
            calls.append(('contents',conversations));return Batch(attention_mask=torch.tensor([[1,1,0]]*len(conversations)))
    class Model(torch.nn.Module):
        @classmethod
        def from_pretrained(cls,path,**kwargs):calls.append(('model',kwargs));return cls()
        def forward(self,attention_mask):return types.SimpleNamespace(last_hidden_state=torch.tensor([[[1.,0.],[0.,1.],[99.,99.]]]*len(attention_mask)))
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(AutoProcessor=Processor,AutoModel=Model))
    return calls


def test_embeddinggemma_loader_offline_masked_pool_contract(fake_embeddinggemma):
    from legamer.adapters.auto_grader import EmbeddingGemma2Embedder

    calls = fake_embeddinggemma
    with pytest.raises(ValueError):EmbeddingGemma2Embedder('not-downloaded',local_files_only=False)
    embedder=EmbeddingGemma2Embedder('local-fixture');a=embedder.embed_images(np.zeros((1,3,32,32),np.uint8));b=embedder.embed_texts(['victory'])
    assert np.allclose(a,[[2**-.5,2**-.5]]) and np.allclose(a,b)
    assert all(options['local_files_only'] and options['trust_remote_code'] is False for name,options in calls if name in ('model','processor'))
    image_contents=[data for name,data in calls if name=='contents'][0];assert image_contents[0][0]['content'][0]['type']=='image'
    embedder.close()
    with pytest.raises(RuntimeError):embedder.embed_texts(['closed'])


def test_grader_cli_warm_references_avoid_loading_local_model(tmp_path, monkeypatch, capsys, fake_embeddinggemma):
    import os
    import runpy
    from PIL import Image
    from legamer.tools import stt_model_hash
    from test_step9f_quality_feedback import record

    data = tmp_path/'episodes'
    eid = record(data)
    model = tmp_path/'model'
    model.mkdir()
    (model/'config.json').write_text('{}', encoding='utf8')
    weights = model/'model.safetensors'
    weights.write_bytes(b'original')
    uses_ntfs_cache = stt_model_hash._on_local_ntfs(weights.resolve())
    reads = []
    file_sha256 = stt_model_hash.file_sha256

    def count_weight_read(path):
        if path == weights.resolve():
            reads.append(path)
        return file_sha256(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', count_weight_read)
    patch = tmp_path/'reference.png'
    Image.fromarray(np.zeros((32,32,3), dtype=np.uint8)).save(patch)
    pack = tmp_path/'rules.json'
    script = Path(__file__).resolve().parents[1]/'scripts'/'auto_grade_episodes.py'

    def score(prompt='victory', reward=1.):
        pack.write_text(json.dumps({'rules': [
            dict(name='won', prompts=[prompt], reference_patches=[patch.name],
                 threshold=.9, reward=reward, cooldown_ms=100_000)
        ]}), encoding='utf8')
        monkeypatch.setattr(sys, 'argv', [
            str(script), '--dataset-root', str(data), '--rules-json', str(pack),
            '--backend', 'embedding_gemma2', '--model-path', str(model), '--device', 'cpu', '--sample-stride', '1',
        ])
        runpy.run_path(str(script), run_name='__main__')
        return json.loads(capsys.readouterr().out.splitlines()[-1])

    cold = score()
    assert reads == [weights.resolve()]
    feedback = read_episode_feedback(data, eid)
    assert cold['events'] == 1 and feedback[0]['reward'] == 1.
    assert sum(name == 'model' for name, _ in fake_embeddinggemma) == 1
    fake_embeddinggemma.clear()
    (data/'feedback'/f'{eid}.parquet').unlink()
    assert score() == cold
    assert len(reads) == (1 if uses_ntfs_cache else 2)
    assert read_episode_feedback(data, eid) == feedback
    assert not fake_embeddinggemma

    assert score(reward=2.)['events'] == 1
    assert {row['reward'] for row in read_episode_feedback(data, eid)} == {2.}
    assert not fake_embeddinggemma

    from importlib.util import module_from_spec, spec_from_file_location
    from legamer.adapters import auto_grader

    source = Path(auto_grader.__file__).read_text(encoding='utf-8')
    module_name = auto_grader.__name__

    def load_revision(scope, old, new):
        revised = source.replace(old, new, 1)
        assert revised != source
        file = tmp_path/'revised_grader.py'
        file.write_text(revised, encoding='utf-8')
        spec = spec_from_file_location(module_name, file)
        revision = module_from_spec(spec)
        scope.setitem(sys.modules, module_name, revision)
        spec.loader.exec_module(revision)

    with monkeypatch.context() as scope:
        load_revision(scope, ">= self.rules[0].threshold else []", ">= 2.0 else []")
        assert score(reward=3.)['events'] == 0
        assert not fake_embeddinggemma
        assert read_episode_feedback(data, eid) == []

    with monkeypatch.context() as scope:
        load_revision(scope, "frame.transpose(1,2,0)", "frame.transpose(1,2,0).copy()")
        assert score()['events'] == 1
        assert sum(name == 'model' for name, _ in fake_embeddinggemma) == 1
        assert {batch[0][0]['content'][0]['type'] for name, batch in fake_embeddinggemma
                if name == 'contents'} == {'image', 'text'}
    fake_embeddinggemma.clear()
    # Reference slots retain one revision. Restore the stock references before
    # checking that changing only the prompt leaves image caches warm.
    assert score()['events'] == 1
    fake_embeddinggemma.clear()

    assert score(prompt='cleared')['events'] == 1
    batches = [data for name, data in fake_embeddinggemma if name=='contents']
    assert len(batches) == 1 and batches[0][0][0]['content'][0]['type'] == 'text'

    fake_embeddinggemma.clear()
    (text_cache,) = (data/'.grade-references').glob('text-*.bin')
    text_cache.write_bytes(b'corrupt')
    assert score(prompt='cleared')['events'] == 1
    assert sum(name == 'contents' for name, _ in fake_embeddinggemma) == 1
    fake_embeddinggemma.clear()

    Image.fromarray(np.ones((32,32,3), dtype=np.uint8)).save(patch)
    assert score(prompt='cleared')['events'] == 1
    batches = [data for name, data in fake_embeddinggemma if name=='contents']
    assert len(batches) == 1 and batches[0][0][0]['content'][0]['type'] == 'image'

    fake_embeddinggemma.clear()
    reads.clear()
    before = weights.stat()
    weights.write_bytes(b'modified')
    os.utime(weights, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = weights.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert score(prompt='cleared')['events'] == 1
    assert reads == [weights.resolve()]
    assert sum(name == 'model' for name, _ in fake_embeddinggemma) == 1


def test_rest_actual_three_phases_and_cli(tmp_path,monkeypatch):
    from legamer.adapters.rest import run_synthetic_demo,OfflineGradePhase
    from legamer.adapters.trainer import MixedGameTrainer, _quality_reference_weights
    events=[];original_call=OfflineGradePhase.__call__;original_close=OfflineGradePhase.close;original_init=MixedGameTrainer.__init__
    def score(self,root):events.append('score');return original_call(self,root)
    def close(self):events.append('grader_closed');return original_close(self)
    def update(self,*args,**kwargs):
        assert events[-1]=='grader_closed';events.append('update');original_init(self,*args,**kwargs)
        assert all(np.all(weights > 0) for game in self.mixed.game_names
                   for _, weights in _quality_reference_weights(
                       self.datasets[game], self.mixed.games[game], self.quality_weights[game],
                   ))
    monkeypatch.setattr(OfflineGradePhase,'__call__',score);monkeypatch.setattr(OfflineGradePhase,'close',close);monkeypatch.setattr(MixedGameTrainer,'__init__',update)
    result=run_synthetic_demo(tmp_path/'round',train_steps=1)
    assert result['status']=='complete' and result['scored']['positive']>0 and result['scored']['negative']>0 and np.isfinite(result['mean_loss']) and result['quality_weight_min']>0
    assert Path(result['checkpoint']).is_file() and json.loads((tmp_path/'round/round_summary.json').read_text())['status']=='complete'
    import torch
    state=torch.load(result['checkpoint'],map_location='cpu',weights_only=True);assert not any(k.startswith('lm.') for k in state)
    repo=Path(__file__).resolve().parents[1]
    cli=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/rest_loop.py'),'--demo-synthetic','--round-dir',str(tmp_path/'cli-round'),'--train-steps','1'],capture_output=True,text=True,timeout=90)
    assert cli.returncode==0,cli.stderr
    assert json.loads(cli.stdout.splitlines()[-1])['status']=='complete'


def test_score_failure_closes_resources_and_records_failed_phase(tmp_path):
    import torch
    from legamer.adapters.rest import run_rest_round
    class Policy(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(1))
        def reset_memory(self,reason):pass
    class BadGrade:
        closed=False
        def __call__(self,root):raise RuntimeError('judge failed')
        def close(self):self.closed=True
    judge=BadGrade()
    with pytest.raises(RuntimeError,match='judge failed'):run_rest_round(Policy(),round_dir=tmp_path/'failure',rollout_fn=lambda p,r:{},grade_fn=judge,train_steps=1)
    assert judge.closed and json.loads((tmp_path/'failure/round_summary.json').read_text())['phase']=='score' and not (tmp_path/'failure/updated_policy.pt').exists()


def test_grading_reuses_verified_rgb_and_decodes_after_a_damaged_prefix(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset.decoded_frame_disk_cache import DecodedFrameDiskCache, FRAME_BLOCK_SIZE
    from legamer.dataset.replay import ReplayEnv
    from test_step9f_quality_feedback import record

    root = tmp_path/'game'
    eid = record(root, tail_frames=4)
    replay = ReplayEnv(root, eid)
    cache_path = tmp_path/'frames.sqlite'
    cache = DecodedFrameDiskCache(cache_path)
    observations = ReplayEnv.observations
    with closing(observations(replay)) as stream:
        images = [obs.image for obs in stream]
    assert len(images) > FRAME_BLOCK_SIZE
    for start in range(0, len(images), FRAME_BLOCK_SIZE):
        cache.write(replay, start, images[start:start+FRAME_BLOCK_SIZE])
    sequence_key = cache.sequence_key(replay)

    class AuditEmbedder(StubEmbedder):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def embed_images(self, frames):
            self.inputs.extend(frame.tobytes() for frame in frames)
            return super().embed_images(frames)

    decodes = []

    def scan(env):
        decodes.append(env.episode_id)
        return observations(env)

    monkeypatch.setattr(ReplayEnv, 'observations', scan)
    rule = GradeRule('win', prompts=('victory',), cooldown_ms=50)
    sidecar = root/'feedback'/f'{eid}.parquet'

    def grade(path):
        embedder = AuditEmbedder()
        report = grade_episode_offline(root, eid, [rule], embedder=embedder, sample_stride=2,
                                        image_batch_size=2, frame_disk_cache=path)
        feedback = read_episode_feedback(root, eid)
        sidecar.unlink()
        return report, feedback, embedder.inputs

    expected = grade(None)
    assert expected[1] and expected[2] == [frame.tobytes() for frame in images[::2]]
    assert grade(cache_path) == expected  # Blocks without a verified sequence cannot be reused.
    assert decodes == [eid, eid]
    cache.mark_sequence_verified(sequence_key)
    decodes.clear()
    assert grade(cache_path) == expected
    assert not decodes

    with closing(sqlite3.connect(cache_path)) as db, db:
        db.execute('UPDATE rgb_blocks SET payload=? WHERE key=?',
                   (b'broken', cache._key(replay, FRAME_BLOCK_SIZE)))
    damaged = cache_path.read_bytes()
    assert grade(cache_path) == expected
    assert decodes == [eid] and cache_path.read_bytes() == damaged

    video = root/'videos/screen'/f'{eid}.mp4'
    with video.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        grade(cache_path)
    assert not sidecar.exists()
