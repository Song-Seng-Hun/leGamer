"""Actual STT cache/Parquet and atomic sidecar; no model or capture devices."""
from collections import Counter
from pathlib import Path
import json,subprocess,sys,hashlib
import pytest
from legamer.dataset.speech_fill import build_speech_fill_plan,read_speech_fill_plan,pending_at

NS=1_000_000_000

def recording(root,*,speech=False,context=True,**stt_options):
    from test_stt_context import source
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.tools.stt_batch import run_batch
    for eid,origin in [('a',NS),('b',31*NS)]:
        source(root,eid,origin,epoch='session' if context else eid,samples=480000)
        p=root/'meta/episodes'/f'{eid}.parquet';row=pq.read_table(p).to_pylist()[0]
        m=json.loads(row['meta_json']);m['end_ns']=origin+30*NS;row['meta_json']=json.dumps(m);pq.write_table(pa.Table.from_pylist([row]),p)
    class VAD:
        count=0
        def __call__(self,x,c):
            self.count+=1
            return ([(400000,480000)] if self.count==1 else [(0,80000)]) if speech else []
        def close(self):pass
    class STT:
        def transcribe_context(self,x):return []
        __call__=transcribe_context
        def close(self):pass
    stt_options.setdefault('stt_factory',lambda *a:STT())
    run_batch(root,vad_factory=VAD,**stt_options)


@pytest.mark.parametrize('language',['ko','ko-en-ja'])
@pytest.mark.parametrize('context',[False,True])
def test_stt_cache_and_speech_fill_accept_same_language_evidence(tmp_path,monkeypatch,language,context):
    from legamer.tools import stt_batch

    recording(tmp_path,speech=True,context=context,language=language)
    manifests={path:path.read_bytes() for path in (tmp_path/'audio').glob('*.stt.json')}
    assert len(manifests)==2
    assert all(json.loads(raw)['schema_version']==('stt-batch-v3' if context else 'stt-batch-v2') for raw in manifests.values())
    def forbidden(*args,**kwargs):pytest.fail('cached STT must not decode or run models')
    monkeypatch.setattr(stt_batch,'read_mic_audio',forbidden)
    cached=stt_batch.run_batch(tmp_path,language=language,vad_factory=forbidden,stt_factory=forbidden)
    assert all(row['status']=='skipped_existing' for row in cached)
    sha = stt_batch._sha
    hashes = Counter()

    def count_hash(path):
        hashes[path.relative_to(tmp_path).as_posix()] += 1
        return sha(path)

    monkeypatch.setattr(stt_batch,'_sha',count_hash)
    assert build_speech_fill_plan(tmp_path,seed=7)['candidates']
    for eid in ('a', 'b'):
        # v3 separately rechecks sources at the end of context validation.
        assert hashes[f'audio/{eid}.wav'] == 2 + context
        assert hashes[f'meta/episodes/{eid}.parquet'] == 2 + context
        assert hashes[f'audio/{eid}.json'] == 1 + context  # Initial hash uses the parsed bytes.
    assert all(path.read_bytes()==raw for path,raw in manifests.items())


@pytest.mark.parametrize('timing,error', [
    ('before_context', 'context source changed during transcription'),
    ('after_context', 'source changed during planning'),
])
@pytest.mark.parametrize('spool',[False,True])
def test_speech_fill_rechecks_context_audio_before_replacing_plan(tmp_path,monkeypatch,timing,error,spool):
    from legamer.tools import stt_batch,stt_context
    if spool:
        monkeypatch.setattr(stt_batch,'_LONG_CONTEXT_SPOOL_SAMPLES',0)

    recording(tmp_path, speech=True)
    assert build_speech_fill_plan(tmp_path, seed=7)['candidates']
    plan = tmp_path/'speech_fill/plan.json'
    before = plan.read_bytes()
    clip = tmp_path/'audio/a.wav'
    verify = stt_context.process_context_group

    def replace_after_initial_hash(*args, **kwargs):
        if timing == 'before_context':
            clip.write_bytes(clip.read_bytes() + b'changed')
        result = verify(*args, **kwargs)
        if timing == 'after_context':
            clip.write_bytes(clip.read_bytes() + b'changed')
        return result

    from legamer.dataset import speech_fill
    monkeypatch.setattr(speech_fill, '_read_context_receipts', lambda path: {})
    monkeypatch.setattr(stt_context, 'process_context_group', replace_after_initial_hash)
    with pytest.raises(ValueError, match=error):
        build_speech_fill_plan(tmp_path, seed=7, overwrite=True)
    assert plan.read_bytes() == before


def test_policy_rebuild_reuses_context_and_rechecks_changed_evidence(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset import speech_fill
    from legamer.dataset.speech_fill_windows import FillPolicy
    from legamer.tools import stt_context

    recording(tmp_path, speech=True)
    verified = stt_context.process_context_group
    calls = []

    def check(*args, **kwargs):
        calls.append(1)
        return verified(*args, **kwargs)

    monkeypatch.setattr(stt_context, 'process_context_group', check)
    first = build_speech_fill_plan(tmp_path)
    assert calls == [1]
    policy = FillPolicy(min_silence_ms=9000, max_fill_fraction=.4)
    warm = build_speech_fill_plan(tmp_path, seed=17, policy=policy, overwrite=True)
    assert calls == [1] and warm['candidates'] != first['candidates']
    assert warm == build_speech_fill_plan(tmp_path, seed=17, policy=policy, dry_run=True)
    assert calls == [1, 1]

    database = tmp_path/'speech_fill/.context-evidence.sqlite3'
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('UPDATE context_receipts_v1 SET digest=?', (b'damaged',))
    assert build_speech_fill_plan(tmp_path, seed=17, policy=policy) == warm
    assert calls == [1, 1, 1]
    assert build_speech_fill_plan(tmp_path, seed=17, policy=policy) == warm
    assert calls == [1, 1, 1]

    original_plan = (tmp_path/'speech_fill/plan.json').read_bytes()
    manifest = tmp_path/'audio/a.stt.json'
    original_manifest = manifest.read_bytes()
    changed = json.loads(original_manifest)
    changed['status'] = 'silent'
    manifest.write_text(json.dumps(changed), encoding='utf8')
    with pytest.raises(ValueError, match='screening/routing mismatch'):
        build_speech_fill_plan(tmp_path, seed=17, policy=policy, overwrite=True)
    assert calls == [1, 1, 1, 1]
    assert (tmp_path/'speech_fill/plan.json').read_bytes() == original_plan
    manifest.write_bytes(original_manifest)

    plan_windows = speech_fill.plan_windows

    def mutate_after_hit(*args, **kwargs):
        manifest.write_bytes(original_manifest + b' ')
        return plan_windows(*args, **kwargs)

    monkeypatch.setattr(speech_fill, 'plan_windows', mutate_after_hit)
    with pytest.raises(ValueError, match='source changed during planning'):
        build_speech_fill_plan(tmp_path, seed=17, policy=policy, overwrite=True)
    assert calls == [1, 1, 1, 1]
    assert (tmp_path/'speech_fill/plan.json').read_bytes() == original_plan


def test_plan_read_reuses_receipt_without_writes_or_stale_projections(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset import speech_fill
    from legamer.dataset.dialogue_augmentation import plan_augmentation
    from legamer.tools import stt_context

    recording(tmp_path, speech=True)
    expected_plan = build_speech_fill_plan(tmp_path)
    database = tmp_path/'speech_fill/.context-evidence.sqlite3'
    verify = stt_context.process_context_group
    calls = []

    def track(*args, **kwargs):
        calls.append(1)
        return verify(*args, **kwargs)

    def read():
        meta, context, dialogue = {}, {}, {}
        plan = read_speech_fill_plan(tmp_path, episode_metadata=meta, episode_context=context,
                                     recorded_dialogue=dialogue)
        return plan, meta, context, dialogue, plan_augmentation(tmp_path, {})

    monkeypatch.setattr(stt_context, 'process_context_group', track)
    before = database.read_bytes()
    with monkeypatch.context() as scope:
        scope.setattr(speech_fill, '_read_context_receipts', lambda path: {})
        expected = read()
    assert expected[0] == expected_plan and calls == [1, 1]
    assert read() == expected and calls == [1, 1]
    assert database.read_bytes() == before

    with closing(sqlite3.connect(database)) as db, db:
        db.execute('UPDATE context_receipts_v1 SET digest=?', (b'corrupt',))
    damaged = database.read_bytes()
    assert read() == expected and calls == [1, 1, 1, 1]
    assert database.read_bytes() == damaged
    database.unlink()
    assert read_speech_fill_plan(tmp_path) == expected_plan and not database.exists()

    assert build_speech_fill_plan(tmp_path) == expected_plan
    stored = database.read_bytes()
    manifest = tmp_path/'audio/a.stt.json'
    original = manifest.read_bytes()
    windows = speech_fill.plan_windows

    def change_during_read(*args, **kwargs):
        manifest.write_bytes(original + b' ')
        return windows(*args, **kwargs)

    calls.clear()
    monkeypatch.setattr(speech_fill, 'plan_windows', change_during_read)
    projected = {'existing': 'sentinel'}
    with pytest.raises(ValueError, match='source changed during planning'):
        read_speech_fill_plan(tmp_path, recorded_dialogue=projected)
    assert not calls and projected == {'existing': 'sentinel'}
    assert database.read_bytes() == stored


def test_context_receipt_writer_changes_only_affected_rows_and_rolls_back(tmp_path):
    from contextlib import closing
    import sqlite3
    from legamer.dataset.speech_fill import _read_context_receipts, _write_receipts

    path = tmp_path / 'receipts.sqlite3'
    before = {'keep': b'keep', 'edit': b'old', 'drop': b'drop'}
    window = ('edit', b'key', b'payload', b'digest')
    _write_receipts(path, before, [window])
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TRIGGER protect_unchanged_delete BEFORE DELETE ON context_receipts_v1
            WHEN OLD.epoch = 'keep' BEGIN SELECT RAISE(ABORT, 'unchanged receipt deleted'); END;
            CREATE TRIGGER protect_unchanged_insert BEFORE INSERT ON context_receipts_v1
            WHEN NEW.epoch = 'keep' BEGIN SELECT RAISE(ABORT, 'unchanged receipt inserted'); END;
            CREATE TRIGGER reject_bad_insert BEFORE INSERT ON context_receipts_v1
            WHEN NEW.epoch = 'reject' BEGIN SELECT RAISE(ABORT, 'injected write failure'); END;
            CREATE TRIGGER reject_bad_window_insert BEFORE INSERT ON window_receipts_v1
            WHEN NEW.epoch = 'reject' BEGIN SELECT RAISE(ABORT, 'injected window failure'); END;
        """)

    expected = {'keep': b'keep', 'edit': b'new', 'add': b'new'}
    _write_receipts(path, expected)
    assert _read_context_receipts(path) == expected
    _write_receipts(path, {'keep': b'keep', 'reject': b'bad'})
    assert _read_context_receipts(path) == expected
    _write_receipts(path, {'keep': b'keep'}, [('reject', b'key', b'bad', b'digest')])
    assert _read_context_receipts(path) == expected
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT * FROM window_receipts_v1').fetchall() == [window]


def test_window_receipts_reuse_only_unchanged_sessions(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset import speech_fill
    from legamer.dataset.voice_goals import GoalSegment, write_episode_goals

    recording(tmp_path, context=False)
    monkeypatch.setattr(speech_fill, '_MIN_CACHED_COVERAGE_NS', 0)
    original_planner = speech_fill.plan_windows
    calls = []

    def tracked(coverage, blocked, epoch, seed, policy):
        calls.append(epoch)
        return original_planner(coverage, blocked, epoch, seed, policy)

    monkeypatch.setattr(speech_fill, 'plan_windows', tracked)
    plan = build_speech_fill_plan(tmp_path, seed=7)
    assert calls == ['a', 'b']
    database = tmp_path/'speech_fill/.context-evidence.sqlite3'
    snapshot = database.read_bytes()
    calls.clear()
    dialogue = {}
    assert read_speech_fill_plan(tmp_path, recorded_dialogue=dialogue) == plan
    assert set(dialogue) == {'a', 'b'} and not calls
    assert database.read_bytes() == snapshot

    from legamer.tools import stt_batch
    with monkeypatch.context() as scope:
        def unexpected(*args, **kwargs):
            pytest.fail('matching window receipts already verified these STT manifests')
        scope.setattr(stt_batch, 'validate_single_manifest', unexpected)
        metadata = {}
        assert read_speech_fill_plan(tmp_path, episode_metadata=metadata) == plan
        assert set(metadata) == {'a', 'b'}

    manifest = tmp_path/'audio/a.stt.json'
    manifest_bytes = manifest.read_bytes()
    sha = stt_batch._sha
    with monkeypatch.context() as scope:
        def mutate_after_pin(path):
            checksum = sha(path)
            if path == manifest and path.stat().st_size == len(manifest_bytes):
                path.write_bytes(manifest_bytes + b' ')
            return checksum
        scope.setattr(stt_batch, '_sha', mutate_after_pin)
        metadata = {}
        with pytest.raises(ValueError, match='source changed during planning'):
            read_speech_fill_plan(tmp_path, episode_metadata=metadata)
        assert not metadata and not calls
    manifest.write_bytes(manifest_bytes)
    assert database.read_bytes() == snapshot

    piece = next(row['pieces'][0] for row in plan['candidates'] if row['session_epoch'] == 'a')
    write_episode_goals(tmp_path, 'a', [
        GoalSegment('a', piece['start_ns'], piece['end_ns'], 'spoken reply', 'manual_timeline', speaker='self'),
    ])
    changed = build_speech_fill_plan(tmp_path, seed=7, overwrite=True)
    assert calls == ['a']
    assert not pending_at(changed, 'a', piece['start_ns'])
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE window_receipts_v1 SET payload=x'00' WHERE epoch='b'")
    damaged = database.read_bytes()
    calls.clear()
    assert read_speech_fill_plan(tmp_path) == changed and calls == ['b']
    assert database.read_bytes() == damaged
    calls.clear()
    updated = build_speech_fill_plan(tmp_path, seed=8, overwrite=True)
    assert calls == ['a', 'b']
    assert updated == build_speech_fill_plan(tmp_path, seed=8, dry_run=True)


def test_speech_fill_honors_pinned_tiny_probe_recipe(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from legamer.tools import stt_batch

    cache=tmp_path/'models'
    tiny=cache/'whisper-tiny-live'
    tiny.mkdir(parents=True)
    for name in ('model.bin','config.json','tokenizer.json'):
        (tiny/name).write_text(name,encoding='utf8')
    main_model = cache/'whisper-transcriber'
    main_model.mkdir()
    for path in tiny.iterdir():
        (main_model/path.name).write_text(path.name, encoding='utf8')
    def backend(model, *args, japanese_probe, japanese_probe_hashes):
        assert Path(model) == main_model
        assert japanese_probe==tiny
        assert japanese_probe_hashes == {path.name: stt_batch._sha(path) for path in tiny.iterdir()}
        return SimpleNamespace(transcribe_context=lambda x:[],close=lambda:None,japanese_probe_cache=None)
    monkeypatch.setitem(sys.modules,'ctranslate2',SimpleNamespace())
    monkeypatch.setattr(stt_batch,'FasterWhisperSTT',backend)
    recording(tmp_path, speech=True, language='ko-en-ja', cache_dir=cache,
              model=str(main_model), stt_factory=None)
    assert build_speech_fill_plan(tmp_path,dry_run=True)['candidates']
    path=tmp_path/'audio/a.stt.json'
    m=json.loads(path.read_bytes())
    assert m['japanese_context_version']==3
    m['japanese_probe_sha256']['model.bin']='0'*64
    path.write_text(json.dumps(m),encoding='utf8')
    with pytest.raises(ValueError,match='context STT cache/source/recipe mismatch'):
        build_speech_fill_plan(tmp_path,dry_run=True)

def test_fill_pieces_cover_only_half_open_candidates_and_keep_crossing_episodes():
    from legamer.dataset.speech_fill_windows import FillPolicy, plan_windows

    ms = 1_000_000
    policy = FillPolicy(min_silence_ms=1, edge_min_ms=1000, edge_max_ms=1000,
                        slot_min_ms=3000, slot_max_ms=3000, rest_min_ms=4000,
                        rest_max_ms=4000, max_fill_fraction=.8, coverage_join_ms=100)

    def coverage(ranges):
        return [dict(episode_id=eid, start_ns=a*ms, end_ns=b*ms) for eid, a, b in ranges]

    fragments = coverage([
        ('leader', 0, 1000), ('a', 1000, 2500), ('b', 2550, 4000),
        ('pause', 4000, 8000), ('c', 8000, 9500), ('d', 9550, 11000), ('tail', 11000, 12000),
    ])
    planned = plan_windows(fragments, [], 'session', 12, policy)
    assert [r['pieces'] for r in planned] == [
        coverage([('a', 1000, 2500), ('b', 2550, 4000)]),
        coverage([('c', 8000, 9500), ('d', 9550, 11000)]),
    ]
    continuous = plan_windows(coverage([('whole', 0, 12000)]), [], 'session', 12, policy)
    assert [r['pieces'] for r in continuous] == [
        coverage([('whole', 1000, 4000)]),
        coverage([('whole', 8000, 11000)]),
    ]


def test_plan_roundtrip_atomic_idempotence_and_half_open_pending(tmp_path):
    recording(tmp_path);before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob('*') if p.is_file()}
    p=build_speech_fill_plan(tmp_path,seed=7);assert len(p['candidates'])==4
    out=tmp_path/'speech_fill/plan.json';saved=out.read_bytes()
    assert build_speech_fill_plan(tmp_path,seed=7)==p and out.read_bytes()==saved
    assert read_speech_fill_plan(tmp_path)==p
    for row in p['candidates']:
        assert row['kind']=='speech_fill_candidate' and row['status']=='pending' and row['speaker']=='self'
        for part in row['pieces']:
            assert pending_at(p,part['episode_id'],part['start_ns'])
            assert not pending_at(p,part['episode_id'],part['end_ns'])
    assert not pending_at(p,'unknown',0)
    assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest()==h for name,h in before.items())

@pytest.mark.parametrize('audio_cache_min_bytes', [0, 4 * 1024**2])
def test_training_reuses_verified_speech_fill_plan(tmp_path, monkeypatch, audio_cache_min_bytes):
    from legamer.dataset import speech_fill
    from legamer.dataset.voice_goals import GoalSegment, write_episode_goals

    recording(tmp_path)
    plan = build_speech_fill_plan(tmp_path, seed=7)
    derive = speech_fill._derive
    builds = []

    def counted(*args, **kwargs):
        builds.append(True)
        return derive(*args, **kwargs)

    monkeypatch.setattr(speech_fill, '_derive', counted)
    monkeypatch.setattr(speech_fill, '_MIN_CACHED_AUDIO_BYTES', audio_cache_min_bytes)

    def load():
        return read_speech_fill_plan(tmp_path, _training_cache=True)

    assert load() == plan and len(builds) == 1
    index = speech_fill.SpeechFillIndex(load())
    assert len(builds) == 1
    for row in plan['candidates']:
        for part in row['pieces']:
            for t in (part['start_ns'] - 1, part['start_ns'], part['end_ns'] - 1, part['end_ns']):
                assert index.pending_at(part['episode_id'], t) == pending_at(plan, part['episode_id'], t)

    receipt = tmp_path/'speech_fill/.training-plan-verification.json'
    receipt.write_text('invalid', encoding='utf8')
    assert load() == plan and len(builds) == 2

    plan_path = tmp_path/'speech_fill/plan.json'
    plan_bytes = plan_path.read_bytes()
    plan_path.write_text(json.dumps({**plan, 'candidates': []}), encoding='utf8')
    with pytest.raises(ValueError, match='stale|mismatch'):
        load()
    plan_path.write_bytes(plan_bytes)

    import os
    audio = tmp_path/'audio/a.wav'
    before = audio.read_bytes()
    stat = audio.stat()
    audio.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
    os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match='source|hash|mismatch'):
        load()
    audio.write_bytes(before)
    assert load() == plan

    piece = plan['candidates'][0]['pieces'][0]
    eid = piece['episode_id']
    write_episode_goals(tmp_path, eid, [GoalSegment(
        eid, piece['start_ns'], piece['end_ns'], 'recorded reply', 'manual_timeline', speaker='self')])
    with pytest.raises(ValueError, match='stale|mismatch'):
        load()


def test_dry_run_and_stale_seed_do_not_write(tmp_path):
    recording(tmp_path);p=build_speech_fill_plan(tmp_path,seed=2,dry_run=True)
    assert p['candidates'] and not (tmp_path/'speech_fill').exists()
    build_speech_fill_plan(tmp_path,seed=2);old=(tmp_path/'speech_fill/plan.json').read_bytes()
    with pytest.raises(ValueError,match='overwrite'):build_speech_fill_plan(tmp_path,seed=3)
    assert (tmp_path/'speech_fill/plan.json').read_bytes()==old
    assert build_speech_fill_plan(tmp_path,seed=3,overwrite=True)['candidates']!=p['candidates']

def test_blocks_voice_and_uncertainty_without_transcript_text(tmp_path):
    recording(tmp_path,speech=True)
    p=build_speech_fill_plan(tmp_path)
    assert p['candidates']
    assert all(not (row['start_ns']<36*NS and row['end_ns']>26*NS) for row in p['candidates'])
    # A valid uncertainty audit extends the excluded region even with no STT text.
    f=tmp_path/'audio/a.stt.json';m=json.loads(f.read_text('utf8'))
    m['vad_review_spans']=[dict(start_sample=160000,end_sample=176000,reason='sparse_unconfirmed_voice',stable_ms=0,core_fraction=0.,peak_probability=.2)]
    m['status']='needs_review';f.write_text(json.dumps(m),encoding='utf8')
    p=build_speech_fill_plan(tmp_path,overwrite=True)
    assert all(not (part['start_ns']<12*NS and part['end_ns']>11*NS) for row in p['candidates'] for part in row['pieces'])

def test_real_reply_and_changed_source_invalidate_pending_sidecar(tmp_path):
    from legamer.dataset.voice_goals import GoalSegment,write_episode_goals
    recording(tmp_path);p=build_speech_fill_plan(tmp_path)
    row=p['candidates'][0];piece=row['pieces'][0]
    write_episode_goals(tmp_path,piece['episode_id'],[GoalSegment(piece['episode_id'],piece['start_ns'],piece['end_ns'],'real reply','manual_timeline',speaker='self')])
    with pytest.raises(ValueError,match='stale|mismatch|rebuild'):read_speech_fill_plan(tmp_path)
    q=build_speech_fill_plan(tmp_path,overwrite=True)
    assert not any(pending_at(q,piece['episode_id'],t) for t in [piece['start_ns'],piece['end_ns']-1])
    f=tmp_path/'audio/a.wav';f.write_bytes(f.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='hash|source|mismatch'):read_speech_fill_plan(tmp_path)

def test_goal_hash_and_parser_use_one_snapshot_and_recheck_source(tmp_path, monkeypatch):
    from legamer.dataset import voice_goals
    from legamer.tools import stt_batch

    recording(tmp_path, context=False)
    seed = 9
    piece = build_speech_fill_plan(tmp_path, seed=seed, dry_run=True)['candidates'][0]['pieces'][0]
    eid = piece['episode_id']
    def reply(text):
        return voice_goals.GoalSegment(eid, piece['start_ns'], piece['end_ns'], text, 'manual_timeline', speaker='self')
    goal = voice_goals.write_episode_goals(tmp_path, eid, [reply('original reply')])
    read_goals = voice_goals.read_episode_goals
    with monkeypatch.context() as context:
        context.setattr(voice_goals, 'read_episode_goals', lambda root, eid, **_: read_goals(root, eid))
        reference = build_speech_fill_plan(tmp_path, seed=seed, dry_run=True)

    payload = goal.read_bytes()
    reads = []
    hashes = []
    read_bytes = Path.read_bytes
    sha = stt_batch._sha
    def track_read(path):
        if path == goal:
            reads.append(path)
        return read_bytes(path)
    def track_hash(path):
        if path == goal:
            hashes.append(path)
        return sha(path)
    monkeypatch.setattr(Path, 'read_bytes', track_read)
    monkeypatch.setattr(stt_batch, '_sha', track_hash)
    def assert_snapshot(root, eid, *, content):
        assert content == payload
        return read_goals(root, eid, content=content)
    monkeypatch.setattr(voice_goals, 'read_episode_goals', assert_snapshot)
    plan = build_speech_fill_plan(tmp_path, seed=seed, dry_run=True)
    assert plan == reference
    assert reads == hashes == [goal]
    assert dict(path=goal.relative_to(tmp_path).as_posix(), sha256=hashlib.sha256(payload).hexdigest()) in plan['source_pins']
    assert not pending_at(plan, eid, piece['start_ns'])

    voice_goals.load_episode_dialogue(tmp_path, eid)
    cache = tmp_path / '.dialogue-timeline-cache' / f'{eid}.arrow'
    cached_payload = cache.read_bytes()
    reads.clear(); hashes.clear()
    with monkeypatch.context() as during_hit:
        def reject_parse(*args, **kwargs):
            pytest.fail('warm speech fill reparsed the goal sidecar')

        during_hit.setattr(voice_goals, 'read_episode_goals', reject_parse)
        assert build_speech_fill_plan(tmp_path, seed=seed, dry_run=True) == reference
    assert reads == hashes == [goal]
    assert cache.read_bytes() == cached_payload
    # Change the bytes so the following race exercises the parser on a stale hit.
    voice_goals.write_episode_goals(tmp_path, eid, [reply('edited before parsing')])
    payload = goal.read_bytes()

    def replace_after_parse(root, eid, *, content):
        rows = assert_snapshot(root, eid, content=content)
        voice_goals.write_episode_goals(root, eid, [reply('replacement reply')])
        return rows
    monkeypatch.setattr(voice_goals, 'read_episode_goals', replace_after_parse)
    with pytest.raises(ValueError, match='source changed during planning'):
        build_speech_fill_plan(tmp_path, seed=seed)
    assert not (tmp_path/'speech_fill/plan.json').exists()


def test_tampered_candidate_and_incomplete_evidence_fail_without_rewrite(tmp_path):
    recording(tmp_path);build_speech_fill_plan(tmp_path);f=tmp_path/'speech_fill/plan.json';m=json.loads(f.read_text('utf8'))
    m['candidates'][0]['pieces'][0]['start_ns']=0;f.write_text(json.dumps(m),encoding='utf8');old=f.read_bytes()
    dialogue={}
    with pytest.raises(ValueError,match='mismatch|stale|rebuild'):
        read_speech_fill_plan(tmp_path,recorded_dialogue=dialogue)
    assert not dialogue and f.read_bytes()==old
    (tmp_path/'audio/a.stt.json').unlink()
    with pytest.raises(ValueError,match='STT|evidence'):build_speech_fill_plan(tmp_path,overwrite=True)

def test_absent_plan_and_lazy_imports(tmp_path):
    assert read_speech_fill_plan(tmp_path) is None
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.speech_fill,legamer.tools.plan_speech_fill;assert 'torch' not in sys.modules and 'pyarrow' not in sys.modules"
    r=subprocess.run([sys.executable,'-I','-B','-c',code,str(Path(__file__).resolve().parents[1]/'src')],capture_output=True,text=True)
    assert r.returncode==0,r.stderr

def test_cli_real_dry_run_and_write(tmp_path):
    from legamer.tools.plan_speech_fill import main
    recording(tmp_path);assert main(['--dataset-root',str(tmp_path),'--dry-run'])==0
    assert not (tmp_path/'speech_fill/plan.json').exists()
    assert main(['--dataset-root',str(tmp_path),'--seed','4'])==0
    assert read_speech_fill_plan(tmp_path)['seed']==4


def test_stt_and_speech_fill_refuse_two_microphone_sources(tmp_path):
    from legamer.tools.stt_batch import run_batch

    marker=tmp_path/'meta/episodes/e.parquet'
    marker.parent.mkdir(parents=True)
    marker.touch()
    audio=tmp_path/'audio'
    audio.mkdir()
    for ext in ('.wav','.flac'):
        (audio/f'e{ext}').touch()
    with pytest.raises(ValueError,match='ambiguous microphone source for e'):
        run_batch(tmp_path,dry_run=True)
    with pytest.raises(ValueError,match='ambiguous microphone source for e'):
        build_speech_fill_plan(tmp_path,dry_run=True)
