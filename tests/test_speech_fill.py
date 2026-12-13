"""Actual STT cache/Parquet and atomic sidecar; no model or capture devices."""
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
    assert build_speech_fill_plan(tmp_path,seed=7)['candidates']
    assert all(path.read_bytes()==raw for path,raw in manifests.items())


def test_speech_fill_honors_pinned_tiny_probe_recipe(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from legamer.tools import stt_batch

    cache=tmp_path/'models'
    tiny=cache/'whisper-tiny-live'
    tiny.mkdir(parents=True)
    for name in ('model.bin','config.json','tokenizer.json'):
        (tiny/name).write_text(name,encoding='utf8')
    def backend(*args,japanese_probe):
        assert japanese_probe==tiny
        return SimpleNamespace(transcribe_context=lambda x:[],close=lambda:None)
    monkeypatch.setitem(sys.modules,'ctranslate2',SimpleNamespace())
    monkeypatch.setattr(stt_batch,'FasterWhisperSTT',backend)
    recording(tmp_path,speech=True,language='ko-en-ja',cache_dir=cache,stt_factory=None)
    assert build_speech_fill_plan(tmp_path,dry_run=True)['candidates']
    path=tmp_path/'audio/a.stt.json'
    m=json.loads(path.read_bytes())
    assert m['japanese_context_version']==3
    m['japanese_probe_sha256']['model.bin']='0'*64
    path.write_text(json.dumps(m),encoding='utf8')
    with pytest.raises(ValueError,match='context STT cache/source/recipe mismatch'):
        build_speech_fill_plan(tmp_path,dry_run=True)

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
    with pytest.raises(ValueError,match='mismatch|stale|rebuild'):read_speech_fill_plan(tmp_path)
    assert f.read_bytes()==old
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
