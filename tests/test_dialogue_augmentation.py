"""Offline language pipeline acceptance tests; fake models, no cloud or GPU."""
import json,hashlib
from pathlib import Path
import pytest
from legamer.dataset.dialogue_augmentation import plan_augmentation,run_augmentation,export_augmentation,load_augmentation_targets
from legamer.dataset.dialogue_profiles import init_profiles,load_profiles

def source(root):
    from test_stt_context import source as mic
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.tools.stt_batch import run_batch
    from legamer.dataset.speech_fill import build_speech_fill_plan
    mic(root,'a',1_000_000_000,samples=960000)
    p=root/'meta/episodes/a.parquet';row=pq.read_table(p).to_pylist()[0];m=json.loads(row['meta_json']);m['end_ns']=61_000_000_000;row['meta_json']=json.dumps(m);pq.write_table(pa.Table.from_pylist([row]),p)
    class VAD:
        def __call__(self,x,c):return [(16000,48000),(912000,944000)]
        def close(self):pass
    class STT:
        n=0
        def __call__(self,x):return self.transcribe_context(x)
        def transcribe_context(self,x):
            self.n+=1;t='포션 3개' if self.n==1 else '미래 대사'
            return [dict(start=0.,end=2.,text=t,words=[dict(start=0.,end=2.,text=t)])]
        def close(self):pass
    run_batch(root,vad_factory=VAD,stt_factory=lambda *a:STT());build_speech_fill_plan(root,seed=7)
    return root

class Fake:
    model='fake';url='fake://local'
    def __init__(self):self.calls=[]
    def request(self,messages,**kwargs):
        p=json.loads(messages[-1]['content']) if isinstance(messages[-1]['content'],str) else json.loads(messages[-1]['content'][0]['text'])
        self.calls.append(p)
        if p['stage']=='scene':text=json.dumps({'decision':'replace','text':'화면에 작은 캐릭터가 보인다.'})
        elif p['stage']=='fill':text=json.dumps({'decision':'replace','text':'조심해서 가보자.'})
        else:text=json.dumps({'decision':'keep','text':p['text']})
        return dict(content=text,usage={'total_tokens':20})

def profiles(tmp_path):return load_profiles(*init_profiles(tmp_path))
def context(eid,t):return dict(frame_times=[t-1000],actions=[],image_sha256='0'*64,image_url='data:image/png;base64,AAAA')

def test_recorded_persona_and_grounded_fill_resume_source_preservation(tmp_path,monkeypatch):
    from legamer.tools import stt_batch

    root=source(tmp_path/'data');cfg=profiles(tmp_path);before={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
    reads = []
    read_marker = stt_batch._marker

    def count_marker(root, eid, **kwargs):
        reads.append(eid)
        return read_marker(root, eid, **kwargs)

    clock, manifest = root/'audio/a.json', root/'audio/a.stt.json'
    source_opens = {clock: 0, manifest: 0}
    open_path = type(clock).open

    def count_open(path, *args, **kwargs):
        if path in source_opens:
            source_opens[path] += 1
        return open_path(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(stt_batch, '_marker', count_marker)
        patch.setattr(type(clock), 'open', count_open)
        plan=plan_augmentation(root,cfg)
    assert source_opens == {clock: 2, manifest: 2}  # Parse once and recheck the source hash.
    origin = json.loads(before[clock])['audio_start_ns']
    expected = []
    for i, row in enumerate(json.loads(before[manifest])['segments']):
        start = origin + round(row['start'] * 1e9)
        end = origin + round(row['end'] * 1e9)
        identity = dict(episode_id='a', index=i, start_ns=start, end_ns=end, text=row['text'])
        job_id = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
        expected.append((start, end, job_id, row['text']))
    assert [(j['start_ns'], j['end_ns'], j['id'], j['text']) for j in plan['jobs']
            if j['kind'] == 'recorded'] == sorted(expected)
    clock.write_bytes(before[clock] + b'\n')
    try:
        with pytest.raises(ValueError, match='stale speech-fill'):
            plan_augmentation(root, cfg)
    finally:
        clock.write_bytes(before[clock])
    assert sum(job['kind'] == 'fill' for job in plan['jobs']) > 1
    assert reads == ['a']
    fake=Fake();out=tmp_path/'run'
    state=run_augmentation(root,out,cfg,fake,model='fake',terms_ref='test-only',max_requests=50,context_provider=context,images=True)
    assert state['status']=='complete' and any(r['kind']=='fill' and r['status']=='proposed' for r in state['rows'])
    for p in fake.calls:
        if p['stage'] in ('fill','scene'):assert '미래 대사' not in json.dumps(p,ensure_ascii=False)
    n=len(fake.calls);assert run_augmentation(root,out,cfg,fake,model='fake',terms_ref='test-only',max_requests=50,context_provider=context,images=True)==state and len(fake.calls)==n
    assert all(p.read_bytes()==b for p,b in before.items())
    approved=[r['id'] for r in state['rows'] if r['status']=='proposed'];target=export_augmentation(root,out,approved)
    rows=load_augmentation_targets(root,target);assert rows['a'] and all(r['speaker']=='self' for r in rows['a'])
    assert all(p.read_bytes()==b for p,b in before.items())
    doc=json.loads(target.read_text('utf8'));doc['rows'][0]['start_ns']=0;target.write_text(json.dumps(doc),encoding='utf8')
    with pytest.raises(ValueError):load_augmentation_targets(root,target)

def test_budget_and_unknown_request_never_automatically_retry(tmp_path):
    root=source(tmp_path/'data');cfg=profiles(tmp_path);fake=Fake()
    state=run_augmentation(root,tmp_path/'budget',cfg,fake,model='fake',terms_ref='test',max_requests=1,context_provider=context,images=True)
    assert state['status']=='budget_exhausted' and len(fake.calls)==1
    class Broken(Fake):
        def request(self,*a,**k):self.calls.append(True);raise TimeoutError('private request must not leak')
    broken=Broken()
    with pytest.raises(RuntimeError,match='uncertain|unresolved'):run_augmentation(root,tmp_path/'broken',cfg,broken,model='fake',terms_ref='test',max_requests=50)
    with pytest.raises(RuntimeError,match='uncertain|unresolved'):run_augmentation(root,tmp_path/'broken',cfg,broken,model='fake',terms_ref='test',max_requests=50)
    assert len(broken.calls)==1

def test_missing_scene_stays_pending_and_numeric_persona_change_rejected(tmp_path):
    root=source(tmp_path/'data');cfg=profiles(tmp_path)
    class Bad(Fake):
        def request(self,messages,**kwargs):
            p=json.loads(messages[-1]['content']);self.calls.append(p)
            return dict(content=json.dumps(dict(decision='replace',text='포션 9개' if p['stage']=='persona' else p['text'])),usage={})
    fake=Bad();state=run_augmentation(root,tmp_path/'run',cfg,fake,model='fake',terms_ref='test',max_requests=50)
    assert all(r['status']=='pending' for r in state['rows'] if r['kind']=='fill')
    assert any(r.get('reason')=='protected_content_changed' for r in state['rows'])
    assert not any(c['stage']=='fill' for c in fake.calls)

def test_text_backend_uses_separate_scene_teacher_and_noncausal_input_is_held(tmp_path):
    root=source(tmp_path/'data');cfg=profiles(tmp_path);language=Fake();vision=Fake()
    state=run_augmentation(root,tmp_path/'scene',cfg,language,model='fake',terms_ref='test',max_requests=50,context_provider=context,vision_client=vision,vision_model='fake')
    assert vision.calls and all(c['stage']=='scene' for c in vision.calls)
    assert any(c['stage']=='fill' and c['scene']['summary']=='화면에 작은 캐릭터가 보인다.' for c in language.calls)
    bad=lambda e,t:dict(context(e,t),frame_times=[t+1])
    state=run_augmentation(root,tmp_path/'future',cfg,Fake(),model='fake',terms_ref='test',max_requests=50,context_provider=bad,images=True)
    assert all(r.get('reason')=='noncausal_scene_context' for r in state['rows'] if r['kind']=='fill')

def test_profiles_cli_private_defaults_and_no_side_effect_preview(tmp_path,capsys):
    from legamer.tools.augment_dialogue import main
    assert main(['init','--repo-root',str(tmp_path)])==0
    a,b=init_profiles(tmp_path);v=json.loads(a.read_text('utf8'));v['name']='local-persona';a.write_text(json.dumps(v),encoding='utf8')
    init_profiles(tmp_path);assert json.loads(a.read_text('utf8'))['name']=='local-persona'
    root=source(tmp_path/'data');before={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert main(['plan','--dataset-root',str(root),'--persona',str(a),'--game-hints',str(b)])==0
    assert all(p.read_bytes()==raw for p,raw in before.items())
    stdout=capsys.readouterr().out;assert 'local-persona' not in stdout and '포션' not in stdout

def test_reply_overlay_preserves_user_and_original_reply_tails():
    from legamer.dataset.dialogue_augmentation import overlay_replies
    original=[dict(speaker='user',start_ns=0,end_ns=100,goal_text='instruction'),dict(speaker='self',start_ns=0,end_ns=100,goal_text='raw')]
    new=[dict(speaker='self',start_ns=20,end_ns=40,goal_text='persona')]
    rows=overlay_replies(original,new)
    assert original[0] in rows
    assert [(r['start_ns'],r['end_ns'],r['goal_text']) for r in rows if r['speaker']=='self']==[(0,20,'raw'),(20,40,'persona'),(40,100,'raw')]

    point = dict(speaker='assistant', start_ns=40, end_ns=40, goal_text='at boundary')
    interior = dict(point, start_ns=30, end_ns=30, goal_text='inside')
    later = dict(new[0], start_ns=40, end_ns=60, goal_text='later')
    overlap = dict(new[0], start_ns=25, end_ns=35, goal_text='overlap')
    rows = overlay_replies(original + [point, interior], [later, overlap, *new])
    assert [row for row in rows if row['goal_text'] == 'raw'] == [
        dict(original[1], end_ns=20), dict(original[1], start_ns=60),
    ]
    assert point in rows and interior not in rows and original[0] in rows


def test_joint_trainer_explicit_overlay_trains_reply_and_preserves_user(tmp_path,monkeypatch):
    from test_step10a_dialogue_joint import data,policy
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer
    import legamer.dataset.dialogue_augmentation as aug
    root=tmp_path/'data';eid=data(root,replies=False)
    rows={eid:[dict(episode_id=eid,start_ns=0,end_ns=10**15,goal_text='좋아, 가보자.',speaker='self',source='llm_persona')],
          'heldout_episode':[]}
    monkeypatch.setattr(aug,'load_augmentation_targets',lambda *a:rows)
    t=JointDialogueTrainer(policy(),{'game':root},dialogue_targets=tmp_path/'targets.json',keep_idle_ratio=1.,drop_prob=0.,max_bytes=96)
    assert t.active and 'heldout_episode' not in t.rows['game']
    result=t.train_step(kind='game')
    assert result['action_loss']>0 and result['text_loss']>0 and result['speak_gate_loss']>0

def test_past_dialogue_does_not_cross_train_eval_split(tmp_path,monkeypatch):
    from test_stt_context import source as mic
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.tools.stt_batch import run_batch
    from legamer.dataset.speech_fill import build_speech_fill_plan
    root=tmp_path/'data'
    for eid,origin,split in [('a',1_000_000_000,'train'),('b',32_000_000_000,'eval')]:
        mic(root,eid,origin,samples=480000)
        p=root/'meta/episodes'/f'{eid}.parquet';r=pq.read_table(p).to_pylist()[0];m=json.loads(r['meta_json']);m.update(end_ns=origin+30_000_000_000,split=split);r['meta_json']=json.dumps(m);pq.write_table(pa.Table.from_pylist([r]),p)
    class V:
        def __call__(self,x,c):return [(16000,48000)]
        def close(self):pass
    class S:
        def transcribe_context(self,x):return [dict(start=0.,end=2.,text='이전 발화',words=[dict(start=0.,end=2.,text='이전 발화')])]
        def close(self):pass
    run_batch(root,vad_factory=V,stt_factory=lambda *a:S());build_speech_fill_plan(root)
    plan=plan_augmentation(root,profiles(tmp_path))
    future=[j for j in plan['jobs'] if j['split']=='eval' and j['kind']=='recorded'][0]
    assert future['past_dialogue']==[]

    from legamer.dataset import speech_fill

    sources = {}
    fill_plan = speech_fill.read_speech_fill_plan(root, episode_context=sources)
    fill_plan['candidates'].append(dict(pieces=[dict(episode_id='a'), dict(episode_id='b')]))

    def read_cross_split(_, *, episode_context):
        episode_context.update(sources)
        return fill_plan

    monkeypatch.setattr(speech_fill, 'read_speech_fill_plan', read_cross_split)
    with pytest.raises(ValueError, match='crosses dataset splits'):
        plan_augmentation(root, profiles(tmp_path))

def test_recent_dialogue_matches_full_scan_with_overlaps_and_ties():
    from legamer.dataset.dialogue_augmentation import _attach_past_dialogue

    def job(index, start, end, *, kind='recorded', epoch='session', split='train'):
        return dict(id=str(index), kind=kind, session_epoch=epoch, split=split,
                    start_ns=start, end_ns=end, text=f'utterance {start}', speaker='self')

    jobs = [job(i, i, i + 1) for i in range(14)]
    jobs += [job(14, 2, 18), job(15, 8, 40), job(16, 5, 18),
             job(17, 14, 15, split='eval'), job(18, 15, 16, epoch='other'),
             job(12, 14, 17), job(12, 18, 23, kind='fill'), job(19, 45, 50, kind='fill')]
    jobs.sort(key=lambda row: (row['start_ns'], row['kind'], row['id']))
    expected = [
        [dict(end_ns=row['end_ns'], text=row['text'], speaker=row['speaker'])
         for row in jobs if row['kind'] == 'recorded'
         and row['session_epoch'] == target['session_epoch'] and row['split'] == target['split']
         and row['end_ns'] <= target['start_ns'] and row['id'] != target['id']][-8:]
        for target in jobs
    ]
    _attach_past_dialogue(jobs)
    assert [row['past_dialogue'] for row in jobs] == expected


def test_glossary_correction_edge_cases():
    from legamer.dataset.dialogue_augmentation import correct_with_glossary as fix
    terms=[dict(canonical='물약',aliases=['포션']),dict(canonical='파이어볼',aliases=['파이어 볼'])]
    assert fix('',terms)==dict(text='',reason='no_glossary_hit',edits=[])
    assert fix('포션 3개',[])==dict(text='포션 3개',reason='no_glossary',edits=[])
    hit=fix('포션 3개 먹지 마',terms)
    assert hit['text']=='물약 3개 먹지 마' and hit['reason']=='glossary_applied' and hit['edits']==[dict(alias='포션',canonical='물약',word_index=0)]
    assert fix('포션을 15개 말고 5개',terms)==dict(text='포션을 15개 말고 5개',reason='no_glossary_hit',edits=[])
    assert fix('지금 파이어 볼 F2 말고 F12',terms)['text']=='지금 파이어볼 F2 말고 F12'
    assert fix('파이어 볼트',terms)['reason']=='no_glossary_hit'

def test_glossary_ambiguous_aliases_stay_pending():
    from legamer.dataset.dialogue_augmentation import correct_with_glossary as fix
    cases=[([dict(canonical='물약',aliases=['포션']),dict(canonical='포션병',aliases=['포션'])],'multiple_canonical'),
           ([dict(canonical='방패',aliases=['방패막']),dict(canonical='방패등',aliases=['방패'])],'is_canonical'),
           ([dict(canonical='이거다',aliases=['이거'])],'common_word'),
           ([dict(canonical='상자',aliases=['박스'],context_dependent=True)],'context_dependent')]
    for terms,why in cases:
        text={'multiple_canonical':'포션 줘','is_canonical':'방패 아니라 방패등','common_word':'이거 열어','context_dependent':'박스 열어'}[why]
        out=fix(text,terms);assert out['text'] is None and out['reason']=='glossary_ambiguous' and why in out['edits'][0]['why']

def test_glossary_never_respells_heldout_harmful_cases():
    from legamer.dataset.dialogue_augmentation import correct_with_glossary as fix
    terms=[dict(canonical='방패',aliases=['방어구']),dict(canonical='레드라이트',aliases=['붉은빛'])]
    for text in ['방패부터 말고 방패등 쪽부터','레더라이트 켜고 오른쪽','설커 상자 열지 말고']:
        assert fix(text,terms)==dict(text=text,reason='no_glossary_hit',edits=[])

def test_glossary_profile_schema(tmp_path):
    a,b=init_profiles(tmp_path)
    def load(terms):
        v=json.loads(b.read_text('utf8'));v['terms']=terms;b.write_text(json.dumps(v,ensure_ascii=False),encoding='utf8');return load_profiles(a,b)
    flagged=[dict(canonical='상자',aliases=['박스'],context_dependent=True)]
    assert load(flagged)['hints']['terms']==flagged
    for bad in [dict(canonical='상자',aliases=['박스'],context_dependent='yes'),dict(canonical='상자',aliases=[' 박스']),dict(canonical='상자',aliases=['큰  박스']),
                dict(canonical='물약 9개',aliases=['포션 3개']),dict(canonical='좌표 36 128',aliases=['좌표 128 36']),dict(canonical='배율 5.1',aliases=['배율 1.5'])]:
        with pytest.raises(ValueError,match='glossary'):load([bad])
    same=[dict(canonical='물약 3개',aliases=['포션 3개']),dict(canonical='위치 128 36',aliases=['좌표 128 36']),dict(canonical='확대 1.5',aliases=['배율 1.5'])];assert load(same)['hints']['terms']==same

def test_glossary_multiword_alias_with_direction_or_negation_stays_pending():
    from legamer.dataset.dialogue_augmentation import correct_with_glossary as fix
    terms=[dict(canonical='왼쪽 문',aliases=['오른쪽 문']),dict(canonical='들어가',aliases=['들어가지 마']),dict(canonical='파이어볼',aliases=['파이어 볼'])]
    for text in ['오른쪽 문 열어','거기 들어가지 마']:
        out=fix(text,terms);assert out['text'] is None and out['reason']=='glossary_ambiguous' and out['edits'][0]['why']==['common_word']
    assert fix('파이어 볼 써',terms)['text']=='파이어볼 써'

def test_run_uses_glossary_not_model_for_correction_and_keeps_raw(tmp_path):
    root=source(tmp_path/'data');a,b=init_profiles(tmp_path)
    def cfg(terms):
        v=json.loads(b.read_text('utf8'));v['terms']=terms;b.write_text(json.dumps(v,ensure_ascii=False),encoding='utf8');return load_profiles(a,b)
    fake=Fake();state=run_augmentation(root,tmp_path/'hit',cfg([dict(canonical='물약',aliases=['포션'])]),fake,model='fake',terms_ref='test',max_requests=50)
    assert fake.calls and all(c['stage']=='persona' for c in fake.calls)
    row=next(r for r in state['rows'] if r['kind']=='recorded' and r['text']=='포션 3개')
    assert row['corrected_text']=='물약 3개' and row['correction']['reason']=='glossary_applied' and row['status']=='proposed'
    assert any(c['text']=='물약 3개' for c in fake.calls)
    fake=Fake();state=run_augmentation(root,tmp_path/'held',cfg([dict(canonical='물약',aliases=['포션']),dict(canonical='포션병',aliases=['포션'])]),fake,model='fake',terms_ref='test',max_requests=50)
    row=next(r for r in state['rows'] if r['kind']=='recorded' and r['text']=='포션 3개')
    assert row['status']=='pending' and row['reason']=='glossary_ambiguous' and row['corrected_text'] is None and row['persona_text'] is None
    assert not any(c['text']=='포션 3개' for c in fake.calls)
    other=next(r for r in state['rows'] if r['kind']=='recorded' and r['text']!='포션 3개')
    assert other['corrected_text']==other['text'] and other['correction']['reason']=='no_glossary_hit'

def test_cli_remote_requires_opt_in_and_never_forwards_default_deepseek_key(tmp_path,monkeypatch):
    from legamer.tools.augment_dialogue import main
    import legamer.llm_client as transport
    root=source(tmp_path/'data');a,b=init_profiles(tmp_path);keys=[]
    def factory(url,model,api_key=None,**kwargs):keys.append(api_key);return Fake()
    monkeypatch.setattr(transport,'OpenAICompatClient',factory)
    monkeypatch.setenv('DEEPSEEK_API_KEY','do-not-forward-to-another-host')
    argv=['run','--dataset-root',str(root),'--run-dir',str(tmp_path/'run'),'--provider','compatible','--base-url','https://example.invalid','--model','fake','--persona',str(a),'--game-hints',str(b),'--max-requests','50','--terms-ref','fake-test-only']
    with pytest.raises(SystemExit):main(argv)
    assert not keys
    assert main(argv+['--allow-remote'])==0 and keys==[None]
