"""Real CPU joint updates, native text stream, legacy goals and checkpoint isolation."""
from pathlib import Path
import json,sys,subprocess
import numpy as np
import pytest
from legamer.dataset.dialogue import ChatMessage,ChatConversation,DialogueDataset,format_chat_bytes,load_dialogue_jsonl,END_TURN
from legamer.dataset.voice_goals import DialogueTimeline,GoalSegment,write_episode_goals,read_episode_goals,resolve_dialogue_for_tick,resolve_goal_for_tick


def policy():
    from legamer.adapters.rest import synthetic_demo_components
    return synthetic_demo_components()[0]


def data(root,*,replies=True):
    from test_step9f_quality_feedback import record
    eid=record(root)
    if replies:
        write_episode_goals(root,eid,[GoalSegment(eid,0,10**15,'Click red.','manual_timeline'),GoalSegment(eid,0,10**15,'Okay.','manual_timeline',speaker='assistant')])
    return eid


def chat_file(path):
    path.write_text(json.dumps(dict(messages=[dict(role='user',content='Hi'),dict(role='assistant',content='Hello')]))+'\n',encoding='utf8');return path


def test_imports_are_lazy_and_core_data_has_no_torch():
    repo=Path(__file__).resolve().parents[1]
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.dialogue,legamer.dataset.voice_goals,legamer.adapters.dialogue_lora,legamer.adapters.dialogue_trainer;assert 'torch' not in sys.modules and 'PyQt5' not in sys.modules and 'PySide6' not in sys.modules"
    p=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True);assert p.returncode==0,p.stderr


def test_audio_opt_in_preserves_silent_policy_and_backpropagates(tmp_path):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.dataset.window import LeGamerWindowDataset
    from hnets.model import HierarchicalHNetLM

    torch.set_num_threads(1)
    plain = policy()
    enabled = HNetBCPolicy(HierarchicalHNetLM(plain.lm.cfg), with_audio=True,
                           audio_cfg={'d_lv1': 32, 'd_lv2': 48, 'head_dim': 16,
                                      'enc_layers_lv1': 1, 'enc_layers_lv2': 1})
    missing, unexpected = enabled.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(name.startswith('audio_') for name in missing)
    data(tmp_path)
    sample = LeGamerWindowDataset(tmp_path, split='train')[0]
    plain.eval()
    enabled.eval()
    with torch.no_grad():
        ref = plain.features(sample)[0]
        actual = enabled.features(dict(sample, audio=None))[0]
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    enabled.reset_memory()
    mel = torch.randn(1, 32, 80, requires_grad=True)
    actual = enabled.features(dict(sample, audio=mel))[0]
    assert not torch.equal(actual, ref)
    actual.square().mean().backward()
    assert mel.grad is not None and mel.grad.abs().sum() > 0
    assert enabled.audio_adapter.proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('outcome,reward,expected', [(None,0.,1.), ('win',1.,3.), ('loss',-1.,0.)])
def test_game_dialogue_feedback_weights(tmp_path, outcome, reward, expected):
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer
    from legamer.dataset.feedback import FeedbackEvent, write_episode_feedback
    eid = data(tmp_path)
    if outcome is not None:
        write_episode_feedback(tmp_path, eid, [FeedbackEvent(eid,0,'posthoc',reward,event_tag='episode_summary',outcome=outcome)])
    trainer = JointDialogueTrainer(policy(), tmp_path, dialogue_feedback=True)
    result = trainer.train_step(kind='game')
    assert result['dialogue_weight'] == expected


def test_dialogue_feedback_cache_preserves_full_grid_and_reuses_beta(tmp_path, monkeypatch):
    from legamer.adapters import dialogue_trainer, rl_finetune
    from legamer.dataset.feedback import FeedbackEvent, compute_tick_weights, write_episode_feedback

    eid = data(tmp_path)
    dataset = dialogue_trainer.JointDialogueTrainer(policy(), tmp_path).game.datasets
    dataset = next(iter(dataset.values()))
    signals = dataset.episodes[eid]['signals']
    events = [
        FeedbackEvent(eid, 3_000_000_000, 'hotkey', 1., window_ms=250),
        FeedbackEvent(eid, 6_000_000_000, 'posthoc', 0., outcome='win', event_tag='episode_summary'),
    ]
    write_episode_feedback(tmp_path, eid, events)
    monkeypatch.setattr(dialogue_trainer, '_MIN_DIALOGUE_FEEDBACK_TICKS', 1)
    load = dialogue_trainer._dialogue_episode_weights
    reference = compute_tick_weights(signals, events)
    advantages = rl_finetune.compute_episode_advantages(signals, events)
    np.testing.assert_array_equal(load(dataset, eid, use_feedback=True, advantage_beta=.3),
                                  reference*np.exp(np.clip(.3*advantages, -3., 3.)))

    compute = rl_finetune._advantages_for_times
    calls = []

    def track(*args, **kwargs):
        calls.append(True)
        return compute(*args, **kwargs)

    monkeypatch.setattr(rl_finetune, '_advantages_for_times', track)
    np.testing.assert_array_equal(load(dataset, eid, use_feedback=True, advantage_beta=.6),
                                  reference*np.exp(np.clip(.6*advantages, -3., 3.)))
    assert not calls

    entry = tmp_path/'.dialogue-feedback-cache'/f'{eid}.arrow'
    entry.write_bytes(b'corrupt')
    load(dataset, eid, use_feedback=True, advantage_beta=.6)
    assert len(calls) == 1

    write_episode_feedback(tmp_path, eid, events[:1])
    load(dataset, eid, use_feedback=True, advantage_beta=.6)
    assert len(calls) == 2
    dataset.episodes[eid]['stack_signal_sha'] = 'another-signal-snapshot'
    load(dataset, eid, use_feedback=True, advantage_beta=.6)
    assert len(calls) == 3
    write_episode_feedback(tmp_path, eid, [])
    assert load(dataset, eid, use_feedback=True, advantage_beta=.6) is None
    assert load(dataset, eid, use_feedback=True, advantage_beta=.6) is None
    assert len(calls) == 3


def test_legacy_parquet_and_cross_speaker_overlap(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root=tmp_path/'data';eid=data(root,replies=False);folder=root/'goals';folder.mkdir()
    row=dict(episode_id=eid,start_ns=0,end_ns=20,goal_text='legacy',source='manual_timeline',confidence=None,audio_relpath=None)
    pq.write_table(pa.Table.from_pylist([row]),folder/f'{eid}.parquet')
    rows=read_episode_goals(root,eid);assert rows[0]['speaker']=='user' and resolve_goal_for_tick(1,rows)=='legacy'
    spans=[GoalSegment(eid,0,20,'user only','manual_timeline'),GoalSegment(eid,0,20,'thinking','manual_timeline',speaker='self'),GoalSegment(eid,0,10,'reply','manual_timeline',speaker='assistant')]
    write_episode_goals(root,eid,spans);rows=read_episode_goals(root,eid)
    assert resolve_dialogue_for_tick(1,rows)==dict(user_goal='user only',reply_text='reply',reply_speaker='assistant')
    assert resolve_dialogue_for_tick(10,rows)['reply_speaker']=='self' and resolve_goal_for_tick(20,rows,'fallback')=='fallback'
    with pytest.raises(ValueError,match='overlapping'):write_episode_goals(root,eid,[spans[0],GoalSegment(eid,1,3,'bad','manual_timeline')])
    assert read_episode_goals(root,eid)==rows


def test_dialogue_selection_keeps_input_order_on_ties_and_half_open_spans():
    rows = [
        GoalSegment('episode', 5, 15, 'first user', 'manual_timeline'),
        dict(start_ns=0, end_ns=20, goal_text='legacy user'),
        dict(start_ns=5, end_ns=16, goal_text='second user', speaker='user'),
        dict(start_ns=2, end_ns=10, goal_text='reply', speaker='assistant'),
        dict(start_ns=7, end_ns=20, goal_text='thinking', speaker='self'),
        dict(start_ns=2, end_ns=10, goal_text='second reply', speaker='assistant'),
        dict(start_ns=8, end_ns=20, goal_text='ignored', speaker='other'),
    ]
    timeline = DialogueTimeline(iter(rows))
    for tick, user, reply, speaker in [
        (-1, 'fallback', '', None),
        (0, 'legacy user', '', None),
        (2, 'legacy user', 'reply', 'assistant'),
        (5, 'first user', 'reply', 'assistant'),
        (8, 'first user', 'reply', 'assistant'),
        (10, 'first user', 'thinking', 'self'),
        (15, 'second user', 'thinking', 'self'),
        (16, 'legacy user', 'thinking', 'self'),
        (20, 'fallback', '', None),
    ]:
        expected = dict(user_goal=user, reply_text=reply, reply_speaker=speaker)
        assert resolve_dialogue_for_tick(tick, iter(rows), fallback_goal='fallback') == expected
        assert resolve_dialogue_for_tick(tick, timeline, fallback_goal='fallback') == expected
        assert resolve_goal_for_tick(tick, iter(rows), 'fallback') == user
        assert resolve_goal_for_tick(tick, timeline, 'fallback') == user


def test_chat_validation_masks_and_utf8_truncation(tmp_path):
    path=chat_file(tmp_path/'chat.jsonl');dataset=DialogueDataset(path,max_bytes=60);row=dataset[0]
    raw=b'[USER] Hi'+END_TURN.encode()+b'[ASSISTANT] Hello'+END_TURN.encode()
    assert np.array_equal(row['input_ids'],list(raw[:-1]))
    first=len(b'[USER] Hi'+END_TURN.encode()+b'[ASSISTANT] ')-1
    assert not row['assistant_mask'][:first].any() and row['assistant_mask'][first:].all() and (row['target_ids'][:first]==-100).all()
    row['input_ids'][:]=0;assert dataset[0]['input_ids'][0]==ord('[')
    messages=(ChatMessage('user','가'),ChatMessage('assistant','안녕하세요'))
    for budget in range(37,45):
        truncated=format_chat_bytes(messages,max_bytes=budget);assert len(truncated['input_ids'])<=budget
        source=bytes(truncated['input_ids']) if truncated['input_ids'].dtype==np.uint8 else bytes(truncated['input_ids'].tolist())
        # Last input can end before the last byte; reconstructed L+1 prefix must be UTF8.
        final=int(truncated['target_ids'][-1]);(source+bytes([final])).decode('utf8')
    for bad in ('','\n','{}','{"messages":[]}','{"messages":[{"role":"tool","content":"x"}]}','not json'):
        path.write_text(bad,encoding='utf8')
        with pytest.raises(ValueError):load_dialogue_jsonl(path)
    with pytest.raises(ValueError,match='no assistant'):format_chat_bytes((ChatMessage('user','a very long prompt'),ChatMessage('assistant','yes')),max_bytes=5)


def test_compact_chat_samples_preserve_targets_and_mutation_isolation(tmp_path):
    path = tmp_path/'multilingual.jsonl'
    rows = [
        [{'role': 'user', 'content': '3시 가지 마'}, {'role': 'assistant', 'content': '了解🙂'}],
        [{'role': 'assistant', 'content': '좋아'}, {'role': 'user', 'content': 'Finally?'}],
    ]
    path.write_text(''.join(json.dumps({'messages': row}, ensure_ascii=False)+'\n' for row in rows),
                    encoding='utf8')
    data = DialogueDataset(path, max_bytes=43)
    assert len(data) == len(rows)
    for i, conversation in enumerate(load_dialogue_jsonl(path)):
        expected = format_chat_bytes(conversation.messages, max_bytes=43)
        sample = data[i-len(rows)]
        for key, values in expected.items():
            assert sample[key].dtype == values.dtype
            np.testing.assert_array_equal(sample[key], values)
            sample[key][:] = 0
            np.testing.assert_array_equal(data[i][key], values)


def test_format_chat_rejects_invalid_utf8_beyond_budget():
    for messages in (
        (ChatMessage('assistant', '응🙂' * 100 + '\ud800'),),
        (ChatMessage('assistant', '응🙂' * 100), ChatMessage('user', '\ud800')),
    ):
        with pytest.raises(UnicodeEncodeError):
            format_chat_bytes(messages, max_bytes=32)


def test_zero_lora_equivalence_and_keep_grad_after_trainer_freeze():
    import torch
    from legamer.adapters.dialogue_lora import LoRALinear,attach_dialogue_lora,freeze_lm_base_keep_lora
    base=torch.nn.Linear(7,5);x=torch.randn(2,7);expected=base(x).detach().clone();wrapper=LoRALinear(base)
    assert torch.equal(expected,wrapper(x)) and not base.weight.requires_grad and wrapper.in_features==7
    actor=policy();before={k:v.clone() for k,v in actor.lm.state_dict().items()};attach_dialogue_lora(actor)
    actor.lm.requires_grad_(False);freeze_lm_base_keep_lora(actor)
    assert all(p.requires_grad==n.endswith(('.lora_A','.lora_B')) for n,p in actor.lm.named_parameters())
    assert all(torch.equal(v,actor.lm.state_dict()[k.replace('lm_head.','lm_head.base.')]) for k,v in before.items())


def test_joint_updates_native_context_base_frozen_and_reload(tmp_path,monkeypatch):
    import torch
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer,load_joint_checkpoint
    from legamer.adapters.dialogue_lora import extract_lora_state_dict,freeze_lm_base_keep_lora
    root=tmp_path/'data';data(root);actor=policy();before={k:v.clone() for k,v in actor.lm.state_dict().items()}
    from legamer.adapters.trainer import MixedGameTrainer

    init_game = MixedGameTrainer.__init__
    finalized = {}

    def capture_sampler(self, *args, **kwargs):
        init_game(self, *args, **kwargs)
        finalized.update(games=self.mixed.games, probabilities=self.mixed.probabilities,
                         ordered=[ref for refs in self.mixed.games.values() for ref in refs])

    with monkeypatch.context() as patch:
        patch.setattr(MixedGameTrainer, '__init__', capture_sampler)
        trainer=JointDialogueTrainer(actor,{'game':root},dialogue_jsonl=chat_file(tmp_path/'chat.jsonl'),dialogue_ratio=.5,keep_idle_ratio=1.,drop_prob=0.,max_bytes=96)
    assert trainer.game.mixed.games is finalized['games']
    assert trainer.game.mixed.probabilities is finalized['probabilities']
    assert trainer.references == finalized['ordered']
    learned={k:v.clone() for k,v in actor.learned_state_dict().items()};lora=extract_lora_state_dict(actor);original=actor.session.consume_text;contexts=[]
    def consume(*a,**kw):contexts.append(bool((actor.session.center_state or {}).get('has_vision',False)));return original(*a,**kw)
    monkeypatch.setattr(actor.session,'consume_text',consume)
    lookups=[]
    resolve = DialogueTimeline.resolve

    def count_lookup(self, tick_ns, **kwargs):
        lookups.append(tick_ns)
        return resolve(self, tick_ns, **kwargs)

    monkeypatch.setattr(DialogueTimeline, 'resolve', count_lookup)
    rows=[trainer.train_step(kind=kind) for kind in ('game','chat','game','chat')]
    assert len(lookups)==2
    assert trainer._cached_game_reply.cache_info().hits == 1
    assert trainer._cached_game_reply.cache_info().misses == 1
    assert all(np.isfinite(row[key]) for row in rows for key in ('loss','action_loss','recon_loss','speak_gate_loss','text_loss'))
    assert rows[0]['action_loss']>0 and rows[0]['text_loss']>0 and rows[0]['speak_gate_loss']>0 and rows[1]['action_loss']==rows[1]['recon_loss']==0
    assert True in contexts and False in contexts
    for prefix in ('vision.','action.','speak_gate.'):
        assert any(not torch.equal(v,actor.learned_state_dict()[k]) for k,v in learned.items() if k.startswith(prefix)),prefix
    assert any(not torch.equal(v,extract_lora_state_dict(actor)[k]) for k,v in lora.items())
    assert all(torch.equal(v,actor.lm.state_dict()[k.replace('lm_head.','lm_head.base.')]) for k,v in before.items())
    assert all(not p.requires_grad and p.grad is None for n,p in actor.lm.named_parameters() if not n.endswith(('.lora_A','.lora_B')))
    saved=trainer.save_checkpoint(tmp_path/'joint.pt');payload=torch.load(saved,weights_only=True);assert not any(k.startswith('lm.') for k in payload['learned']) and set(payload['lora'])=={'lm_head.lora_A','lm_head.lora_B'}
    restored=policy();load_joint_checkpoint(restored,saved)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in actor.state_dict().items())
    continued=JointDialogueTrainer(restored,{'game':root},dialogue_jsonl=tmp_path/'chat.jsonl',dialogue_ratio=.5,keep_idle_ratio=1.,drop_prob=0.)
    assert continued.train_step(kind='chat')['skipped']==0
    from legamer.adapters import dialogue_lora
    monkeypatch.setattr(dialogue_lora,'compute_text_ar_loss',lambda *a,**kw:next(actor.parameters()).sum()*float('nan'))
    with pytest.raises(ValueError,match='nonfinite'):trainer.train_step(kind='chat')
    with pytest.raises(ValueError,match='nonfinite'):trainer.save_checkpoint(tmp_path/'bad.pt')
    assert not (tmp_path/'bad.pt').exists()


def test_game_reply_cache_keys_keep_exact_utf8_mask_and_bypass_large_inputs(tmp_path):
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer

    data(tmp_path)
    trainer = JointDialogueTrainer(policy(), tmp_path, max_bytes=88)
    prompt = '왼쪽 문을 열어. Open it.'
    reply = '알겠어. 左のドアを開けるよ。' * 5

    def verify(p, r):
        actual = trainer._game_reply_bytes(p, r)
        expected = format_chat_bytes((ChatMessage('user', p), ChatMessage('assistant', r)), max_bytes=trainer.max_bytes)
        for field in expected:
            np.testing.assert_array_equal(actual[field], expected[field])
        return actual

    first = verify(prompt, reply)
    assert verify(prompt, reply) is first
    assert verify('다른 지시', reply) is not first
    assert verify(prompt, '다른 대사') is not first
    trainer.max_bytes = 89
    assert verify(prompt, reply) is not first
    sizes = trainer._cached_game_reply.cache_info()
    assert sizes.hits == 1 and sizes.misses == 4

    trainer.max_bytes = 4096
    verify(prompt, reply)
    trainer.max_bytes = 89
    verify(prompt, reply * 100)
    assert trainer._cached_game_reply.cache_info() == sizes
    with pytest.raises(UnicodeEncodeError):
        trainer._game_reply_bytes(prompt, reply + chr(0xd800))


def test_game_only_delegates_identically_and_chat_never_calls_vision(tmp_path,monkeypatch):
    import torch
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer
    root=tmp_path/'data';data(root,replies=False);a=policy();b=policy()
    ordinary=MixedGameTrainer(a,{'game':root},keep_idle_ratio=1.,drop_prob=0.)
    joint=JointDialogueTrainer(b,{'game':root},keep_idle_ratio=1.,drop_prob=0.)
    assert not joint.active and not hasattr(b,'speak_gate')
    torch.manual_seed(99);one=ordinary.train_step();torch.manual_seed(99);two=joint.train_step();assert one==two
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    active=JointDialogueTrainer(b,{'game':root},dialogue_jsonl=chat_file(tmp_path/'chat.jsonl'),dialogue_ratio=1.,keep_idle_ratio=1.,drop_prob=0.)
    def forbidden(*a,**kw):raise AssertionError('chat must not encode vision')
    monkeypatch.setattr(b,'features',forbidden);assert active.train_step()['kind']=='chat'


def test_inactive_joint_trainer_keeps_voice_goal_and_loads_once(tmp_path, monkeypatch):
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer

    eid = data(tmp_path, replies=False)
    write_episode_goals(tmp_path, eid, [GoalSegment(eid, 0, 10**15, 'Click red.', 'manual_timeline')])
    original = Path.read_bytes
    reads = []

    def track(path):
        if path == tmp_path / 'goals' / f'{eid}.parquet':
            reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, 'read_bytes', track)
    trainer = JointDialogueTrainer(policy(), tmp_path, use_voice_goals=True, seed=11,
                                   keep_idle_ratio=1., drop_prob=0.)
    assert not trainer.active and len(reads) == 1
    _, sample = trainer.game._next_sample()
    assert sample['voice_dialogue']['user_goal'] == 'Click red.'
    assert sample['voice_dialogue']['reply_text'] == ''


def test_joint_gradscaler_skip_allows_next_update(tmp_path):
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer

    class SkippingScaler:
        value = 32.

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def get_scale(self):
            return self.value

        def step(self, optimizer):
            if self.value == 16.:
                optimizer.step()

        def update(self):
            self.value = 16.

    root = tmp_path / 'data'
    data(root)
    trainer = JointDialogueTrainer(policy(), {'game': root}, keep_idle_ratio=1., drop_prob=0.)
    trainer.game.scaler = SkippingScaler()
    assert trainer.train_step(kind='game')['skipped'] == 1
    with pytest.raises(ValueError, match='refusing nonfinite checkpoint'):
        trainer.save_checkpoint(tmp_path / 'skipped.pt')
    assert trainer.train_step(kind='game')['skipped'] == 0
    assert trainer.save_checkpoint(tmp_path / 'resumed.pt').is_file()


def test_inference_silence_forced_reply_byte_budget_and_zero_mask(tmp_path):
    import torch
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer
    from legamer.adapters.dialogue_lora import predict_with_dialogue,compute_text_ar_loss
    root=tmp_path/'data';data(root);actor=policy();trainer=JointDialogueTrainer(actor,{'game':root},keep_idle_ratio=1.,drop_prob=0.)
    actor.eval();sample=trainer.game._next_sample(reference=trainer.references[0])[1]
    with torch.no_grad():trainer.speak_gate.proj.weight.zero_();trainer.speak_gate.proj.bias.fill_(-100.)
    actor.reset_memory('discontinuity');step,reply,prob=predict_with_dialogue(actor,sample,speak_gate=trainer.speak_gate);assert reply=='' and prob<.5
    actor.reset_memory('discontinuity');_,reply,_=predict_with_dialogue(actor,sample,speak_gate=trainer.speak_gate,force_reply=True,max_new_bytes=7);assert len(reply.encode('utf8'))<=7
    actor.reset_memory('discontinuity');loss=compute_text_ar_loss(actor,[65,66],[-100,-100]);assert torch.isfinite(loss) and float(loss.detach())==0


def test_actual_cpu_demo_cli(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    p=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(repo/'scripts/train_joint_dialogue.py'),'--demo-synthetic','--steps','2','--out-dir',str(tmp_path/'cli')],capture_output=True,text=True,encoding='utf8',timeout=120)
    assert p.returncode==0,p.stderr
    result=json.loads(p.stdout.splitlines()[-1]);assert result['base_lm_frozen'] and {r['kind'] for r in result['metrics']}=={'game','chat'} and Path(result['checkpoint']).is_file()


def test_pre_attached_projection_lora_checkpoint_preserves_targets(tmp_path):
    import torch
    from legamer.adapters.dialogue_lora import attach_dialogue_lora,extract_lora_state_dict
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer,load_joint_checkpoint
    root=tmp_path/'data';data(root,replies=False);actor=policy()
    attach_dialogue_lora(actor,target_names=('lm_head','body.up_proj'))
    trainer=JointDialogueTrainer(actor,{'game':root},dialogue_jsonl=chat_file(tmp_path/'chat.jsonl'),dialogue_ratio=.5,keep_idle_ratio=1.,drop_prob=0.,max_bytes=96)
    assert trainer.optimizer is trainer.game.optimizer
    assert trainer.train_step(kind='chat')['skipped']==0
    path=trainer.save_checkpoint(tmp_path/'projection.pt');other=policy();load_joint_checkpoint(other,path)
    assert all(torch.equal(value,extract_lora_state_dict(other)[key]) for key,value in extract_lora_state_dict(actor).items())
    assert other.lm.body.up_proj.lora_B.requires_grad


def test_dialogue_source_hash_rechecks_same_stat_change_and_load_race(tmp_path, monkeypatch):
    import os
    from legamer.dataset import aligned_label_cache, dialogue
    from legamer.tools import stt_model_hash

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent corpus digest requires fixed Windows NTFS')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(dialogue, '_CHAT_CACHE_MIN_BYTES', 1)
    monkeypatch.setattr(dialogue, '_CHAT_HASH_MIN_BYTES', 1)
    path = tmp_path/'chat.jsonl'
    row = {'messages': [{'role': 'user', 'content': '문을 열어?'}, {'role': 'assistant', 'content': '왼쪽으로 가'}]}
    first = (json.dumps(row, ensure_ascii=False) + '\n').encode()
    second = first.replace('왼'.encode(), '오'.encode())
    path.write_bytes(first)
    full_hash = stt_model_hash.file_sha256
    reads = []

    def trace(path):
        reads.append(path)
        return full_hash(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', trace)
    expected = DialogueDataset(path)[0]
    warm = DialogueDataset(path)[0]
    assert reads == [path]
    for key in expected:
        np.testing.assert_array_equal(warm[key], expected[key])

    def rewrite(payload):
        before = path.stat()
        path.write_bytes(payload)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = path.stat()
        assert (before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns)

    rewrite(second)
    changed = DialogueDataset(path)[0]
    assert reads == [path, path]
    assert not np.array_equal(changed['target_ids'], expected['target_ids'])
    np.testing.assert_array_equal(changed['assistant_mask'], expected['assistant_mask'])
    result_cache = aligned_label_cache.load_or_compile

    def mutate_on_hit(*args):
        table = result_cache(*args)
        rewrite(first)
        return table

    monkeypatch.setattr(aligned_label_cache, 'load_or_compile', mutate_on_hit)
    with pytest.raises(ValueError, match='dialogue JSONL changed during loading'):
        DialogueDataset(path)


def test_dialogue_dataset_arrow_cache_preserves_cjk_truncation_and_rebuilds(tmp_path, monkeypatch):
    from legamer.dataset import dialogue

    path = tmp_path / 'chat.jsonl'
    rows = [
        {'messages': [{'role': 'user', 'content': '다음은?'}, {'role': 'assistant', 'content': answer}]}
        for answer in ('왼쪽へ！ 숫자 245', '日本語の文と 한국어', '오른쪽으로 가지 마')
    ]

    def write_rows():
        path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf8')

    def equal(dataset, expected):
        assert len(dataset) == len(expected)
        for index, sample in enumerate(expected):
            for key, values in sample.items():
                np.testing.assert_array_equal(dataset[np.int64(index)][key], values)

    write_rows()
    conversations = load_dialogue_jsonl(path)
    budget = 40
    expected = [format_chat_bytes(row.messages, max_bytes=budget) for row in conversations]
    monkeypatch.setattr(dialogue, '_CHAT_CACHE_MIN_BYTES', 1)
    equal(DialogueDataset(path, max_bytes=budget), expected)
    cache, = (tmp_path/'.dialogue-cache').glob('*.arrow')
    with monkeypatch.context() as warm:
        def unexpected(_):
            pytest.fail('cache hit reparsed dialogue JSONL')
        warm.setattr(dialogue, '_iter_dialogue_lines', unexpected)
        dataset = DialogueDataset(path, max_bytes=budget)
        equal(dataset, expected)
        dataset[0]['assistant_mask'][:] = False
        equal(dataset, expected)

    cache.write_bytes(b'corrupt')
    equal(DialogueDataset(path, max_bytes=budget), expected)
    other_budget = budget + 5
    other = [format_chat_bytes(row.messages, max_bytes=other_budget) for row in conversations]
    equal(DialogueDataset(path, max_bytes=other_budget), other)
    assert list((tmp_path/'.dialogue-cache').glob('*.arrow')) == [cache]

    rows[0]['messages'][1]['content'] = '違う答えと 바뀐 응답'
    write_rows()
    changed = [format_chat_bytes(row.messages, max_bytes=other_budget) for row in load_dialogue_jsonl(path)]
    equal(DialogueDataset(path, max_bytes=other_budget), changed)

    path.write_text('{}\n', encoding='utf8')
    with pytest.raises(ValueError, match='invalid dialogue JSONL line1'):
        DialogueDataset(path, max_bytes=other_budget)
