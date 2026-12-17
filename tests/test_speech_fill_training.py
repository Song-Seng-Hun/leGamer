"""Pending annotation changes only speech supervision, using real CPU losses."""
import numpy as np
import pytest

def pending_doc():
    return dict(candidates=[dict(pieces=[dict(episode_id='unused',start_ns=0,end_ns=10**15)])])

def test_index_matches_plan_lookup_across_piece_boundaries():
    from legamer.dataset.speech_fill import SpeechFillIndex, pending_at

    spans = [('a', 10, 20), ('a', 3, 7), ('a', 5, 6), ('a', 7, 9),
             ('b', 8, 14), ('a', 18, 25), ('a', 29, 29)]
    pieces = [dict(episode_id=episode, start_ns=start, end_ns=end) for episode, start, end in spans]
    plan = dict(candidates=[dict(pieces=pieces[:3]), dict(pieces=pieces[3:])])
    index = SpeechFillIndex(plan)
    for episode in ('a', 'b', 'unknown'):
        for tick in range(32):
            assert index.pending_at(episode, tick) == pending_at(plan, episode, tick)
    assert not SpeechFillIndex(dict(candidates=[])).pending_at('a', 0)


def test_mixed_sample_optional_pending_metadata(tmp_path,monkeypatch):
    from test_step10a_dialogue_joint import data,policy
    from legamer.adapters.trainer import MixedGameTrainer
    import legamer.dataset.speech_fill as fill
    root=tmp_path/'data';eid=data(root,replies=False);doc=pending_doc();doc['candidates'][0]['pieces'][0]['episode_id']=eid
    monkeypatch.setattr(fill,'read_speech_fill_plan',lambda root, *, _training_cache:doc)
    t=MixedGameTrainer(policy(),{'g':root},keep_idle_ratio=1.,drop_prob=0.,stateful=False)
    _,sample=t._next_sample();assert sample['speech_fill_pending'] is True
    monkeypatch.setattr(fill,'read_speech_fill_plan',lambda root, *, _training_cache:dict(candidates=[]))
    empty=MixedGameTrainer(policy(),{'g':root},keep_idle_ratio=1.,drop_prob=0.,stateful=False)
    assert empty._next_sample()[1]['speech_fill_pending'] is False
    monkeypatch.setattr(fill,'read_speech_fill_plan',lambda root, *, _training_cache:None)
    old=MixedGameTrainer(policy(),{'g':root},keep_idle_ratio=1.,drop_prob=0.,stateful=False)
    assert 'speech_fill_pending' not in old._next_sample()[1]

@pytest.mark.parametrize('reply',[False,True])
def test_joint_pending_masks_empty_gate_but_real_reply_wins(tmp_path,monkeypatch,reply):
    from test_step10a_dialogue_joint import data,policy,chat_file
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer
    import legamer.dataset.speech_fill as fill
    root=tmp_path/'data';eid=data(root,replies=reply);doc=pending_doc();doc['candidates'][0]['pieces'][0]['episode_id']=eid
    monkeypatch.setattr(fill,'read_speech_fill_plan',lambda root, *, _training_cache:doc)
    t=JointDialogueTrainer(policy(),{'g':root},dialogue_jsonl=chat_file(tmp_path/'chat.jsonl'),dialogue_ratio=.5,keep_idle_ratio=1.,drop_prob=0.,max_bytes=96)
    result=t.train_step(kind='game')
    assert result['action_loss']>0
    if reply:assert result['speak_gate_loss']>0 and result['text_loss']>0
    else:assert result['speak_gate_loss']==0 and result['text_loss']==0

def test_unified_pending_skips_empty_stop_target_preserves_real_text_and_action():
    import torch
    from test_unified_haru import policy,sample
    p=policy().eval();s=sample()
    from legamer.core.action import ActionStep
    s.update(target_steps=tuple(ActionStep(str(i),i*50) for i in range(4)),action_loss_mask=np.ones(4,dtype=bool))
    p.reset_memory('discontinuity');before=p.loss(dict(s,talk_target_ids=np.array([257])))
    p.reset_memory('discontinuity');pending=p.loss(dict(s,talk_target_ids=np.array([257]),speech_fill_pending=True))
    assert 'talk_loss' not in pending and torch.allclose(before['action_loss'],pending['action_loss'],atol=1e-6,rtol=1e-6)
    p.reset_memory('discontinuity');real=p.loss(dict(s,talk_target_ids=np.array([65,257]),speech_fill_pending=True))
    assert real['talk_loss'].isfinite() and real['talk_loss']>0
