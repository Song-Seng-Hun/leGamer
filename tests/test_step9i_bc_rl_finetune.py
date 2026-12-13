"""RL risks: lazy imports; reference exception safety; reward math; both actor modes;
KL stop; rejected nonfinite output; phase cleanup and actual CLI. No GPU/OS/model download.
"""
from pathlib import Path
import json,sys,subprocess
import numpy as np
import pytest
from legamer.adapters.rl_finetune import BCReferenceSnapshot,compute_episode_advantages,finetune_bc_policy_rl,run_rl_finetune_round,first_action_log_score
from legamer.dataset.feedback import FeedbackEvent,write_episode_feedback


def data(root):
    from test_step9f_quality_feedback import record
    import pyarrow.parquet as pq
    eid=record(root);signals=pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist()
    write_episode_feedback(root,eid,[FeedbackEvent(eid,signals[0]['decision_ns'],'posthoc',-1.,window_ms=0),FeedbackEvent(eid,signals[-2]['decision_ns'],'posthoc',1.,window_ms=0)])
    return eid


def policy():
    from legamer.adapters.rest import synthetic_demo_components
    return synthetic_demo_components()[0]


def test_lazy_import_and_reference_restores_without_lm_snapshot(tmp_path):
    import torch
    from legamer.adapters.trainer import MixedGameTrainer
    repo=Path(__file__).resolve().parents[1];code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.adapters.rl_finetune;assert 'torch' not in sys.modules and 'PyQt5' not in sys.modules and 'PySide6' not in sys.modules"
    p=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True);assert p.returncode==0,p.stderr
    actor=policy();lm=actor.lm;reference=BCReferenceSnapshot(actor)
    assert reference.weights and not any(k.startswith('lm.') for k in reference.weights) and all(v.device.type=='cpu' for v in reference.weights.values())
    key=next(k for k,v in actor.named_parameters() if v.requires_grad)
    with torch.no_grad():dict(actor.named_parameters())[key].add_(.2)
    current={k:v.clone() for k,v in actor.learned_state_dict().items()};assert not torch.equal(current[key],reference.weights[key])
    with pytest.raises(RuntimeError,match='inside'):
        with reference.reference(actor):
            assert torch.equal(actor.learned_state_dict()[key],reference.weights[key]);raise RuntimeError('inside reference')
    assert all(torch.equal(v,actor.learned_state_dict()[k]) for k,v in current.items()) and actor.lm is lm
    root=tmp_path/'data';data(root);sample=MixedGameTrainer(actor,{'game':root},keep_idle_ratio=1.,drop_prob=0.)._next_sample()[1]
    assert np.isfinite(reference.evaluate_reference_nll(actor,sample)) and all(torch.equal(v,actor.learned_state_dict()[k]) for k,v in current.items())


def test_discount_advantage_empty_normalize_clip_and_outcome():
    signals=[dict(decision_ns=i*1_000_000) for i in range(3)]
    events=[FeedbackEvent('e',0,'posthoc',1.),FeedbackEvent('e',2_000_000,'posthoc',-1.)]
    result=compute_episode_advantages(signals,events,gamma=.5,normalize=False)
    expected=np.array([.75,-.5,-1.]);expected-=expected.mean();assert np.allclose(result,expected)
    assert np.array_equal(compute_episode_advantages(signals,[]),np.zeros(3))
    norm=compute_episode_advantages(signals,events,clip=.2);assert np.isfinite(norm).all() and np.max(np.abs(norm))<=.200001
    win=compute_episode_advantages(signals,[FeedbackEvent('e',0,'posthoc',0.,outcome='win',event_tag='episode_summary')],normalize=False)
    assert win[0]>win[-1] and np.isfinite(win).all()


@pytest.mark.parametrize('order', [(0, 1, 2, 3, 4), (4, 2, 0, 3, 1)])
def test_bc_and_rl_feedback_windows_include_both_ends_and_duplicate_ticks(order):
    from legamer.dataset.feedback import compute_tick_weights

    times = [0, 1_000_000, 2_000_000, 2_000_000, 3_000_000]
    signals = [dict(decision_ns=times[i]) for i in order]
    events = [FeedbackEvent('e', 2_000_000, 'posthoc', 2., window_ms=1),
              FeedbackEvent('e', 2_000_000, 'posthoc', -1.),
              FeedbackEvent('e', 0, 'posthoc', 0., outcome='win', event_tag='episode_summary')]
    weights = np.array([1.5, 4.5, 3., 3., 1.5])[list(order)]
    rewards = np.array([1., 3., 2., 2., 1.])[list(order)]
    np.testing.assert_array_equal(compute_tick_weights(iter(signals), events, max_weight=10.), weights)
    np.testing.assert_allclose(compute_episode_advantages(signals, events, gamma=0., normalize=False),
                               rewards - rewards.mean(), atol=1e-7)


@pytest.mark.parametrize('mode',['awr','ppo_clip'])
def test_actual_cpu_modes_update_learned_only_and_keep_lm(tmp_path,mode,monkeypatch):
    from copy import deepcopy
    import torch
    from legamer.adapters.trainer import MixedGameTrainer

    init_trainer = MixedGameTrainer.__init__
    sampled = []
    expected = []

    def capture_initial_sampler(self, *args, **kwargs):
        init_trainer(self, *args, **kwargs)
        mixed = self.mixed
        games, probabilities = mixed.games, mixed.probabilities
        sample = mixed.sample
        rng = deepcopy(self.rng)
        expected.extend(sample(rng) for _ in range(2))

        def record_sample(rng):
            assert mixed.games is games and mixed.probabilities is probabilities
            ref = sample(rng)
            sampled.append(ref)
            return ref

        mixed.sample = record_sample

    monkeypatch.setattr(MixedGameTrainer, '__init__', capture_initial_sampler)
    root=tmp_path/'data';data(root);actor=policy();lm_id=id(actor.lm)
    frozen={k:v.clone() for k,v in actor.lm.state_dict().items()};before={k:v.clone() for k,v in actor.learned_state_dict().items()}
    roots={'game':root};kwargs={}
    if mode=='awr':
        second=tmp_path/'other-data';data(second);roots['other']=second;kwargs['weighting']={'game':1.,'other':3.}
    result=finetune_bc_policy_rl(actor,roots,out_dir=tmp_path/mode,mode=mode,steps=2,max_kl=1000.,lr=5e-4,recon_weight=.02,trainer_kwargs=kwargs)
    assert sampled == expected
    if mode=='awr':assert result['sampling_probabilities']=={'game':.25,'other':.75}
    assert result['steps_completed']==2 and result['updates_applied']==2 and all(np.isfinite(result[k]) for k in ('mean_loss','mean_kl','mean_advantage'))
    assert id(actor.lm)==lm_id and all(torch.equal(v,actor.lm.state_dict()[k]) for k,v in frozen.items()) and not any(p.requires_grad or p.grad is not None for p in actor.lm.parameters())
    assert any(not torch.equal(v,actor.learned_state_dict()[k]) for k,v in before.items())
    saved=torch.load(result['checkpoint'],map_location='cpu',weights_only=True);assert saved and not any(k.startswith('lm.') for k in saved)
    assert result['central_lm_copies']==1 and result['reference_cpu_bytes']==sum(v.numel()*v.element_size() for v in before.values())


def test_kl_guard_stops_and_nonfinite_has_no_checkpoint(tmp_path,monkeypatch):
    root=tmp_path/'data';data(root);actor=policy()
    result=finetune_bc_policy_rl(actor,{'game':root},out_dir=tmp_path/'guard',steps=4,max_kl=0.,lr=1e-3)
    assert result['kl_early_stopped'] and 0<result['steps_completed']<4 and result['mean_kl']>0
    from legamer.adapters import trainer
    original=trainer.compute_joint_step_loss
    def broken(*args,**kwargs):
        out=original(*args,**kwargs);out['action_loss']=out['action_loss']*float('nan');return out
    monkeypatch.setattr(trainer,'compute_joint_step_loss',broken)
    with pytest.raises(ValueError,match='nonfinite'):finetune_bc_policy_rl(policy(),{'game':root},out_dir=tmp_path/'failure',steps=1)
    summary=json.loads((tmp_path/'failure/rl_summary.json').read_text());assert summary['status']=='failed' and not (tmp_path/'failure/rl_policy.pt').exists()


def test_first_action_score_is_not_weighted_bc_loss(tmp_path):
    import torch
    from legamer.adapters.trainer import MixedGameTrainer,compute_joint_step_loss
    root=tmp_path/'data';data(root);actor=policy();sample=MixedGameTrainer(actor,{'game':root},keep_idle_ratio=1.,drop_prob=0.)._next_sample()[1]
    actor.eval();actor.reset_memory('episode_start');out=compute_joint_step_loss(actor,sample,recon_weight=0.)
    score=first_action_log_score(out['action_out'],sample)
    assert torch.isfinite(score) and not torch.isclose(score,-out['action_loss'])
    # Exact first supported physical-head sum, independent of event/KEEP BC weights.
    result=out['action_out'];step=sample['target_steps'][0];expected=score.new_zeros(())
    for name,index in (('dx',step.dx),('dy',step.dy),('wheel',step.wheel_y+1)):expected+=result[name+'_logits'][0,0].float().log_softmax(-1)[index]
    for i,supported in enumerate(sample['state'].supported):
        if supported:expected+=result['channel_logits'][0,0,i].float().log_softmax(-1)[step.commands[i]]
    if bool(result['text_feasible'][0,0]):expected-=torch.nn.functional.softplus(result['text_commit_gate'][0,0].float())
    assert torch.allclose(score,expected)


def test_sequential_round_and_real_cli(tmp_path,monkeypatch):
    from legamer.adapters.rest import synthetic_demo_components,OfflineGradePhase
    actor,collect,grade=synthetic_demo_components();events=[];original_call=grade.__class__.__call__;original_close=grade.__class__.close
    def scoring(self,root):assert next(actor.parameters()).device.type=='cpu';events.append('score');return original_call(self,root)
    def close(self):events.append('closed');return original_close(self)
    monkeypatch.setattr(OfflineGradePhase,'__call__',scoring);monkeypatch.setattr(OfflineGradePhase,'close',close)
    result=run_rl_finetune_round(actor,round_dir=tmp_path/'round',rollout_fn=collect,grade_fn=grade,steps=1,max_kl=1000)
    assert result['status']=='complete' and 'score' in events and events[-1]=='closed' and (tmp_path/'round/rl_summary.json').is_file()
    repo=Path(__file__).resolve().parents[1]
    p=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/rl_finetune_bc.py'),'--demo-synthetic','--mode','ppo_clip','--out-dir',str(tmp_path/'cli'),'--steps','1','--max-kl','1000'],capture_output=True,text=True,timeout=120)
    assert p.returncode==0,p.stderr
    summary=json.loads(p.stdout.splitlines()[-1]);assert summary['bc_warmup_steps']==1 and summary['mode']=='ppo_clip' and summary['status']=='complete'
