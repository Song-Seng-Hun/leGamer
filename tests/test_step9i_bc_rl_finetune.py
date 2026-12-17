"""RL risks: lazy imports; reference exception safety; reward math; both actor modes;
KL stop; rejected nonfinite output; phase cleanup and actual CLI. No GPU/OS/model download.
"""
from pathlib import Path
import json,sys,subprocess
import math
import numpy as np
import pytest
from legamer.adapters.rl_finetune import BCReferenceSnapshot,compute_episode_advantages,finetune_bc_policy_rl,run_rl_finetune_round,first_action_log_score
from legamer.dataset.feedback import FeedbackEvent,write_episode_feedback


def data(root):
    from legamer.adapters.rl_demo import record_rl_fixture
    import pyarrow.parquet as pq
    eid=record_rl_fixture(root);signals=pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist()
    write_episode_feedback(root,eid,[FeedbackEvent(eid,signals[0]['decision_ns'],'posthoc',-1.,window_ms=0),FeedbackEvent(eid,signals[-2]['decision_ns'],'posthoc',1.,window_ms=0)])
    return eid


def policy():
    from legamer.adapters.rl_demo import synthetic_rl_components
    return synthetic_rl_components()[0]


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
    root=tmp_path/'data';data(root);sample=MixedGameTrainer(actor,{'game':root},keep_idle_ratio=1.,drop_prob=0.,training_capabilities=actor.training_capabilities)._next_sample()[1]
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


def test_rl_episode_advantages_uses_only_clock_and_keeps_terminal_tick():
    from types import SimpleNamespace
    import pyarrow as pa
    from legamer.adapters.rl_finetune import _episode_training_advantages
    from legamer.dataset.replay import _ArrowRows

    origin = 1_000_000_000
    clock = [origin + i * 50_000_000 for i in range(4)]
    signals = [dict(decision_ns=value) for value in clock]
    table = pa.table({'decision_ns': pa.chunked_array([clock[:2], clock[2:]])})

    class NoRows(_ArrowRows):
        def __iter__(self):
            pytest.fail('RL initialization materialized signal rows')

        def __getitem__(self, key):
            pytest.fail('RL initialization indexed signal rows')

    episode = dict(signals=NoRows(table), replay=SimpleNamespace(meta=SimpleNamespace(start_ns=origin)))
    events = [FeedbackEvent('e', clock[2], 'posthoc', 2., window_ms=50)]
    ticks = np.array([3, 0, 2, 2], dtype=np.intp)
    for terminal in (origin-1, clock[1] + 1, clock[2], clock[-1] + 100_000_000):
        episode['terminal_ns'] = terminal
        prefix = [row for row in signals if row['decision_ns'] <= terminal]
        expected = np.zeros(len(signals), dtype=np.float32)
        expected[:len(prefix)] = compute_episode_advantages(prefix, events, gamma=.95)
        actual = _episode_training_advantages(episode, events, ticks, gamma=.95)
        np.testing.assert_array_equal(expected[ticks], actual)
    episode['signals'] = NoRows(table.drop(['decision_ns']))
    np.testing.assert_array_equal(_episode_training_advantages(episode, [], ticks, gamma=.95), np.zeros(4))


def test_rl_advantage_cache_reuses_only_matching_episode_prefix(tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    import pyarrow as pa
    from legamer.adapters import rl_finetune as rl
    from legamer.adapters.rl_score_cache import frozen_score_cache
    from legamer.dataset.replay import _ArrowRows

    clock = np.arange(1, 7) * rl.FRAME_PERIOD_NS
    episode = dict(signals=_ArrowRows(pa.table({'decision_ns': clock})), terminal_ns=int(clock[4]),
                   replay=SimpleNamespace(meta=SimpleNamespace(start_ns=int(clock[0]))))
    events = [FeedbackEvent('e', int(clock[3]), 'posthoc', 2., window_ms=50)]
    first_ticks, other_ticks = [0, 2], [3, 5, 1, 3]
    baseline = rl._episode_training_advantages(episode, events, other_ticks, gamma=.95)
    db_path = tmp_path/'scores.sqlite'
    with frozen_score_cache(db_path) as cache:
        rl._episode_training_advantages(episode, events, first_ticks, gamma=.95, cache=cache)
    calls = []
    original = rl._advantages_for_times

    def observed(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(rl, '_advantages_for_times', observed)
    with frozen_score_cache(db_path) as cache:
        def sample(source=episode, feedback=events, gamma=.95):
            return rl._episode_training_advantages(source, feedback, other_ticks, gamma=gamma, cache=cache)

        np.testing.assert_array_equal(sample(), baseline)
        assert not calls
        changed_clock = clock.copy()
        changed_clock[2] -= 1
        sample(dict(episode, signals=_ArrowRows(pa.table({'decision_ns': changed_clock}))))
        sample(dict(episode, terminal_ns=int(clock[3])))
        sample(feedback=[replace(events[0], reward=-1.)])
        sample(gamma=.5)
        assert len(calls) == 4
        with cache.db:
            cache.db.execute('UPDATE rl_episode_advantages_v1 SET payload = zeroblob(length(payload))')
        np.testing.assert_array_equal(sample(), baseline)
        assert len(calls) == 5


def test_rl_advantage_cache_reuses_feedback_snapshot_only_while_it_matches(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pyarrow as pa
    from legamer.adapters import rl_finetune as rl
    from legamer.adapters.rl_score_cache import frozen_score_cache
    from legamer.dataset.feedback import write_episode_feedback
    from legamer.dataset.replay import _ArrowRows

    markers = tmp_path / 'meta/episodes'
    markers.mkdir(parents=True)
    (markers / 'e.parquet').touch()
    clock = np.arange(1, 7) * rl.FRAME_PERIOD_NS
    episode = dict(signals=_ArrowRows(pa.table({'decision_ns': clock})), terminal_ns=int(clock[4]),
                   replay=SimpleNamespace(meta=SimpleNamespace(start_ns=int(clock[0]))))
    datasets = {'game': SimpleNamespace(root=tmp_path, episodes={'e': episode})}
    first = [('game', 'e', 1)]
    other = [('game', 'e', 2), ('game', 'e', 5)]
    path = write_episode_feedback(tmp_path, 'e', [FeedbackEvent('e', int(clock[3]), 'posthoc', 2.)])
    expected = rl._sampled_advantages(datasets, other, gamma=.95)
    with frozen_score_cache(tmp_path / 'scores.sqlite') as cache:
        rl._sampled_advantages(datasets, first, gamma=.95, cache=cache)
        with monkeypatch.context() as warm:
            def reject_parse(*args):
                pytest.fail('warm source cache parsed feedback again')

            warm.setattr(rl, '_read_feedback_events', reject_parse)
            assert rl._sampled_advantages(datasets, other, gamma=.95, cache=cache) == expected

        write_episode_feedback(tmp_path, 'e', [FeedbackEvent('e', int(clock[3]), 'posthoc', -2.)])
        changed = rl._sampled_advantages(datasets, other, gamma=.95, cache=cache)
        assert changed != expected and changed == rl._sampled_advantages(datasets, other, gamma=.95)
        path.write_bytes(b'broken parquet')
        with pytest.raises(pa.ArrowInvalid):
            rl._sampled_advantages(datasets, [('game', 'e', 5)], gamma=.95, cache=cache)


def test_rl_advantage_reads_only_sampled_episodes(monkeypatch):
    from types import SimpleNamespace
    from legamer.adapters import rl_finetune

    reads = []
    monkeypatch.setattr(rl_finetune, 'read_episode_feedback',
                        lambda root, eid: reads.append((root, eid)) or [])
    datasets = {
        'game-a': SimpleNamespace(root='a', episodes={'selected': {}, 'unused': {}}),
        'game-b': SimpleNamespace(root='b', episodes={'selected': {}}),
        'game-unused': SimpleNamespace(root='c', episodes={'unused': {}}),
    }
    keys = [('game-a', 'selected', 5), ('game-b', 'selected', 2), ('game-a', 'selected', 1)]
    actual = rl_finetune._sampled_advantages(datasets, keys, gamma=.95)
    assert actual == dict.fromkeys(keys, 0.)
    assert reads == [('a', 'selected'), ('b', 'selected')]


@pytest.mark.parametrize('mode',['awr','ppo_clip'])
def test_actual_cpu_modes_update_learned_only_and_keep_lm(tmp_path,mode,monkeypatch):
    from copy import deepcopy
    import torch
    from legamer.adapters.trainer import MixedGameTrainer

    from legamer.adapters import rl_finetune

    init_trainer = MixedGameTrainer.__init__
    sampled = []
    expected = []
    original_forward = rl_finetune._forward
    forwards = []

    def trace_forward(*args, **kwargs):
        forwards.append(torch.is_grad_enabled())
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(rl_finetune, '_forward', trace_forward)

    def unexpected_snapshot(*args, **kwargs):
        pytest.fail('implicit BC scores must not allocate a weight snapshot')

    monkeypatch.setattr(rl_finetune, 'BCReferenceSnapshot', unexpected_snapshot)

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
    unique = {(ref.game, ref.episode_id, ref.tick_index) for ref in sampled}
    assert forwards == [False] * len(unique) + [True, False] * 2
    assert all(row['old_logp'] == row['reference_logp'] for row in result['history'])
    if mode=='awr':assert result['sampling_probabilities']=={'game':.25,'other':.75}
    assert result['steps_completed']==2 and result['updates_applied']==2 and all(np.isfinite(result[k]) for k in ('mean_loss','mean_kl','mean_advantage'))
    assert id(actor.lm)==lm_id and all(torch.equal(v,actor.lm.state_dict()[k]) for k,v in frozen.items()) and not any(p.requires_grad or p.grad is not None for p in actor.lm.parameters())
    assert any(not torch.equal(v,actor.learned_state_dict()[k]) for k,v in before.items())
    saved=torch.load(result['checkpoint'],map_location='cpu',weights_only=True);assert saved['format']=='legamer-policy-v2' and not any(k.startswith('lm.') for k in saved['learned'])
    assert result['central_lm_copies']==1 and result['reference_cpu_bytes']==0


def test_explicit_bc_anchor_is_scored_separately(tmp_path):
    import torch

    root = tmp_path/'data'
    data(root)
    actor = policy()
    reference = BCReferenceSnapshot(actor)
    with torch.no_grad():
        # Shift one action distribution relative to the saved BC reference.
        actor.action.decoder.wheel_head.bias[1].add_(2.)
    result = finetune_bc_policy_rl(actor, {'game': root}, out_dir=tmp_path/'reference',
                                   steps=1, max_kl=1000., reference_snapshot=reference)
    row, = result['history']
    assert row['old_logp'] != row['reference_logp']
    assert result['reference_cpu_bytes'] == reference.bytes


@pytest.mark.parametrize('mode,explicit', [('awr', False), ('ppo_clip', True)])
def test_rl_cached_scores_preserve_updates_and_stop(tmp_path, mode, explicit, monkeypatch):
    import sqlite3
    from contextlib import closing
    import torch

    root = tmp_path/'data'
    eid = data(root)
    database = tmp_path/'scores.sqlite'

    def run(name, cache=None, *, shift=0., use_goals=False):
        actor = policy()
        reference = BCReferenceSnapshot(actor) if explicit else None
        with torch.no_grad():
            actor.action.decoder.wheel_head.bias[1].add_(shift)
        result = finetune_bc_policy_rl(
            actor, {'game': root}, out_dir=tmp_path/name, mode=mode, steps=4,
            max_kl=.002 if explicit else 0., lr=1e-3, reference_snapshot=reference,
            score_cache=cache, use_voice_goals=use_goals,
        )
        saved = torch.load(result.pop('checkpoint'), map_location='cpu', weights_only=True)
        return result, saved['learned']

    shift = .025 if explicit else 0.
    uncached, expected_weights = run('uncached', shift=shift)
    cold, _ = run('cold', database, shift=shift)
    from legamer.adapters import rl_finetune
    from legamer.dataset.window import LeGamerWindowDataset

    frozen_scores = rl_finetune._frozen_scores

    def unexpected_frame_load(*args, **kwargs):
        pytest.fail('warm frozen scores requested RGB')

    def check_no_frozen_frame_load(*args, **kwargs):
        with monkeypatch.context() as gate:
            gate.setattr(LeGamerWindowDataset, '_frame_image_at', unexpected_frame_load)
            return frozen_scores(*args, **kwargs)

    with monkeypatch.context() as gate:
        gate.setattr(rl_finetune, '_frozen_scores', check_no_frozen_frame_load)
        warm, actual_weights = run('warm', database, shift=shift)
    assert uncached['kl_early_stopped']
    assert cold.pop('score_cache_hits') == 0
    assert warm.pop('score_cache_hits') >= (2 if explicit else 1)
    uncached.pop('score_cache_hits')
    assert warm == cold == uncached
    assert all(torch.equal(actual_weights[k], v) for k, v in expected_weights.items())

    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE rl_frozen_scores_v1 SET score=?", (b'bad',))
    repaired, _ = run('repaired', database, shift=shift)
    assert repaired.pop('score_cache_hits') == 0 and repaired == uncached

    if not explicit:
        changed_model, _ = run('changed_model', database, shift=.05)
        assert changed_model['score_cache_hits'] == 0
        from legamer.dataset.voice_goals import GoalSegment, write_episode_goals
        write_episode_goals(root, eid, [GoalSegment(eid, 0, 10**12, 'another direction', 'manual_timeline')])
        changed, _ = run('changed_goal', database, use_goals=True)
        assert changed['score_cache_hits'] == 0
        with (root/'videos'/'screen'/f'{eid}.mp4').open('ab') as media:
            media.write(b'changed')
        with pytest.raises(ValueError, match='asset checksum/path mismatch'):
            run('changed_asset', database, use_goals=True)


def test_rl_score_bulk_lookup_counts_hits_and_rejects_only_damaged_rows(tmp_path):
    from legamer.adapters.rl_score_cache import SCORE_LOOKUP_BATCH, frozen_score_cache

    keys = [i.to_bytes(32, 'little') for i in range(2*SCORE_LOOKUP_BATCH + 5)]
    broken = keys[SCORE_LOOKUP_BATCH + 1]
    with frozen_score_cache(tmp_path/'scores.sqlite') as cache:
        cache.write([cache.row(key, float(i)) for i, key in enumerate(keys)])
        with cache.db:
            cache.db.execute("UPDATE rl_frozen_scores_v1 SET checksum=x'00' WHERE key=?", (broken,))
        queries = []
        cache.db.set_trace_callback(queries.append)
        scores = cache.read_many(iter([*keys, keys[0], b'absent']))
        assert scores == {key: float(i) for i, key in enumerate(keys) if key != broken}
        assert cache.hits == len(keys)
        assert sum(query.startswith('SELECT') for query in queries) == 3


def test_running_kl_preserves_numpy_stop_at_float_boundaries(monkeypatch):
    from legamer.adapters import rl_finetune

    rows = []
    running_sum = 0.
    differs_from_running_mean = False
    for value in [0.1] * 128 + [1e-14, .125, 0., 16., .001] * 32:
        rows.append({'kl': value})
        running_sum += value
        exact = float(np.mean([row['kl'] for row in rows]))
        differs_from_running_mean |= exact != running_sum / len(rows)
        assert rl_finetune._mean_kl_exceeds(running_sum, rows, math.nextafter(exact, -math.inf))
        assert not rl_finetune._mean_kl_exceeds(running_sum, rows, exact)
        assert not rl_finetune._mean_kl_exceeds(running_sum, rows, math.nextafter(exact, math.inf))
    assert differs_from_running_mean

    def unexpected_history(*args):
        pytest.fail('unambiguous stop decision reduced the history')

    monkeypatch.setattr(np, 'mean', unexpected_history)
    assert rl_finetune._mean_kl_exceeds(running_sum, rows, 0.)
    assert not rl_finetune._mean_kl_exceeds(running_sum, rows, 20.)
    assert not rl_finetune._mean_kl_exceeds(0., [{'kl': 0.}], 0.)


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
    root=tmp_path/'data';data(root);actor=policy();sample=MixedGameTrainer(actor,{'game':root},keep_idle_ratio=1.,drop_prob=0.,training_capabilities=actor.training_capabilities)._next_sample()[1]
    actor.eval();actor.reset_memory('episode_start');out=compute_joint_step_loss(actor,sample,recon_weight=0.,actor_score=True)
    score=out['action_out']['actor_log_score']
    assert torch.isfinite(score) and not torch.isclose(score,-out['action_loss'])
    actor.reset_memory('episode_start')
    score_only=actor.loss(sample,actor_score=True,score_only=True)['actor_log_score']
    assert torch.equal(score,score_only)
    result=out['action_out'];step=sample['target_steps'][0];decoder=actor.action.decoder
    point=torch.tensor([[step.dx,step.dy]])
    anchor=decoder.anchor_targets(point)
    residual=point-decoder.anchors[anchor]
    prediction=decoder.residual(result['hidden'][:,0],anchor)
    expected=result['coarse_logits'][0,0].log_softmax(-1)[anchor[0]]
    expected+=torch.distributions.Normal(prediction,32.).log_prob(residual).sum()
    expected+=result['wheel_logits'][0,0].log_softmax(-1)[step.wheel_y+1]
    for i,(observed,enabled) in enumerate(zip(sample['channel_label_mask'][0],sample['training_capabilities'],strict=True)):
        if observed and enabled:expected+=result['raw_channel_logits'][0,0,i].log_softmax(-1)[step.commands[i]]
    if bool(result['text_feasible'][0,0]):expected-=torch.nn.functional.softplus(result['text_commit_gate'][0,0])
    assert torch.allclose(score,expected)


def test_sequential_round_and_real_cli(tmp_path,monkeypatch):
    from legamer.adapters.rl_demo import synthetic_rl_components
    from legamer.adapters.rest import OfflineGradePhase
    actor,collect,grade=synthetic_rl_components();events=[];original_call=grade.__class__.__call__;original_close=grade.__class__.close
    def scoring(self,root):assert next(actor.parameters()).device.type=='cpu';events.append('score');return original_call(self,root)
    def close(self):events.append('closed');return original_close(self)
    monkeypatch.setattr(OfflineGradePhase,'__call__',scoring);monkeypatch.setattr(OfflineGradePhase,'close',close)
    result=run_rl_finetune_round(actor,round_dir=tmp_path/'round',rollout_fn=collect,grade_fn=grade,steps=1,max_kl=1000)
    assert result['status']=='complete' and 'score' in events and events[-1]=='closed' and (tmp_path/'round/rl_summary.json').is_file()
    repo=Path(__file__).resolve().parents[1]
    p=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/rl_finetune_bc.py'),'--demo-synthetic','--mode','ppo_clip','--out-dir',str(tmp_path/'cli'),'--steps','1','--max-kl','1000','--score-cache',str(tmp_path/'cli-scores.sqlite')],capture_output=True,text=True,timeout=120)
    assert p.returncode==0,p.stderr
    assert (tmp_path/'cli-scores.sqlite').is_file()
    summary=json.loads(p.stdout.splitlines()[-1]);assert summary['bc_warmup_steps']==1 and summary['mode']=='ppo_clip' and summary['status']=='complete'


def test_platon_rl_scores_first_executable_slot_and_backpropagates():
    import torch
    from dataclasses import replace
    from legamer.adapters.rl_finetune import _forward
    from test_align3 import make_policy, sample

    actor=make_policy()
    item=sample()
    item['first_executable_action']=1
    item['action_loss_mask'][:]=[False,True,True,False]
    steps=list(item['target_steps'])
    steps[0]=replace(steps[0],dx=200.)
    steps[1]=replace(steps[1],dx=5.25)
    item['target_steps']=tuple(steps)
    out=_forward(actor,item)
    with torch.no_grad():
        assert torch.equal(_forward(actor,item,score_only=True)['logp'],out['logp'].detach())
    (-out['logp']).backward()
    assert actor.action.xy_head.weight.grad.abs().sum()>0
    assert actor.action.residual_head.weight.grad.abs().sum()>0
    assert not any(p.grad is not None for p in actor.lm.parameters())
