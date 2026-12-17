"""Named gates: imports; smooth physical ticks; failure rollback; specialist/data/BC; CUDA."""
from pathlib import Path
import os,sys,subprocess,json,runpy
import numpy as np
import pytest
import pyarrow.parquet as pq
from legamer.runtime.teacher_adapter import ActionDef,TeacherActionSpace,SyntheticUITeacherAdapter,SyntheticUIDiscreteEnv,TeacherGameEnv,smooth_move_events,click_at_events,key_tap_events,rollout_teacher_to_dataset
from legamer.dataset.replay import list_episodes,ReplayEnv


def visible_teacher(obs,space):
    return next(a.id for a in space.actions if a.name.startswith('click_') and a.name[6:] in obs.goal_text.lower())


def test_imports_and_action_semantics():
    src=str(Path(__file__).resolve().parents[1]/'src')
    cmd="import sys;sys.path.insert(0,sys.argv[1]);import legamer.runtime.teacher_adapter,legamer.adapters.specialist;assert 'torch' not in sys.modules;assert not any(k.startswith(('PyQt5','PySide6')) for k in sys.modules)"
    r=subprocess.run([sys.executable,'-I','-B','-c',cmd,src],capture_output=True,text=True,timeout=20);assert r.returncode==0,r.stderr
    with pytest.raises(ValueError):TeacherActionSpace('g',(ActionDef(1,'wrong'),))
    with pytest.raises(ValueError):TeacherActionSpace('g',(ActionDef(0,'same'),ActionDef(1,'same')))
    assert json.loads(json.dumps({'game':'g','actions':[{'id':0,'name':'a','description':''}],'metadata':{}}))['game']=='g'


def test_specialist_decision_cache_reuses_pending_and_drains_tail(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.adapters import rl_score_cache

    monkeypatch.setattr(rl_score_cache, '_POINT_WRITE_BATCH', 2)
    path = tmp_path / 'specialist.sqlite'
    with rl_score_cache.frozen_score_cache(path, batch_points=True) as cache:
        cache.store_point(b'a', 1)
        assert cache.read(b'a') == 1
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT COUNT(*) FROM rl_frozen_scores_v1').fetchone() == (0,)
        cache.store_point(b'b', 2)
        cache.store_point(b'c', 4)
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT COUNT(*) FROM rl_frozen_scores_v1').fetchone() == (2,)
    with rl_score_cache.frozen_score_cache(path) as cache:
        assert [cache.read(key) for key in (b'a', b'b', b'c')] == [1, 2, 4]


def test_smooth_exact_endpoint_bounds_and_clock():
    for bound in (1.,8.,32.):
        events=smooth_move_events((12,9),(240,180),start_ms=10,max_step_px=bound,jitter_px=.5,rng=np.random.default_rng(5))
        assert len(events)>1 and sum(e.value[0] for e in events)==228 and sum(e.value[1] for e in events)==171
        assert all(np.hypot(*e.value)<=bound+1e-9 for e in events)
        assert all(a.time_ms<b.time_ms for a,b in zip(events,events[1:]))
    events=click_at_events((12,9),(240,180),start_ms=0,max_step_px=32)
    assert events[-2].kind=='down' and events[-1].kind=='up' and events[-1].time_ms-events[-2].time_ms==50
    assert all(a.time_ms<b.time_ms for a,b in zip(events,events[1:]))
    keys=key_tap_events('Space',start_ms=5,hold_ms=75);assert keys[1].time_ms==80 and keys[0].channel=='Space'
    with pytest.raises(ValueError):key_tap_events('not-a-key',start_ms=0)


def test_gated_rollout_replay_and_rejected_cleanup(tmp_path):
    from legamer.envs.synthetic_ui import SyntheticUIEnv
    adapter=SyntheticUITeacherAdapter();accepted=tmp_path/'accepted'
    result=rollout_teacher_to_dataset(SyntheticUIEnv,visible_teacher,adapter,accepted,episodes=2,min_return=1.,max_actions=4,seed=11)
    assert result['committed']==2 and result['rejected']==0
    for eid in result['episode_ids']:
        replay=ReplayEnv(accepted,eid);assert replay.validate()['frames_valid'] and replay.source_kind=='teacher_adapter'
        provenance=json.loads(replay.marker['teacher_json']);assert provenance['episode_return']>=1
        rows=pq.read_table(accepted/'signals'/f'{eid}.parquet').to_pylist();assert all(r['labeler_version']=='teacher-action' for r in rows)
        moves=[r for r in replay.raw if r.kind=='move'];assert len(moves)>1 and all(np.hypot(*r.value)<=32+1e-9 for r in moves)
    from legamer.dataset.recorder import digest, write_table
    from legamer.dataset.window import LeGamerWindowDataset

    eid = result['episode_ids'][0]
    signals = accepted/'signals'/f'{eid}.parquet'
    rows = pq.read_table(signals).to_pylist()
    rows[0]['labeler_version'] = 'foreign-labeler'
    write_table(signals, rows)
    marker_path = accepted/'meta/episodes'/f'{eid}.parquet'
    marker, = pq.read_table(marker_path).to_pylist()
    checksums = json.loads(marker['assets_json'])
    checksums[f'signals/{eid}.parquet'] = digest(signals)
    marker['assets_json'] = json.dumps(checksums)
    write_table(marker_path, [marker])
    with pytest.raises(ValueError, match='invalid teacher label contract'):
        LeGamerWindowDataset(accepted, split='train')

    rejected=tmp_path/'rejected'
    failed=rollout_teacher_to_dataset(SyntheticUIEnv,visible_teacher,adapter,rejected,episodes=2,min_return=2.,max_actions=4,seed=11)
    assert failed['committed']==0 and failed['rejected']==2 and not list_episodes(rejected)
    assert not list(rejected.rglob('*')) # no lock/raw/media/staging orphan
    count=0
    def broken(obs,space):
        nonlocal count
        count+=1
        if count>1:raise RuntimeError('teacher failed')
        return 4
    errors=tmp_path/'errors'
    with pytest.raises(RuntimeError,match='teacher failed'):rollout_teacher_to_dataset(SyntheticUIEnv,broken,adapter,errors,episodes=1)
    assert not list(errors.rglob('*'))


@pytest.mark.parametrize('marker_written', [False, True])
def test_teacher_cleanup_is_scoped_to_uncommitted_episode(tmp_path, monkeypatch, marker_written):
    from legamer.dataset.recorder import digest
    from legamer.envs.synthetic_ui import SyntheticUIEnv

    adapter = SyntheticUITeacherAdapter()
    options = dict(episodes=1, max_actions=4, min_return=1.)
    prior = rollout_teacher_to_dataset(SyntheticUIEnv, visible_teacher, adapter, tmp_path, seed=11, **options)
    existing_id, = prior['episode_ids']
    unrelated = tmp_path/'videos/screen/unrelated.mp4'
    unrelated.write_bytes(b'unrelated')
    baseline = {path: digest(path) for path in tmp_path.rglob('*') if path.is_file()}
    replace_file = os.replace
    attempts = []

    def fail_at_marker(source, dest):
        if dest.parent.name != 'episodes':
            return replace_file(source, dest)
        attempts.append(dest.stem)
        if marker_written:
            replace_file(source, dest)
        raise OSError('injected teacher commit interruption')

    monkeypatch.setattr(os, 'replace', fail_at_marker)
    with pytest.raises(OSError, match='teacher commit interruption'):
        rollout_teacher_to_dataset(SyntheticUIEnv, visible_teacher, adapter, tmp_path, seed=11, **options)
    attempted_id, = attempts
    assert attempted_id != existing_id
    assert (tmp_path/'.writer.lock').exists() == (os.name != 'nt')
    assert {path: digest(path) for path in baseline} == baseline
    expected_ids = {existing_id, attempted_id} if marker_written else {existing_id}
    assert set(list_episodes(tmp_path)) == expected_ids
    if marker_written:
        assert ReplayEnv(tmp_path, attempted_id).validate()['frames_valid']
    else:
        assert not list(tmp_path.rglob(f'{attempted_id}.*'))


def test_specialist_rl_checkpoint_distill_and_universal_bc(tmp_path, monkeypatch):
    import torch
    from legamer.adapters.hnets import LearnedHiTPrecisionBridge,HNetBCPolicy
    from legamer.adapters.vpt import save_vision_checkpoint
    from legamer.adapters.specialist import GameSpecialistPolicy,SpecialistRLTrainer,save_specialist_checkpoint,load_specialist_checkpoint,generalized_advantages
    from legamer.adapters.trainer import MixedGameTrainer
    torch.set_num_threads(1);torch.manual_seed(41);adapter=SyntheticUITeacherAdapter()
    eye=LearnedHiTPrecisionBridge(64);path=save_vision_checkpoint(eye,tmp_path/'eye.pt',dim=64)
    policy=GameSpecialistPolicy(adapter.action_space,dim=64,vision_checkpoint=path,freeze_vision=True)
    assert not hasattr(policy,'lm') and all(torch.equal(v,policy.vision.state_dict()[k]) for k,v in eye.state_dict().items())
    before={k:v.clone() for k,v in policy.vision.state_dict().items()}
    trainer=SpecialistRLTrainer(policy,lambda:SyntheticUIDiscreteEnv(max_actions=2),max_steps=2,ppo_epochs=1,minibatch_size=2,seed=4)
    encode = policy.vision.encode_with_skips
    encoded_frames = []
    def count_encoded_frames(frames, query):
        encoded_frames.append(len(frames))
        return encode(frames, query)
    with monkeypatch.context() as patch:
        patch.setattr(policy.vision, 'encode_with_skips', count_encoded_frames)
        rows = trainer.train(2)
    assert all(np.isfinite(r['loss']) and not r['skipped'] for r in rows)
    # Each observation is encoded once, with one extra encode for each bootstrap.
    assert sum(encoded_frames) == sum(r['steps'] + int(not r['terminated']) for r in rows)
    assert all(p.grad is None for p in policy.vision.parameters()) and all(torch.equal(v,policy.vision.state_dict()[k]) for k,v in before.items())
    # Terminal return ignores bootstrap; a time limit keeps it. A single-decision
    # episode must keep its nonzero advantage for actor learning.
    a,r=generalized_advantages([1.],[.2],[True],9.,gamma=.9);assert np.allclose(a,[.8]) and np.allclose(r,[1.])
    _,r=generalized_advantages([0.],[.2],[False],2.,gamma=.9);assert np.allclose(r,[1.8])
    specialist=save_specialist_checkpoint(policy,tmp_path/'specialist.pt',metadata={'goal_color':'red'})
    loaded=load_specialist_checkpoint(specialist,action_space=adapter.action_space)
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in policy.state_dict().items())
    wrong=TeacherActionSpace('other-game',adapter.action_space.actions)
    with pytest.raises(ValueError,match='semantics'):load_specialist_checkpoint(specialist,action_space=wrong)
    dataset=tmp_path/'distilled'
    result=rollout_teacher_to_dataset(lambda:SyntheticUIDiscreteEnv(max_actions=2),lambda obs,space:loaded.act(obs.image,deterministic=True)[0],adapter,dataset,episodes=1,min_return=None,max_actions=2,teacher_name='trained-smoke')
    assert result['committed']==1 and ReplayEnv(dataset,result['episode_ids'][0]).validate()['frames_valid']
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy'];base,_=setup();universal=HNetBCPolicy(base.lm,max_center_tokens=32)
    mix=MixedGameTrainer(universal,{'teacher':dataset},keep_idle_ratio=1.,drop_prob=0.,recon_weight=.1,training_capabilities=(True,)*112)
    assert np.isfinite(mix.train_step()['loss'])
    assert not hasattr(universal,'action_space') and not any('specialist' in n for n,_ in universal.named_parameters())


@pytest.mark.skipif(os.environ.get('LEGAMER_GPU_TEST')!='1',reason='explicit CUDA FP16 test')
def test_cuda_specialist_rl(tmp_path, monkeypatch):
    import torch
    from legamer.adapters.specialist import GameSpecialistPolicy,SpecialistRLTrainer
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_num_threads(2);torch.manual_seed(51);torch.cuda.reset_peak_memory_stats()
    policy=GameSpecialistPolicy(SyntheticUITeacherAdapter.action_space,dim=1024,freeze_vision=True).cuda()
    trainer=SpecialistRLTrainer(policy,lambda:SyntheticUIDiscreteEnv(max_actions=2),max_steps=2,ppo_epochs=3,minibatch_size=2)
    encode = policy._encode
    encoded = []

    def count_encode(images):
        encoded.append(len(images))
        return encode(images)

    monkeypatch.setattr(policy, '_encode', count_encode)
    result=trainer.train_episode();assert np.isfinite(result['loss']) and result['skipped']==0
    assert result['steps'] == 2 and encoded.count(2) == 1
    assert all(p.grad is None for p in policy.vision.parameters())
    peak=torch.cuda.max_memory_allocated()/2**20;assert peak<6*1024
    print(json.dumps(dict(device=torch.cuda.get_device_name(),peak_allocated_mib=peak,**result)))
