"""Named Step2 failures: future/padding, terminal masks, split leakage and optional imports."""
import os,sys,subprocess
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pytest
from pathlib import Path
from legamer.core.schema import FrameRecord
from legamer.dataset.window import ObservationAssembler,LeGamerWindowDataset,DecodedFrameCache
from legamer.dataset import EpisodeRecorder
from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy


def test_asof_padding_age_and_no_future():
    rows=[FrameRecord('a','ep','screen',0,0,0,'v'),FrameRecord('b','ep','screen',1,100,110,'v')]
    pictures={'a':np.zeros((3,256,256),np.uint8),'b':np.full((3,256,256),255,np.uint8)}
    assemble=ObservationAssembler(offsets_ns=(-150,-100,-50,0))
    result=assemble.assemble('ep',100,rows,pictures.__getitem__,goal_text='goal')
    assert result['frame_ids']==(None,'a','a','a')
    assert result['frame_pad_mask'].tolist()==[True,False,True,True]
    assert result['frame_age_ns'].tolist()==[-1,0,50,100]
    assert result['images'].dtype==np.uint8 and result['images'].shape==(4,3,256,256)
    later=assemble.assemble('ep',110,rows,pictures.__getitem__)
    assert later['frame_ids'][-1]=='b'
    with pytest.raises(ValueError): assemble.assemble('other',110,rows,pictures.__getitem__)
    with pytest.raises(ValueError): ObservationAssembler(offsets_ns=(-10,1))


def test_frame_lookup_preserves_ties_and_causal_target_runs():
    rows = [
        FrameRecord('first','ep','screen',0,0,0,'same'),
        FrameRecord('middle','ep','screen',1,50_000_000,50_000_000,'other'),
        FrameRecord('late_tie','ep','screen',2,50_000_000,50_000_000,'same'),
        FrameRecord('future','ep','screen',3,60_000_000,100_000_000,'next'),
    ]
    get_image = lambda _: np.zeros((3,8,8),dtype=np.uint8)
    unordered = [rows[2], rows[0], rows[3], rows[1]]
    result = ObservationAssembler(frame_stack=4).assemble('ep',99_000_000,unordered,get_image)
    assert result['frame_ids']==('late_tie',)*4
    assert result['frame_pad_mask'].tolist()==[True,True,True,False]
    assert result['frame_sample_ns']==(50_000_000,)*4

    result = ObservationAssembler(offsets_ns=(-10**30,-49_000_000)).assemble('ep',99_000_000,unordered,get_image)
    assert result['frame_ids']==(None,'late_tie')
    assert result['target_version']=='same'


def test_dataset_live_equivalence_masks_and_train_stats(tmp_path,monkeypatch):
    for split,seed in [('train',0),('eval',101)]:
        e=SyntheticUIEnv(); e.reset(seed,split,'drag')
        with EpisodeRecorder(tmp_path,e) as writer:
            OracleRelativePolicy(overshoot_recovery=True).run(e,on_events=writer.record_events)
            writer.finalize()
    # Double-click inside one tick is a real raw/compiler collision; its target
    # must not become a valid BC label merely because the window is in bounds.
    from legamer.core.codec import Event
    e=SyntheticUIEnv(); e.reset(200,'train','click')
    with EpisodeRecorder(tmp_path,e) as writer:
        writer.record_events(tuple(Event(t,k,'LMB') for t,k in [(0,'down'),(10,'up'),(20,'down'),(30,'up')]))
        collision_episode=writer.finalize()
    validated = []
    validate = FrameRecord.__post_init__

    def count_validation(frame):
        validate(frame)
        validated.append((frame.episode_id, frame.frame_id))

    with monkeypatch.context() as patch:
        patch.setattr(FrameRecord, '__post_init__', count_validation)
        train=LeGamerWindowDataset(tmp_path,split='train',horizon=4,cache_bytes=4*1024*1024)
    indexed = [(frame.episode_id, frame.frame_id)
               for episode in train.episodes.values() for frame in episode['frame_index'].rows]
    assert indexed and validated == indexed
    collision_index=next(i for i,(eid,tick) in enumerate(train.index) if eid==collision_episode and tick==0)
    assert not train[collision_index]['action_loss_mask'][0]
    evaluate=LeGamerWindowDataset(tmp_path,split='eval',horizon=4)
    assert set(train.episode_ids).isdisjoint(evaluate.episode_ids)
    for i in (0,len(train)-1):
        sample=train[i]
        live=train.assembler.assemble(sample['episode_id'],sample['decision_ns'],train.episodes[sample['episode_id']]['frame_records'],
            lambda frame_id:train.frame_image(sample['episode_id'],frame_id),goal_text=sample['goal_text'],state=sample['state'])
        assert np.array_equal(live['images'],sample['images'])
        assert np.array_equal(live['frame_pad_mask'],sample['frame_pad_mask'])
        assert live['frame_ids']==sample['frame_ids']
    assert not train[len(train)-1]['action_loss_mask'][-1]
    opens=train.cache.decoder_opens
    train[0]; train[0]
    assert train.cache.decoder_opens==opens
    assert train.cache.bytes_used<=train.cache.budget
    training_replay = train.episodes[collision_episode]['replay']
    assert 'raw' not in vars(training_replay) and 'outcomes' not in vars(training_replay)
    from legamer.dataset.replay import ReplayEnv
    standalone = ReplayEnv(tmp_path, collision_episode)
    assert training_replay.raw == standalone.raw and training_replay.outcomes == standalone.outcomes
    del training_replay.raw
    raw_path = tmp_path / 'raw' / 'events' / f'{collision_episode}.jsonl'
    raw = raw_path.read_bytes()
    raw_path.write_bytes(raw + b' ')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        _ = training_replay.raw
    raw_path.write_bytes(raw)
    stats=train.compute_stats()
    assert stats['split']=='train' and stats['episode_ids']==train.episode_ids
    with pytest.raises(ValueError): evaluate.compute_stats()
    small=DecodedFrameCache(budget=1)
    small.put(('ep',0),np.zeros((3,256,256),np.uint8))
    assert small.bytes_used<=1


def test_optional_hnets_boundary_in_fresh_process():
    root=str(Path(__file__).resolve().parents[1]/'src')
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer,legamer.core,legamer.dataset,legamer.envs,legamer.runtime;assert 'torch' not in sys.modules and 'hnets' not in sys.modules;print('CORE_TORCH_HNETS_FREE')"
    r=subprocess.run([sys.executable,'-I','-B','-c',code,root],capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr


def test_explicit_adapter_tiny_cpu_gradients():
    """Opt-in module loads H-nets only here; gradients traverse its frozen LM."""
    source=os.environ.get('LEGAMER_HNETS_SOURCE')
    if not source:
        raise RuntimeError('Set LEGAMER_HNETS_SOURCE for the required adapter CPU integration test')
    root=str(Path(__file__).resolve().parents[1]/'src')
    program=r'''
import sys,os,numpy as np
sys.path.insert(0,sys.argv[1])
import legamer
assert 'torch' not in sys.modules and 'hnets' not in sys.modules
from legamer.adapters.hnets import HNetBCPolicy
import torch
from hnets.model import HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec
from hnets.vision_hit import VisionHiTConfig
from legamer.core.codec import ActionState,ActionStep
cfg=HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.),),center=CenterSpec(dim=64,pattern='GA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8)
torch.set_num_threads(1);torch.manual_seed(1)
vc=VisionHiTConfig(patch_size=32,d_lv1=32,d_lv2=48,d_lv3=64,heads_lv1=4,heads_lv2=4,heads_lv3=4,num_slots=2,window_size=2,ffn_mult=2.)
p=HNetBCPolicy(HierarchicalHNetLM(cfg),vision_cfg=vc,vision_backend='hit')
s=dict(images=np.zeros((4,3,256,256),np.uint8),frame_ids=(None,None,None,'f'),goal_text='Click red.',state=ActionState(supported=(True,)+(False,)*62),target_steps=(ActionStep('a',0),ActionStep('b',50),ActionStep('c',100),ActionStep('d',150)),action_loss_mask=np.ones(4,dtype=bool))
r=p.loss(s);r['loss'].backward()
assert not any(x.grad is not None for x in p.lm.parameters())
assert any(x.grad is not None and x.grad.abs().sum()>0 for x in p.vision.parameters())
assert any(x.grad is not None and x.grad.abs().sum()>0 for x in p.fusion.parameters())
print('OPTIONAL_ADAPTER_CPU_GRADIENT_PASS')
'''
    r=subprocess.run([sys.executable,'-I','-B','-c',program,root],capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr


def test_recorded_microsteps_have_correct_cursor_labels(tmp_path):
    """Old chunk-end capture gives stale cursor to intermediate action targets."""
    from legamer.core.codec import Event
    e=SyntheticUIEnv();e.reset(3,'train','drag')
    with EpisodeRecorder(tmp_path,e) as writer:
        OracleRelativePolicy(overshoot_recovery=True).run(e,on_events=writer.record_events)
        writer.finalize()
    dataset=LeGamerWindowDataset(tmp_path,split='train')
    for i in range(len(dataset)):
        sample=dataset[i]; ep=dataset.episodes[sample['episode_id']]['replay']
        actual=SyntheticUIEnv();actual.reset(ep.meta.seed,ep.meta.split,ep.meta.task_type)
        actual.apply_events([Event(r.occurred_ns//1000000,r.kind,r.channel,r.value,r.step_id) for r in ep.raw if r.occurred_ns<sample['decision_ns']])
        assert np.allclose(np.array(sample['state'].cursor_uv)*255,actual.cursor,atol=1e-6)


def test_rollout_has_no_oracle_input_and_cleans_callback_failure():
    from legamer.runtime.synthetic_rollout import rollout
    from legamer.core.codec import ActionStep
    e=SyntheticUIEnv();e.reset(0)
    calls=[]
    def predict(sample):
        assert not {'oracle','target_bbox','target_center'} & set(sample)
        calls.append(1)
        if len(calls)==2:raise RuntimeError('model failure')
        commands=[0]*63;commands[0]=1
        return ActionStep('hold',0,commands=tuple(commands))
    with pytest.raises(RuntimeError,match='model failure'):rollout(e,predict)
    assert not e._left_down


def test_supervised_v1_label_with_missing_commands_fails_in_both_readers(tmp_path):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.dataset.mixed import filter_idle_ticks
    from legamer.dataset.recorder import digest
    from test_step9f_quality_feedback import record

    eid = record(tmp_path)
    signal_path = tmp_path / 'signals' / f'{eid}.parquet'
    signals = pq.read_table(signal_path)
    rows = signals.to_pylist()
    row = next(row for row in rows if row['loss_mask'])
    label = json.loads(row['action_json'])
    del label['commands']
    row['action_json'] = json.dumps(label)

    with pytest.raises(ValueError, match='requires a commands array'):
        filter_idle_ticks(rows, keep_idle_ratio=1)

    pq.write_table(pa.Table.from_pylist(rows, schema=signals.schema), signal_path)
    marker_path = tmp_path / 'meta/episodes' / f'{eid}.parquet'
    marker = pq.read_table(marker_path)
    updated = marker.to_pylist()
    assets = json.loads(updated[0]['assets_json'])
    assets[f'signals/{eid}.parquet'] = digest(signal_path)
    updated[0]['assets_json'] = json.dumps(assets)
    pq.write_table(pa.Table.from_pylist(updated, schema=marker.schema), marker_path)
    dataset = LeGamerWindowDataset(tmp_path, split='train')
    index = next(i for i, ref in enumerate(dataset.index) if ref == (eid, row['tick_index']))
    with pytest.raises(ValueError, match='requires a commands array'):
        dataset[index]
