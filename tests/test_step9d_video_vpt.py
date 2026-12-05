"""Video provenance/timing, portable own vision and offline IDM->causal BC route."""
import os,json,sys,subprocess,hashlib,runpy
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pyarrow.parquet as pq
import pytest
from legamer.dataset.video import encode_video,ffmpeg_path
from legamer.dataset.video_import import import_video_to_episodes,detect_scene_cuts
from legamer.dataset.replay import ReplayEnv,list_episodes


def video(tmp_path,*,width=64,height=64,count=20,cut=False,fps=20):
    raw=tmp_path/'source.rgb';path=tmp_path/'source.mp4'
    y,x=np.mgrid[:height,:width];frame=np.zeros((height,width,3),np.uint8)
    frame[...,0]=(x*100//width+40).astype(np.uint8);frame[...,1]=(y*80//height+60).astype(np.uint8)
    frame[height//4:height//2,width//4:width//2]=[200,170,80]
    with raw.open('wb') as f:
        for i in range(count):f.write((255-frame if cut and i>=count//2 else frame).tobytes())
    encode_video(raw,path,ffmpeg=ffmpeg_path(),width=width,height=height,fps=fps)
    return path


def imported(tmp_path,*,fps=20):
    path=video(tmp_path,fps=fps)
    out=tmp_path/'videos'
    result=import_video_to_episodes(path,out,game_name='demo.exe',fps=fps,min_segment_frames=2,cut_threshold=999)
    return out,result


def human(tmp_path):
    from legamer.dataset.recorder import EpisodeRecorder
    from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy
    root=tmp_path/'human'/'example';env=SyntheticUIEnv();env.reset(101,'train','click')
    with EpisodeRecorder(root,env,max_frames=64) as rec:
        OracleRelativePolicy(overshoot_recovery=True).run(env,on_events=rec.record_events);rec.finalize()
    return root.parent


def tiny_policy():
    from legamer.adapters.hnets import HNetBCPolicy
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    base,_=setup();return HNetBCPolicy(base.lm,max_center_tokens=32)


def test_torch_free_import_and_scene_partition():
    src=str(Path(__file__).resolve().parents[1]/'src')
    r=subprocess.run([sys.executable,'-I','-B','-c',"import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.video_import,legamer.adapters.vpt;assert 'torch' not in sys.modules;assert not any(k.startswith(('PyQt5','PySide6')) for k in sys.modules)",src],capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    a=np.zeros((8,8,3),np.uint8);b=np.full_like(a,255)
    assert detect_scene_cuts([a]*16+[b]*16)==[(0,16),(16,32)]
    assert detect_scene_cuts([a]*3+[b]*16)==[(3,19)] # never merge a short scene across a cut


def test_video_import_cut_geometry_timestamps_and_unlabeled(tmp_path):
    path=video(tmp_path,width=800,height=450,count=32,cut=True,fps=10);before=hashlib.sha256(path.read_bytes()).hexdigest()
    result=import_video_to_episodes(path,tmp_path/'out',game_name='../Game.exe',fps=10)
    root=Path(result['root']);assert root.name=='game' and root.parent==(tmp_path/'out').resolve()
    assert (result['width'],result['height'])==(768,432) and len(result['episodes'])==2
    for eid in result['episodes']:
        replay=ReplayEnv(root,eid);assert replay.validate()['frame_count']==16
        assert replay.source_kind=='video_import' and replay.frames[1]['available_ns']==100_000_000
        obs=next(replay.observations());assert (obs.width,obs.height)==(768,432)
        rows=pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist()
        assert len(rows)==31 and all(not r['loss_mask'] and r['action_json'] is None for r in rows)
        by_id={r['frame_id']:r for r in replay.frames}
        assert all(by_id[r['frame_id']]['available_ns']<=r['decision_ns'] for r in rows)
    assert before==hashlib.sha256(path.read_bytes()).hexdigest()
    assert not list((root/'.pending').glob('*'))
    from legamer.adapters.vpt import pseudo_label_dataset
    from legamer.core.codec import ActionStep
    class ConstantDown:
        def predict_step(self,frames,**kwargs):
            assert np.abs(frames[0].astype(float)-frames[-1].astype(float)).mean()<32 # never cross scene cuts
            return ActionStep('label',0,commands=(1,)+(0,)*62),1.
    pseudo_label_dataset(ConstantDown(),tmp_path/'out',tmp_path/'derived')
    derived=tmp_path/'derived'/'game';eid=list_episodes(derived)[0];labels=pq.read_table(derived/'signals'/f'{eid}.parquet').to_pylist()
    assert labels[2]['loss_mask'] and labels[2]['label_available_ns']==200_000_000
    assert not labels[3]['held_before'][0] # 150ms cannot see a 200ms future witness
    assert labels[4]['held_before'][0]


def test_pretrain_checkpoint_policy_idm_and_shape_guard(tmp_path):
    import torch
    from legamer.adapters.vpt import VisionPretrainer,load_vision_checkpoint,save_vision_checkpoint,HiTInverseDynamicsModel,export_policy_vision_checkpoint
    torch.set_num_threads(1);torch.manual_seed(11);root,result=imported(tmp_path)
    trainer=VisionPretrainer(root,dim=64,batch_size=2,lr=1e-3)
    replay=ReplayEnv(result['root'],result['episodes'][0]);image=next(replay.observations()).image
    x=torch.tensor(image.copy(),dtype=torch.float32)[None]/255
    with torch.no_grad():before=float(trainer.vision.reconstruction_loss(x,weight=1.)['loss'])
    history=[trainer.train_step() for _ in range(10)]
    with torch.no_grad():after=float(trainer.vision.reconstruction_loss(x,weight=1.)['loss'])
    assert after<before,(before,after)
    assert all(np.isfinite(r['loss']) and not r['skipped'] for r in history)
    ckpt=trainer.save_checkpoint(tmp_path/'vision.pt',metadata={'own_from_scratch':True});trainer.close()
    idm=HiTInverseDynamicsModel(64,vision_checkpoint=ckpt);policy=tiny_policy();load_vision_checkpoint(policy.vision,ckpt)
    for k,v in trainer.vision.state_dict().items():
        assert torch.equal(v,idm.vision.state_dict()[k]) and torch.equal(v,policy.vision.state_dict()[k])
    old_policy=tmp_path/'trained-policy.pt';torch.save(policy.learned_state_dict(),old_policy)
    exported=export_policy_vision_checkpoint(old_policy,tmp_path/'exported-eye.pt',dim=64)
    resumed=VisionPretrainer(root,dim=64,batch_size=1,resume_policy_vision=old_policy)
    assert all(torch.equal(v,resumed.vision.state_dict()[k]) for k,v in trainer.vision.state_dict().items());resumed.close()
    assert torch.load(exported,weights_only=True)['format']=='legamer-vision-v1'
    wrong=HiTInverseDynamicsModel(32);saved={k:v.clone() for k,v in wrong.vision.state_dict().items()}
    with pytest.raises(ValueError,match='dim'):load_vision_checkpoint(wrong.vision,ckpt)
    assert all(torch.equal(v,wrong.vision.state_dict()[k]) for k,v in saved.items())
    protected=tmp_path/'original-lm.pt';torch.save({'model':{'example':torch.ones(2)}},protected);digest=hashlib.sha256(protected.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='overwrite'):save_vision_checkpoint(idm.vision,protected,dim=64)
    assert digest==hashlib.sha256(protected.read_bytes()).hexdigest()


def test_idm_frozen_training_pseudo_provenance_and_mixed_bc(tmp_path):
    import torch
    from legamer.adapters.vpt import VisionPretrainer,IDMTrainer,pseudo_label_dataset,load_idm_checkpoint
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.core.codec import ActionStep
    torch.set_num_threads(1);torch.manual_seed(23)
    source,result=imported(tmp_path,fps=10);pre=VisionPretrainer(source,dim=64,batch_size=1)
    pre.train_step();eye=pre.save_checkpoint(tmp_path/'eye.pt');pre.close()
    trainer=IDMTrainer(human(tmp_path),dim=64,vision_checkpoint=eye,freeze_vision=True,keep_idle_ratio=1.)
    frozen={k:v.clone() for k,v in trainer.model.vision.state_dict().items()}
    rows=[trainer.train_step() for _ in range(4)];assert all(np.isfinite(r['loss']) for r in rows)
    assert trainer.model.command_support.tolist()==[True]+[False]*62
    assert not any(p.grad is not None for p in trainer.model.vision.parameters())
    assert all(torch.equal(v,trainer.model.vision.state_dict()[k]) for k,v in frozen.items())
    saved=trainer.save_checkpoint(tmp_path/'idm.pt');idm=load_idm_checkpoint(saved)
    unfrozen=IDMTrainer(tmp_path/'human',dim=64,vision_checkpoint=eye,freeze_vision=False,keep_idle_ratio=1.)
    assert np.isfinite(unfrozen.train_step()['loss'])
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in unfrozen.model.vision.parameters())
    # A human takeover can occur inside a committed episode; offline future
    # pixels must not attribute another controller's action to the current label.
    from legamer.dataset.recorder import digest,write_table
    hroot=tmp_path/'human'/'example';heid=list_episodes(hroot)[0];sig=hroot/'signals'/f'{heid}.parquet'
    records=pq.read_table(sig).to_pylist();boundary=records[len(records)//2]['decision_ns']
    for row in records:row['input_epoch']=0 if row['decision_ns']<boundary else 1
    write_table(sig,records);marker_path=hroot/'meta/episodes'/f'{heid}.parquet';marker=pq.read_table(marker_path).to_pylist()[0]
    assets=json.loads(marker['assets_json']);assets[f'signals/{heid}.parquet']=digest(sig);marker['assets_json']=json.dumps(assets);write_table(marker_path,[marker])
    bounded=IDMTrainer(tmp_path/'human',dim=64,vision_checkpoint=eye,freeze_vision=True,keep_idle_ratio=1.)
    assert len(bounded.refs)<len(trainer.refs)
    for game,eid,i,_,_ in bounded.refs:
        frame_rows=bounded.datasets[game].episodes[eid]['replay'].frames
        assert not (frame_rows[i-1]['available_ns']<boundary<=frame_rows[i+1]['available_ns'])
    before={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='separate'):pseudo_label_dataset(idm,source,source)
    out=tmp_path/'pseudo';stats=pseudo_label_dataset(idm,source,out,min_confidence=0.)
    assert sum(x['accepted'] for x in stats)>0
    for game in out.iterdir():
        for eid in list_episodes(game):
            replay=ReplayEnv(game,eid);assert replay.validate()['frames_valid']
            labels=pq.read_table(game/'signals'/f'{eid}.parquet').to_pylist()
            assert not labels[0]['loss_mask'] and not labels[-1]['loss_mask']
            for row in labels:
                assert row['labeler_version']=='idm-pseudo-v1'
                assert row['supported']==[True]+[False]*62 # unknown keys never become expert KEEP
                if row['loss_mask']:
                    obj=json.loads(row['action_json']);obj['commands']=tuple(obj['commands']);assert isinstance(ActionStep(**obj),ActionStep)
                    assert row['label_available_ns']>row['decision_ns'] and row['confidence']>=0
                else:assert row['action_json'] is None
    after={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()};assert before==after
    no_labels=pseudo_label_dataset(idm,source,tmp_path/'rejected',min_confidence=1.);assert sum(x['accepted'] for x in no_labels)==0
    policy=tiny_policy();mix=MixedGameTrainer(policy,out,keep_idle_ratio=1.,drop_prob=0.,recon_weight=.1)
    step=mix.train_step();assert np.isfinite(step['loss']) and step['recon_loss']>0
    # Future witness pixels are only labels. Every causal policy image remains <= decision.
    _,sample=mix._next_sample();assert all(t<=sample['decision_ns'] for t in sample['frame_available_ns'] if t is not None)
    both=MixedGameTrainer(policy,{'recorded':tmp_path/'human'/'example','pseudo':out/'demo'},keep_idle_ratio=1.,drop_prob=0.,recon_weight=.1)
    assert set(both.mixed.game_names)=={'recorded','pseudo'}
    assert np.isfinite(both.train_step()['loss'])


@pytest.mark.skipif(os.environ.get('LEGAMER_GPU_TEST')!='1',reason='explicit CUDA FP16 smoke only')
def test_cuda_pretrainer_and_frozen_idm(tmp_path):
    import torch
    from legamer.adapters.vpt import VisionPretrainer,IDMTrainer
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_num_threads(2);torch.manual_seed(31);torch.cuda.reset_peak_memory_stats()
    root,_=imported(tmp_path);pre=VisionPretrainer(root,dim=1024,device='cuda',batch_size=2)
    row=pre.train_step();assert np.isfinite(row['loss']) and row['skipped']==0
    eye=pre.save_checkpoint(tmp_path/'gpu-eye.pt');pre.close();del pre;torch.cuda.empty_cache()
    trainer=IDMTrainer(human(tmp_path),dim=1024,device='cuda',vision_checkpoint=eye,freeze_vision=True,keep_idle_ratio=1.)
    result=trainer.train_step();assert np.isfinite(result['loss']) and result['skipped']==0
    assert not any(p.grad is not None for p in trainer.model.vision.parameters())
    peak=torch.cuda.max_memory_allocated()/2**20;assert peak<6*1024
    print(json.dumps(dict(device=torch.cuda.get_device_name(),peak_allocated_mib=peak,vision=row,idm=result)))
