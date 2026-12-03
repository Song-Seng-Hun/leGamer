"""One fixed live E2E Confirm; raw observations only, never old hidden replay."""
import os,sys,json,time,hashlib,gc
from pathlib import Path
import numpy as np
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
REPO=Path(r'E:\dev\leGamer');sys.path.insert(0,str(REPO/'scripts'))
import torch
from torch.nn import functional as F
import train_step9b3_unet_e2e as t
ROOT=t.ROOT

def raw_trajectories():
    goals=[dict(sample=s,target=a) for scene in range(400,404) for s,a in t.base.gate.goal_demonstrations(scene)]
    memories=[];oracle=t.MemoryCueOracle()
    for i,(scene,cue) in enumerate(t.balanced_memory_cases(8,seed_base=600)):
        env=t.MemoryCueEnv();env.reset(scene,cue_index=cue,delay_ticks=8);frames=[];pictures={};episode=[]
        while not env.done:
            sample=t.memory_driver.sample(env.observe(),env.action_state(),f'live-memory-{i}',env.tick,frames,pictures);target=oracle.act(env)
            episode.append(dict(sample=sample,target=target));env.step(target)
        memories.append(episode);env.close()
    assert all(set(row)=={'sample','target'} for row in goals+[r for ep in memories for r in ep])
    data=dict(goals=goals,memories=memories)
    torch.save(data,ROOT/'raw-current-inputs.pt');return data

def action_loss(p,row):
    hidden,state=p.features(row['sample']);out=p.action(hidden,[state],decode_steps=1)
    label=row['target'];gt=torch.tensor([[label.dx,label.dy,label.commands[0]]],device='cuda')
    return .5*(F.cross_entropy(out['dx_logits'][:,0].float(),gt[:,0])+F.cross_entropy(out['dy_logits'][:,0].float(),gt[:,1]))+4*F.cross_entropy(out['channel_logits'][:,0,0].float(),gt[:,2])

def rgb_loss(p,s):
    x=torch.tensor(s['images'][-1:].copy(),device='cuda').float()/255
    return p.vision.reconstruction_loss(x,weight=.1)['loss']

def main():
    torch.set_num_threads(2)
    sanity=json.loads((ROOT/'sanity-stride8-final.json').read_text())
    assert sanity['passes'] and sanity['sanity_loss']<.8 and sanity['hit_rate']>=.85
    data=raw_trajectories();p=t.build()
    loaded=p.load_state_dict(torch.load(ROOT/'sanity-stride8-policy.pt',map_location='cuda',weights_only=True),strict=False)
    assert not loaded.unexpected_keys and all(k.startswith('lm.') for k in loaded.missing_keys)
    p.train();p.reset_memory();opt=t.optimizer(p,sanity=False);scaler=torch.amp.GradScaler('cuda',init_scale=32);rng=np.random.default_rng(3903)
    recipe=dict(phase='Confirm',sanity_gate='stride8 train36/36, KL+2offset.06666; direct user approved KL clarification, rawCE retained',attempts=450,wall_cap_s=2400,seed=3901,sampler=3903,batch=1,trainable='ALL non-LM: own eye+Udecoder+ActionHNet+goal_text_projection+goal_projection+vision_adapter+fusion; LM only frozen FP32/eval',data='raw goal50 rows400..403;8 memory episodes105 rows600 balanced; wide550000+indices0..4095. No old hidden/logit tensors',schedule='goal / wide / memory round-robin150 each; memory live-current burnin +TBPTT4',loss='current H0 CE motion+.4? actual LMB4; wide.25task + rawCEGaussian+2offset +.1Urecon; goal/memory task+.1Urecon',precision='existing FP16 autocast/scaler32 with recorded skips, no half-conversion of LM',optimizer='AdamW encoder5e-5/readout3e-4/offset1e-4/action3e-4/bridges3e-4/decoder1e-3 wd1e-5 clip5',heldout='unchanged48 seeds991000..991047;12 reconstruction canvases/shape only after final weights',primary='ALL original hard gates:14/14goal+8/8memory;>=40/48target;detail<=.9mean and visible structures bothshapes;768<=200ms+>=5Hz;<4500MiB;0decoder inference;parity0and192actions;tests',selection='final450 attempted updates only; no heldout tuning or checkpoint selection; budget cap failure stays inconclusive')
    recipe['loss']='current H0 .5(dxCE+dyCE)+4LMBCE; wide.25task + CE(Gaussian.55)+2offset +.1Urecon; goal/memory task+.1Urecon'
    recipe['sources']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(__file__),REPO/'scripts/train_step9b3_unet_e2e.py',REPO/'src/legamer/adapters/hnets.py',ROOT/'raw-current-inputs.pt')}
    t.write('confirm-recipe.json',recipe);groups=[[r for r in data['goals'] if r['target'].commands[0]==code] for code in (3,0)]
    skips=0;logs=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(450):
            p.reset_memory();opt.zero_grad(set_to_none=True);slot=step%3;metric={}
            if slot==0:
                group=groups[(step//3)%2];row=group[int(rng.integers(len(group)))]
                with torch.autocast('cuda',dtype=torch.float16):loss=action_loss(p,row)+rgb_loss(p,row['sample'])
                mode='live_goal'
            elif slot==1:
                row=t.wide_case(int(rng.integers(4096)));sample,target,uv=row
                with torch.autocast('cuda',dtype=torch.float16):
                    task=action_loss(p,dict(sample=sample,target=target));loc,_,image=t.batch_visual(p,[row]);recon=p.vision.reconstruction_loss(image,weight=.1)
                    loss=.25*task+loc['loss']+recon['loss']
                metric=dict(sanity=float(loc['sanity_loss'].detach()),ce=float(loc['heat'].detach()),entropy=float(loc['entropy'].detach()))
                mode='live_wide'
            else:
                episode=data['memories'][int(rng.integers(len(data['memories'])))];end=int(rng.integers(1,len(episode)+1));begin=max(0,end-4)
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                    for row in episode[:begin]:p.features(row['sample'])
                with p.memory_chunk(),torch.autocast('cuda',dtype=torch.float16):
                    loss=torch.stack([action_loss(p,row) for row in episode[begin:end]]).mean()+rgb_loss(p,episode[end-1]['sample'])
                mode='live_memory'
            skip,grad=t.step_optimizer(p,opt,scaler,loss);skips+=skip;p.detach_memory()
            if step==0 or (step+1)%25==0:
                event=dict(step=step+1,mode=mode,loss=float(loss.detach()),grad=grad,skips=skips,seconds=time.monotonic()-start,allocated_mib=torch.cuda.max_memory_allocated()/2**20,**metric)
                logs.append(event);t.write('confirm-training.json',logs);print(json.dumps(event),flush=True)
            if time.monotonic()-start>2400:raise TimeoutError('fixed2400s budget cap; no extension')
        t.save_weights(p,'confirm-policy.pt')
        t.write('confirm-summary.json',dict(attempts=450,applied=450-skips,skips=skips,seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,heldout_opened=False,old_hidden_replay=False))
        print('LIVE CONFIRM COMPLETE; HELDOUT UNOPENED',flush=True)
    except Exception as exc:
        t.save_weights(p,'interrupted-policy.pt');t.write('interrupted.json',dict(error=repr(exc)));raise
if __name__=='__main__':main()
