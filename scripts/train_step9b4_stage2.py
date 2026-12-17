"""Conditional bounded low-LR polish, only after frozen-eye retention misses."""
from pathlib import Path
import sys,json,time,math,hashlib
import numpy as np
import torch
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'scripts'))
import train_step9b4_retention as s
t=s.t;ROOT=s.ROOT
def main():
 torch.set_num_threads(2);torch.manual_seed(4951);rng=np.random.default_rng(4952)
 gates=sorted(ROOT.glob('stage1-train-gate-*.json'));assert gates
 gate=json.loads(gates[-1].read_text());assert not gate['passes'],'Stage2 only after Stage1 miss'
 p=s.build();loaded=p.load_state_dict(torch.load(ROOT/'stage1-policy.pt',map_location='cuda',weights_only=True),strict=False)
 assert not loaded.unexpected_keys and all(k.startswith('lm.') for k in loaded.missing_keys)
 p.requires_grad_(True);p.lm.requires_grad_(False).eval();p.train()
 eye=[];rest=[]
 for name,v in p.named_parameters():
  if not v.requires_grad:continue
  (eye if name.startswith(('vision.','goal_projection.','goal_text_projection.')) else rest).append(v)
 opt=torch.optim.AdamW([dict(params=eye,lr=1e-5,base_lr=1e-5),dict(params=rest,lr=1e-4,base_lr=1e-4)],weight_decay=1e-5)
 scaler=torch.amp.GradScaler('cuda',init_scale=32)
 data=torch.load(s.OLD/'raw-current-inputs.pt',weights_only=False,map_location='cpu');groups=[[r for r in data['goals'] if r['target'].commands[0]==code] for code in (3,0)]
 recipe=dict(phase='ConditionalStage2',attempts=64,wall_cap_s=1350,seed=4951,sampler=4952,trainable='all non-LM; eye+goal<=1e-5; other1e-4',schedule='goal,memory,wide,goal;warmup8/cosinefloor.2',objective='balanced goal CE;full memory weighted wait.2/active1 with neutral16;wide rawGaussianCE+2offset+.1reconstruction',heldout_opened=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),condition='Stage1 fixed end train retention missed14/14+8/8')
 s.write('stage2-recipe.json',recipe);logs=[];skips=0;start=time.monotonic();torch.cuda.reset_peak_memory_stats()
 try:
  for i in range(64):
   p.reset_memory();opt.zero_grad(set_to_none=True);factor=min(1,(i+1)/8)*(.2+.8*.5*(1+math.cos(math.pi*i/63)))
   for g in opt.param_groups:g['lr']=g['base_lr']*factor
   slot=i%4
   if slot in (0,3):
    losses=[]
    for rows in groups:
     p.reset_memory()
     with torch.autocast('cuda',dtype=torch.float16):losses.append(s.action_loss(p,rows[int(rng.integers(len(rows)))]))
    loss=torch.stack(losses).mean();mode='goal'
   elif slot==1:
    ep=data['memories'][(i//4)%8];losses=[];weights=[]
    with p.memory_chunk(),torch.autocast('cuda',dtype=torch.float16):
     for row in ep:
      a=row['target'];w=1. if a.commands[0] or a.dx!=16 or a.dy!=16 else .2
      losses.append(s.action_loss(p,row)*w);weights.append(w)
     loss=torch.stack(losses).sum()/sum(weights)
    mode='memory'
   else:
    with torch.autocast('cuda',dtype=torch.float16):
     loc,_,images=t.batch_visual(p,[t.wide_case(int(rng.integers(4096)))]);loss=loc['loss']+p.vision.reconstruction_loss(images,weight=.1)['loss']
    mode='wide_reconstruction'
   skip,grad=t.step_optimizer(p,opt,scaler,loss);skips+=skip;p.detach_memory()
   if i==0 or (i+1)%16==0:
    event=dict(step=i+1,mode=mode,loss=float(loss.detach()),grad=grad,skips=skips,seconds=time.monotonic()-start);logs.append(event);s.write('stage2-training.json',logs);print(json.dumps(event),flush=True)
   if time.monotonic()-start>1350:raise TimeoutError('Stage2 fixed budget cap')
  s.save(p,'stage2-policy.pt');s.write('stage2-summary.json',dict(attempts=64,applied=64-skips,skips=skips,seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,heldout_opened=False))
  p.eval();p.reset_memory()
  with torch.no_grad():goals=t.base.gate.goals(p);memory=t.base.gate.memories(p)
  s.write('stage2-train-gate.json',dict(goals=goals,memory=memory,passes=goals['clean']==14 and memory['clean']==8,heldout_opened=False));print('Stage2 COMPLETE',flush=True)
 except Exception as exc:
  s.save(p,'stage2-interrupted-policy.pt');s.write('stage2-interrupted.json',dict(error=repr(exc)));raise
if __name__=='__main__':main()
