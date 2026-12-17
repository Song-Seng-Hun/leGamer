"""Frozen-eye live bridge/action recovery. No teacher hidden cache or heldout reads."""
import os,sys,time,json,math,argparse,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'scripts'))
import train_step9b3_unet_e2e as t
import train_step9b3_live_confirm as previous
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step9b4_retention_complete')
OLD=Path(r'E:\dev\ml_proj\runs\legamer_step9b3_unet_e2e')
def write(n,x):(ROOT/n).write_text(json.dumps(x,indent=2),encoding='utf8')
def build():
 p=t.build();loaded=p.load_state_dict(torch.load(OLD/'confirm-policy.pt',map_location='cuda',weights_only=True),strict=False)
 assert not loaded.unexpected_keys and all(k.startswith('lm.') for k in loaded.missing_keys)
 p.requires_grad_(False)
 for m in (p.vision_adapter,p.fusion,p.action):m.requires_grad_(True)
 p.train();p.vision.eval();p.goal_text_projection.eval();p.goal_projection.eval();p.lm.eval();return p
def action_loss(p,row):return previous.action_loss(p,row)
def save(p,n):torch.save({k:v.detach().cpu() for k,v in p.state_dict().items() if not k.startswith('lm.')},ROOT/n)
def run(args):
 torch.set_num_threads(2);torch.manual_seed(4901);np.random.seed(4901);p=build()
 data=torch.load(OLD/'raw-current-inputs.pt',weights_only=False,map_location='cpu')
 frozen={n:v.detach().cpu().clone() for n,v in p.state_dict().items() if n.startswith(('vision.','goal_text_projection.','goal_projection.'))}
 groups=[dict(params=list(p.vision_adapter.parameters())+list(p.fusion.parameters()),lr=.0003,base_lr=.0003),dict(params=list(p.action.parameters()),lr=.001,base_lr=.001)]
 opt=torch.optim.AdamW(groups,weight_decay=1e-5);scaler=torch.amp.GradScaler('cuda',init_scale=32);rng=np.random.default_rng(4902)
 trainable={id(v) for v in p.parameters() if v.requires_grad};assert trainable=={id(v) for g in opt.param_groups for v in g['params']}
 recipe=dict(phase='Pilot' if args.pilot else 'ConfirmStage1',attempts=args.steps,wall_cap_s=args.wall_cap,seed=4901,sampler=4902,trainable='ONLY vision_adapter,fusion,ActionHNet',frozen='vision+decoder+goal projections+nativeLM; exact equality after training',objective='balanced two goal rows per goal update, active/no-op equally; memory entire causal episode fullBPTT weighted .2 wait vs1 active; neutral motion bins16,16; divide by total weight',schedule='alternate goal/memory; 25-step warmup then cosine floor.1; train-only checks112,224; stop only BOTH14/14+8/8',lr='bridge3e-4 action1e-3, wd1e-5 clip5',precision='unchangedFP16/GradScaler32',heldout_opened=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 prefix='pilot' if args.pilot else 'stage1';write(prefix+'-recipe.json',recipe)
 goals=[[r for r in data['goals'] if r['target'].commands[0]==c] for c in (3,0)]
 logs=[];skips=0;start=time.monotonic();torch.cuda.reset_peak_memory_stats()
 try:
  for step in range(args.steps):
   p.reset_memory();opt.zero_grad(set_to_none=True)
   scale=min(1,(step+1)/25)*(.1+.9*.5*(1+math.cos(math.pi*step/max(1,args.steps-1))))
   for g in opt.param_groups:g['lr']=g['base_lr']*scale
   if step%2==0:
    losses=[]
    for rows in goals:
     p.reset_memory();row=rows[int(rng.integers(len(rows)))]
     with torch.autocast('cuda',dtype=torch.float16):losses.append(action_loss(p,row))
    loss=torch.stack(losses).mean();mode='goal_balanced'
   else:
    ep=data['memories'][(step//2)%len(data['memories'])];losses=[];weights=[]
    with p.memory_chunk(),torch.autocast('cuda',dtype=torch.float16):
     for row in ep:
      target=row['target'];w=1. if target.commands[0] or target.dx!=16 or target.dy!=16 else .2
      losses.append(action_loss(p,row)*w);weights.append(w)
     loss=torch.stack(losses).sum()/sum(weights)
    mode='memory_full_bptt'
   skip,grad=t.step_optimizer(p,opt,scaler,loss);skips+=skip;p.detach_memory()
   assert not p.lm.training and not any(v.requires_grad for v in p.lm.parameters())
   if step==0 or (step+1)%25==0 or args.pilot:
    event=dict(step=step+1,mode=mode,loss=float(loss.detach()),grad=grad,skips=skips,seconds=time.monotonic()-start,allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    logs.append(event);write(prefix+'-training.json',logs);print(json.dumps(event),flush=True)
   if time.monotonic()-start>args.wall_cap:raise TimeoutError('prespecified wall budget; no silent extension')
   if not args.pilot and (step+1) in (112,224):
    p.eval();p.reset_memory()
    with torch.no_grad():g=t.base.gate.goals(p);m=t.base.gate.memories(p)
    gate=dict(step=step+1,goals=g,memory=m,passes=g['clean']==14 and m['clean']==8,heldout_opened=False)
    write('stage1-train-gate-'+str(step+1)+'.json',gate);print('TRAIN GATE '+json.dumps(dict(step=step+1,goals=g['clean'],memory=m['clean'])),flush=True)
    p.train();p.vision.eval();p.lm.eval();p.reset_memory()
    if gate['passes']:break
  assert all(torch.equal(p.state_dict()[n].cpu(),v) for n,v in frozen.items())
  count=step+1
  save(p,prefix+'-policy.pt');write(prefix+'-summary.json',dict(attempts=count,planned_attempts=args.steps,applied=count-skips,skips=skips,seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,frozen_exact=True,heldout_opened=False))
  print(prefix+' COMPLETE',flush=True)
 except Exception as e:
  save(p,prefix+'-interrupted-policy.pt');write(prefix+'-interrupted.json',dict(error=repr(e)));raise
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--steps',type=int,required=True);ap.add_argument('--wall-cap',type=float,required=True);run(ap.parse_args())
