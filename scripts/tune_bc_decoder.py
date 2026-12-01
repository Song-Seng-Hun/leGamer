"""Follow-up pilot: frozen feature path, batched first-step decoder BC."""
import os,sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ['LEGAMER_HNETS_SOURCE']=r'E:\dev\H-nets'
import numpy as np
import torch
import torch.nn.functional as F
from tune_bc import record,score
from run_bc_pilot import emit,checkpoint_hash,evaluate
from legamer.adapters.hnets import HNetBCPolicy,VisionHiTConfig
from legamer.dataset.window import LeGamerWindowDataset

def main():
 out=Path(r'E:\dev\ml_proj\runs\legamer_step2_bc_tune\candidate_02');out.mkdir(exist_ok=False)
 previous=out.parent/'candidate_01';root=out/'dataset';log=out/'events.jsonl'
 recipe=dict(phase='pilot',parent='candidate_01/sanity_failed.pt',trainable='action.decoder only',seed=322,sanity_seeds=list(range(4)),sanity_checks=[80,160,240],sanity_gate=3,full_steps=760,train_seeds=list(range(40)),tasks=['click','toggle','drag'],eval_seeds=list(range(10000,10004)),primary='closed_loop_success',eval_max_chunks=12,lr=.001,batch_size=16,loss='H0 dx/dy CE mean + LMB CE',feature_amp='fp16',decoder_train_dtype='fp32',condition_init='xavier gain0.5, train-feature mean-centered bias')
 (out/'recipe.json').write_text(json.dumps(recipe,indent=2),encoding='utf-8')
 torch.set_num_threads(2);torch.manual_seed(322);torch.cuda.manual_seed_all(322)
 vc=VisionHiTConfig(patch_size=16,d_lv1=64,d_lv2=96,d_lv3=1024,heads_lv1=4,heads_lv2=4,heads_lv3=16,num_slots=8,window_size=2,ffn_mult=2.)
 cp=Path(r'E:\dev\ml_proj\checkpoints\3L_150M_local_cont\step_05000.pt');before_hash=checkpoint_hash(cp)
 m=HNetBCPolicy.from_checkpoint(cp,vision_cfg=vc)
 m.load_state_dict(torch.load(previous/'sanity_failed.pt',weights_only=False)['model'],strict=False)
 m.requires_grad_(False);m.action.decoder.requires_grad_(True);m.eval()
 initial={k:v.clone() for k,v in m.learned_state_dict().items()}
 opt=torch.optim.AdamW(m.action.decoder.parameters(),lr=.001);rng=np.random.default_rng(322);updates=0
 torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 def cache(data):
  rows=[]
  with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):
   for i in range(len(data)):
    s=data[i]
    if not s['action_loss_mask'][0]:continue
    h,state=m.features(s);t=s['target_steps'][0];rows.append((h.float(),state,(t.dx,t.dy,t.commands[0])))
  print(json.dumps(dict(event='cache',rows=len(rows))),flush=True);return rows
 def train(rows,count,all_rows=False):
  nonlocal updates
  for step in range(count):
   selected=rows if all_rows else [rows[int(i)] for i in rng.choice(len(rows),size=min(16,len(rows)),replace=False)]
   hidden=torch.cat([r[0] for r in selected]);states=[r[1] for r in selected];target=torch.tensor([r[2] for r in selected],device='cuda')
   opt.zero_grad(set_to_none=True);z=m.action(hidden,states)
   loss=(F.cross_entropy(z['dx_logits'][:,0],target[:,0])+F.cross_entropy(z['dy_logits'][:,0],target[:,1]))/2+F.cross_entropy(z['channel_logits'][:,0,0],target[:,2])
   if not torch.isfinite(loss):raise RuntimeError('nonfinite decoder loss')
   loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.action.decoder.parameters(),1.);opt.step();updates+=1
   if updates%40==0:emit(log,dict(event='train',updates=updates,loss=float(loss.detach()),grad=float(grad)))
 for seed in range(4):record(root,'train','click',seed)
 data=LeGamerWindowDataset(root,split='train');rows=cache(data);sanity=[]
 with torch.no_grad():
  mean=torch.cat([torch.cat([h[:,0],m.action.state_encoder([s])[:,0]],-1) for h,s,t in rows]).mean(0)
  torch.nn.init.xavier_uniform_(m.action.decoder.condition.weight,gain=.5)
  m.action.decoder.condition.bias.copy_(-(m.action.decoder.condition.weight@mean))
 for checkpoint in (80,160,240):
  train(rows,80,True);r=score(m,[('click',s) for s in range(4)],'train',torch);r['updates']=updates;sanity.append(r)
  (out/f'sanity_{checkpoint}.json').write_text(json.dumps(r,indent=2),encoding='utf-8');emit(log,dict(event='sanity',updates=updates,success=r['success'],total=r['total']))
  if r['success']>=3:break
 status='sanity_failed';before=after=None
 if sanity[-1]['success']>=3:
  for task in recipe['tasks']:
   for seed in recipe['train_seeds']:record(root,'train',task,seed)
  data=LeGamerWindowDataset(root,split='train');rows=cache(data);train(rows,recipe['full_steps'])
  # First access to the fresh holdout occurs AFTER all train-side choices/updates.
  for task in recipe['tasks']:
   for seed in recipe['eval_seeds']:record(root,'eval',task,seed)
  ev=LeGamerWindowDataset(root,split='eval');specs=[(t,s) for t in recipe['tasks'] for s in recipe['eval_seeds']]
  final={k:v.clone() for k,v in m.learned_state_dict().items()}
  m.load_state_dict(initial,strict=False);before=dict(offline_loss=evaluate(m,ev,torch),rollout=score(m,specs,'eval',torch))
  m.load_state_dict(final,strict=False);after=dict(offline_loss=evaluate(m,ev,torch),rollout=score(m,specs,'eval',torch));status='complete'
 after_hash=checkpoint_hash(cp);assert before_hash==after_hash
 torch.save(dict(model=m.learned_state_dict(),recipe=recipe),out/'adapter.pt')
 summary=dict(status=status,recipe=recipe,sanity=sanity,before=before,after=after,updates=updates,skipped=0,peak_mib=torch.cuda.max_memory_allocated()/1024**2,source_sha256_before=before_hash,source_sha256_after=after_hash,elapsed_s=time.perf_counter()-start)
 (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(dict(event='closed',status=status,updates=updates,eval_success=None if after is None else after['rollout']['success'])),flush=True)
if __name__=='__main__':main()

