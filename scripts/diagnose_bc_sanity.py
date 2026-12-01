"""Bounded train-only feature/decoder diagnosis after failed sanity."""
import os,sys,json,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
os.environ['LEGAMER_HNETS_SOURCE']=r'E:\dev\H-nets'
import torch
import torch.nn.functional as F
from legamer.adapters.hnets import HNetBCPolicy,VisionHiTConfig
from legamer.dataset.window import LeGamerWindowDataset
root=Path(r'E:\dev\ml_proj\runs\legamer_step2_bc_tune\candidate_01')
torch.set_num_threads(2);torch.manual_seed(321)
vc=VisionHiTConfig(patch_size=16,d_lv1=64,d_lv2=96,d_lv3=1024,heads_lv1=4,heads_lv2=4,heads_lv3=16,num_slots=8,window_size=2,ffn_mult=2.)
m=HNetBCPolicy.from_checkpoint(r'E:\dev\ml_proj\checkpoints\3L_150M_local_cont\step_05000.pt',vision_cfg=vc)
m.load_state_dict(torch.load(root/'sanity_failed.pt',weights_only=False)['model'],strict=False)
d=LeGamerWindowDataset(root/'dataset',split='train'); cached=[];activations=[]
with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):
 for i in range(len(d)):
  s=d[i];h,state=m.features(s);st=m.action.state_encoder([state]);pre=m.action.decoder.condition(torch.cat([h[:,0],st[:,0]],-1))
  cached.append((h.detach().float(),state,s['target_steps'][0]));activations.append(pre.float())
x=torch.cat([c[0].flatten(1) for c in cached]);a=torch.cat(activations)
res=dict(feature_std=float(x.std(0).mean()),feature_rms=float(x.square().mean().sqrt()),condition_abs_mean=float(a.abs().mean()),condition_abs_max=float(a.abs().max()),tanh_saturated_fraction=float((a.abs()>3).float().mean()))
for n in (1,16):
 action=copy.deepcopy(m.action);opt=torch.optim.AdamW(action.parameters(),lr=.001);scores=[]
 for step in range(201):
  if step%50==0:
   losses=[];hits=0
   with torch.no_grad():
    for h,state,t in cached[:n]:
     z=action(h,[state]);labels=[t.dx,t.dy,t.commands[0]];pred=[int(z['dx_logits'][0,0].argmax()),int(z['dy_logits'][0,0].argmax()),int(z['channel_logits'][0,0,0].argmax())]
     hits+=int(labels==pred)
     losses.append(float((F.cross_entropy(z['dx_logits'][:,0],torch.tensor([t.dx],device='cuda'))+F.cross_entropy(z['dy_logits'][:,0],torch.tensor([t.dy],device='cuda')))/2+F.cross_entropy(z['channel_logits'][:,0,0],torch.tensor([t.commands[0]],device='cuda'))))
   scores.append(dict(step=step,loss=sum(losses)/n,exact=hits,total=n));print(json.dumps(dict(event='head_probe',n=n,**scores[-1])),flush=True)
  if step==200:break
  opt.zero_grad(set_to_none=True);loss=0
  for h,state,t in cached[:n]:
   z=action(h,[state]);loss=loss+((F.cross_entropy(z['dx_logits'][:,0],torch.tensor([t.dx],device='cuda'))+F.cross_entropy(z['dy_logits'][:,0],torch.tensor([t.dy],device='cuda')))/2+F.cross_entropy(z['channel_logits'][:,0,0],torch.tensor([t.commands[0]],device='cuda')))/n
  loss.backward();torch.nn.utils.clip_grad_norm_(action.parameters(),1.);opt.step()
 res['head_only_'+str(n)]=scores
(root/'head_probe.json').write_text(json.dumps(res,indent=2),encoding='utf-8');print(json.dumps(res),flush=True)
