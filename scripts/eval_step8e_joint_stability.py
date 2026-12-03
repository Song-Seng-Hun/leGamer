"""Step8E joint gradient accumulation; the model architecture is not edited."""
import os,sys,time,json,math,gc,hashlib,random,argparse
from pathlib import Path
from contextlib import nullcontext
import numpy as np,torch
import torch.nn.functional as F
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
from legamer.adapters.hnets import HNetBCPolicy
import eval_step8d_mem8_selective as base
ab=base.ab;gate=base.gate;CACHE=base.CACHE;WARM=base.WARM;ARMS=base.ARMS
train_memory=base.base.train_memory;require_retention=base.require_retention
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step8e_joint_stability')
RECIPE=dict(seed=1201,joint_steps=64,memory_per_step=4,goals_per_step=4,goal_modes=['persistent','persistent','stateless','stateless'],
    memory_schedule_seed=1202,goal_schedule_seed=1203,decoder_lr=[2e-4,5e-5],memory_lr=[1e-3,2e-4],schedule='cosine over64steps, endpoints included',
    weight_decay=.01,anchor_weight=1e-3,anchor='global mean squared drift of decoder parameters only, fixed Gate weights',
    joint_loss='.5mean(memory4)+.5mean(goal4)+.001anchor; one zero,clip1,optimizerstep',
    memory_phase_weights='wait.25/choice1; prior wheel/text aux unchanged; per-episode mean',
    wall_minutes=65,peak_limit_mib=2560,retention='ALL3 clean14/14 live before original heldout once',
    tuning_budget='single frozen seed/recipe; no quality repairs/heldout retuning',architecture_changes=False,
    batching='MEM0 flatten frozen rows; MEM8 variable-length independent state-table batches4; full episode BPTT<=16 verified')
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
def emit(x):
    print(json.dumps(x),flush=True)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(x)+'\n')
capacity=base.capacity
def build(mem=0):
    torch.manual_seed(1201);np.random.seed(1201);random.seed(1201)
    p=HNetBCPolicy.from_checkpoint(ab.CHECKPOINT,num_mem_tokens=mem,vision_backend='hit_precision',mem_placement='post_center' if mem else 'pre_center',mem_write_mode='selective' if mem else 'broadcast')
    loaded=p.load_state_dict(torch.load(WARM,map_location='cuda',weights_only=True),strict=False)
    assert not loaded.unexpected_keys and all(k.startswith(('lm.','memory.')) for k in loaded.missing_keys)
    p.requires_grad_(False);p.action.decoder.requires_grad_(True);p.memory.requires_grad_(True);p.eval();return p
def decoder_anchor(p):return {name:v.detach().clone() for name,v in p.action.decoder.named_parameters()}
def anchor_loss(p,anchor):
    values=[(v.float()-anchor[name].float()).square().sum() for name,v in p.action.decoder.named_parameters()]
    return torch.stack(values).sum()/sum(v.numel() for v in anchor.values())
def make_optimizer(p):
    groups=[dict(params=list(p.action.decoder.parameters()),lr=2e-4,weight_decay=.01,name='decoder')]
    memory=list(p.memory.parameters())
    if memory:groups.append(dict(params=memory,lr=1e-3,weight_decay=.01,name='memory'))
    return torch.optim.AdamW(groups)
def set_learning_rates(opt,step,steps):
    factor=.5*(1+math.cos(math.pi*step/(steps-1)))
    for group in opt.param_groups:
        start,end=(2e-4,5e-5) if group['name']=='decoder' else (1e-3,2e-4)
        group['lr']=end+(start-end)*factor
def row_losses(z,t,goal):
    loss=(F.cross_entropy(z['dx_logits'][:,0].float(),t[:,0],reduction='none')+F.cross_entropy(z['dy_logits'][:,0].float(),t[:,1],reduction='none'))/2+4*F.cross_entropy(z['channel_logits'][:,0,0].float(),t[:,2],reduction='none')
    if not goal:loss=loss+.25*F.cross_entropy(z['wheel_logits'][:,0].float(),torch.ones(t.size(0),device=t.device,dtype=torch.long),reduction='none')+.1*F.binary_cross_entropy_with_logits(z['text_commit_gate'][:,0].float(),torch.zeros(t.size(0),device=t.device),reduction='none')
    return loss
def sequence_loss(p,items,goal):
    """Mean episode loss. No optimizer/zero_grad; C state rows never mix."""
    device=next(p.parameters()).device;count=len(items)
    amp=lambda:torch.autocast('cuda',dtype=torch.float16) if device.type=='cuda' else nullcontext()
    if not p.num_mem_tokens:
        rows=[];weights=[]
        for episode,stateless in items:
            rows.extend(episode);weights.extend([(1. if goal or r[3]=='choice' else .25)/(len(episode)*count) for r in episode])
        h=torch.cat([r[0].to(device) for r in rows]);states=[r[1] for r in rows];t=torch.tensor([r[2] for r in rows],device=device)
        with amp():loss=row_losses(p.action(h,states),t,goal)
        return (loss*torch.tensor(weights,device=device,dtype=loss.dtype)).sum()
    p.reset_memory();initial=p.memory.reset_state();table=initial.expand(count,-1,-1);losses=[]
    try:
        for tick in range(max(len(ep) for ep,reset in items)):
            active=[i for i,(ep,reset) in enumerate(items) if tick<len(ep)];idx=torch.tensor(active,device=device,dtype=torch.long)
            selected=table.index_select(0,idx);reset=torch.tensor([items[i][1] for i in active],device=device,dtype=torch.bool)[:,None,None]
            p.mem_state=torch.where(reset,initial.expand(len(active),-1,-1),selected)
            rows=[items[i][0][tick] for i in active];h=torch.cat([r[0].to(device) for r in rows]);states=[r[1] for r in rows];t=torch.tensor([r[2] for r in rows],device=device)
            weights=torch.tensor([(1. if goal or r[3]=='choice' else .25)/(len(items[i][0])*count) for i,r in zip(active,rows)],device=device)
            with amp():
                hidden=p.read_write_memory(h);z=p.action(hidden,states);loss=row_losses(z,t,goal)
            losses.append((loss*weights).sum());table=table.index_copy(0,idx,p.mem_state)
        return torch.stack(losses).sum()
    finally:p.reset_memory()
def joint_update(p,opt,memory_items,goal_items,anchor,*,loss_fn=sequence_loss):
    opt.zero_grad(set_to_none=True)
    memory=loss_fn(p,memory_items,False)
    if not torch.isfinite(memory):raise RuntimeError('nonfinite memory loss; no update')
    (.5*memory).backward()
    goal=loss_fn(p,goal_items,True)
    if not torch.isfinite(goal):raise RuntimeError('nonfinite goal loss; no update')
    (.5*goal).backward()
    drift=anchor_loss(p,anchor);(1e-3*drift).backward()
    norm=torch.nn.utils.clip_grad_norm_([v for v in p.parameters() if v.requires_grad],1.)
    if not torch.isfinite(norm):raise RuntimeError('nonfinite joint gradient; no update')
    opt.step()
    return dict(memory_loss=float(memory.detach()),goal_loss=float(goal.detach()),anchor_mse=float(drift.detach()),total_loss=float((.5*memory.detach()+.5*goal.detach()+1e-3*drift.detach())),preclip_norm=float(norm),optimizer_steps=1)
def schedules():
    mr=np.random.default_rng(1202);memory=np.concatenate([mr.permutation(24) for _ in range(11)])[:256].reshape(64,4).tolist()
    gr=np.random.default_rng(1203);modes=[np.concatenate([gr.permutation(14) for _ in range(10)])[:128].reshape(64,2).tolist() for _ in range(2)]
    return dict(memory=memory,goals=[modes[0][i]+modes[1][i] for i in range(64)])
def batch_items(data,arm,schedule,step):
    mode='stateless' if arm.startswith('A') else 'persistent'
    mem=[(data[mode]['memory'][i],arm.startswith('A')) for i in schedule['memory'][step]]
    goals=[]
    for j,i in enumerate(schedule['goals'][step]):
        reset=arm.startswith('A') or j>=2;goals.append((data['stateless' if reset else 'persistent']['goals'][i],reset))
    return mem,goals
def prepare():
    if (ROOT/'prepared.json').exists():raise RuntimeError('refuse preparation overwrite')
    source=json.loads((base.base.ROOT/'provenance.json').read_text());digest=hashlib.sha256(CACHE.read_bytes()).hexdigest();assert digest==source[str(CACHE)]['sha256']
    assert hashlib.sha256(WARM.read_bytes()).hexdigest()=='36a17657f561c41075a17cf08e98e2366c6c1d92b94e1d879c6e76d8c1dbd6fe'
    data=torch.load(CACHE,weights_only=False,map_location='cpu');maxlen=max(len(ep) for mode in data.values() for kind in mode.values() for ep in kind);assert maxlen<=16
    write(ROOT/'recipe.json',RECIPE|dict(cache=str(CACHE),cache_sha256=digest,warm=str(WARM),schedule=schedules(),eval_recipe=ab.RECIPE,max_cached_episode_length=maxlen))
    p=build(8);anchor=decoder_anchor(p);opt=make_optimizer(p);mi,gi=batch_items(data,'C_hit_sel',schedules(),0);torch.cuda.reset_peak_memory_stats()
    # Disposable probe; training arms are rebuilt from the common Gate afterwards.
    stats=joint_update(p,opt,mi,gi,anchor);stats.update(peak=capacity(),decoder_group_lr=opt.param_groups[0]['lr'],memory_group_lr=opt.param_groups[1]['lr'],read_scale=float(p.memory.read_scale.detach()))
    assert all(torch.isfinite(v).all() for v in p.parameters());write(ROOT/'prepared.json',stats);emit(dict(stage='prepared',**stats))
def adapt(arm,data,schedule,deadline):
    p=build(8 if arm.startswith('C') else 0);p.train();anchor=decoder_anchor(p);opt=make_optimizer(p);torch.cuda.reset_peak_memory_stats();events=[]
    for step in range(64):
        if time.monotonic()>deadline:raise TimeoutError('frozen65min wall budget')
        set_learning_rates(opt,step,64);mi,gi=batch_items(data,arm,schedule,step);s=joint_update(p,opt,mi,gi,anchor)
        s.update(step=step+1,decoder_lr=opt.param_groups[0]['lr'],memory_lr=opt.param_groups[1]['lr'] if len(opt.param_groups)>1 else None);events.append(s);capacity()
        if step==0 or (step+1)%8==0:emit(dict(stage='joint',arm=arm,**s,**capacity()))
    p.eval();goals=gate.goals(p);memory=train_memory(p,arm);slots=base.slot_state(p);diag=base.diagnose(p,data['persistent']['goals'][0]) if p.num_mem_tokens else dict(count=0)
    stats=dict(retention=goals,train_memory=memory,slots_after_memory=slots,diagnostics=diag,events=events,skips=0,optimizer_steps=64,decoder_anchor_mse=float(anchor_loss(p,anchor).detach()),peak=capacity())
    torch.save(p.learned_state_dict(),ROOT/(arm+'.pt'));write(ROOT/(arm+'-adaptation.json'),stats)
    emit(dict(stage='retention',arm=arm,goal_clean=goals['clean'],memory_clean=memory['clean'],slots=slots,**capacity()))
    p.reset_memory();del p,opt,anchor;gc.collect();torch.cuda.empty_cache();return stats
def run():
    if (ROOT/'summary.json').exists():raise RuntimeError('refuse result overwrite')
    assert (ROOT/'prepared.json').exists();data=torch.load(CACHE,weights_only=False,map_location='cpu');schedule=schedules();deadline=time.monotonic()+65*60
    r=dict(status='running',phase='fixed practical Confirm',heldout_opened=False,train={},eval={})
    try:
        for arm in ARMS:r['train'][arm]=adapt(arm,data,schedule,deadline);write(ROOT/'summary.json',r)
        require_retention({a:v['retention'] for a,v in r['train'].items()})
        ab.make=build;ab.capacity=capacity;original=ab.metrics
        ab.metrics=lambda rows,times:original(rows,times)|dict(clean=sum(x['success'] and not x['false_clicks'] for x in rows))
        r['heldout_opened']=True
        for arm in ARMS:
            r['eval'][arm]=ab.eval_arm(ROOT,arm,deadline);s=r['eval'][arm];s['synthetic_ui']['clean']=sum(x['success'] and not x['false_clicks'] for x in s['synthetic_ui']['episodes']);s['complete_eval_peak']=capacity();write(ROOT/'summary.json',r)
        r['status']='complete'
    except Exception as e:r.update(status='blocked_or_incomplete',error=repr(e));raise
    finally:write(ROOT/'summary.json',r);emit(dict(stage='closed',status=r['status']))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);args=parser.parse_args();ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.8);{'prepare':prepare,'run':run}[args.stage]()
