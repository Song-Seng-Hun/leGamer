"""Step8C: fixed post-center cached episode training, then strict live guard."""
import os,sys,json,time,gc,hashlib,argparse,random
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
from legamer.adapters.hnets import HNetBCPolicy
import eval_memory_ablation as ab
import eval_saturation_gate as gate
from legamer.envs.memory_cue import MemoryCueEnv,MemoryCueOracle,balanced_memory_cases
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step8c_mem8_postcenter')
WARM=Path(r'E:\dev\ml_proj\runs\legamer_step8b_hit_bridge\gate\gate-passed.pt')
ARMS=('A_hit','B_hit','C_hit_post')
RECIPE=dict(seed=1001,memory_episodes=24,goal_episodes_per_round=16,persistent_goal_updates=8,stateless_goal_updates=8,
    memory_seed_base=1600,delay=8,lr=.001,weight_decay=.01,clip=1.,wait_weight=.25,choice_weight=1.,tbptt=16,
    wall_minutes=65,peak_limit_mib=2560,strict_retention='all3 clean14/14 on original stateless live goal sanity',
    trainable='decoder + C memory only; native base cache frozen; gradients through causal MEM reads/writes',
    goal_loss='mean dx/dy CE +4 LMB CE; real causal oracle episodes; persistent and stateless modes balanced',
    memory_aux_loss='preserve prior memory helper: .25 wheel CE class1 and .1 text-commit BCE0',
    primary='goal retention and Memory36 clean/false clicks; product recipe comparison single seed',
    practical_minimum='all-arm retention; memory clean benefit assessed with false clicks and runtime/VRAM',
    tuning_budget='one frozen recipe; no quality repairs or heldout retuning')
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
def emit(x):
    print(json.dumps(x),flush=True)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(x)+'\n')
def capacity():
    a=torch.cuda.max_memory_allocated()/2**20;r=torch.cuda.max_memory_reserved()/2**20
    if a>2560:raise RuntimeError(f'peak {a}MiB over2560')
    return dict(allocated_mib=a,reserved_mib=r)
def build(mem=0):
    torch.manual_seed(1001);np.random.seed(1001);random.seed(1001)
    p=HNetBCPolicy.from_checkpoint(ab.CHECKPOINT,num_mem_tokens=mem,vision_backend='hit_precision',mem_placement='post_center' if mem else 'pre_center')
    load=p.load_state_dict(torch.load(WARM,map_location='cuda',weights_only=True),strict=False)
    assert not load.unexpected_keys and all(k.startswith(('lm.','memory.')) for k in load.missing_keys)
    p.requires_grad_(False);p.action.decoder.requires_grad_(True);p.memory.requires_grad_(True);p.eval();return p
def require_retention(results):
    if set(results)!=set(ARMS) or any(v['clean']!=14 or v['total']!=14 for v in results.values()):
        raise RuntimeError('all-arm14/14 live retention required; heldout refused')
def rows_for_goals(p,stateless):
    episodes=[];last=None
    for scene in range(400,404):
        for s,t in gate.goal_demonstrations(scene):
            episode=s['episode_id']
            if episode!=last:
                episodes.append([]);p.reset_memory();last=episode
            if stateless:p.reset_memory()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):h,st=p.features(s)
            episodes[-1].append((h.detach().cpu(),st,(t.dx,t.dy,t.commands[0]),'goal'))
    p.reset_memory();assert len(episodes)==14;return episodes
def rows_for_memory(p,cases,stateless,prefix):
    episodes=[];oracle=MemoryCueOracle()
    for i,(scene,cue) in enumerate(cases):
        env=MemoryCueEnv();env.reset(scene,cue_index=cue,delay_ticks=8);p.reset_memory();frames=[];pictures={};rows=[]
        try:
            while not env.done:
                if stateless:p.reset_memory()
                s=ab.sample(env.observe(),env.action_state(),f'{prefix}-{i}',env.tick,frames,pictures);t=oracle.act(env);phase=env.phase
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):h,st=p.features(s)
                rows.append((h.detach().cpu(),st,(t.dx,t.dy,t.commands[0]),phase));env.step(t)
        finally:env.close();p.reset_memory()
        episodes.append(rows)
    return episodes
def prepare():
    if (ROOT/'train-cache.pt').exists():raise RuntimeError('refuse cache overwrite')
    parent=json.loads((WARM.parent/'summary.json').read_text());joint=parent['joint_checks'][-1]
    assert parent['status']=='gate_pass' and joint['goals']['clean']==14 and joint['memory']['clean']==8
    digest=hashlib.sha256(WARM.read_bytes()).hexdigest();assert digest=='36a17657f561c41075a17cf08e98e2366c6c1d92b94e1d879c6e76d8c1dbd6fe'
    recipe=RECIPE|dict(warm_sha256=digest,eval_recipe=ab.RECIPE,phase='Pilot cache/verification then fixed practical Confirm')
    write(ROOT/'recipe.json',recipe);p=build(0);c=build(8);s,_=next(gate.goal_demonstrations(400))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        h,st=p.features(s);v,vt=c.features(s);a=p.action(h,[st]);b=c.action(v,[vt])
    assert torch.equal(h,v) and all(torch.equal(a[k],b[k]) for k in ('dx_logits','dy_logits','channel_logits'))
    p.reset_memory();c.reset_memory()
    with torch.no_grad():c.memory.read_scale.fill_(.2)
    parity=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        bases=[];live=[]
        for sample,_ in list(gate.goal_demonstrations(400))[:3]:
            if sample['episode_id']!=s['episode_id']:break
            bases.append(p.features(sample)[0]);live.append(c.features(sample)[0])
        c.reset_memory()
        for base,expected in zip(bases,live):
            actual=c.read_write_memory(base);parity.append(float((actual-expected).abs().max()));assert torch.equal(actual,expected)
    write(ROOT/'gpu-parity.json',dict(zero_init_hidden_logits_exact=True,nonzero_gate_cached_live_max_abs=parity,peak=capacity()));del c;gc.collect();torch.cuda.empty_cache()
    start=time.monotonic();data={}
    for mode,stateless in [('stateless',True),('persistent',False)]:
        data[mode]=dict(goals=rows_for_goals(p,stateless),memory=rows_for_memory(p,balanced_memory_cases(24,seed_base=1600),stateless,mode))
        emit(dict(stage='cache',mode=mode,goals=len(data[mode]['goals']),memory=len(data[mode]['memory']),seconds=time.monotonic()-start))
    torch.save(data,ROOT/'train-cache.pt');p.reset_memory();del p;gc.collect();torch.cuda.empty_cache()
def loss_at(p,h,st,target,goal):
    z=p.action(h,[st]);t=torch.tensor(target,device='cuda')
    loss=(F.cross_entropy(z['dx_logits'][:,0].float(),t[0].view(1))+F.cross_entropy(z['dy_logits'][:,0].float(),t[1].view(1)))/2+4*F.cross_entropy(z['channel_logits'][:,0,0].float(),t[2].view(1))
    if not goal:loss=loss+.25*F.cross_entropy(z['wheel_logits'][:,0].float(),torch.ones(1,device='cuda',dtype=torch.long))+.1*F.binary_cross_entropy_with_logits(z['text_commit_gate'][:,0].float(),torch.zeros(1,device='cuda'))
    return loss
def episode_update(p,rows,opt,stateless,goal,deadline):
    p.reset_memory();opt.zero_grad(set_to_none=True);chunk=[];total=0.;count=0
    for i,(base,st,target,phase) in enumerate(rows):
        if time.monotonic()>deadline:raise TimeoutError('frozen wall budget')
        if stateless:p.mem_state=p.memory.reset_state()
        with torch.autocast('cuda',dtype=torch.float16):
            h=p.read_write_memory(base.to('cuda'));loss=loss_at(p,h,st,target,goal)*(1. if goal or phase=='choice' else .25)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite episode loss')
        chunk.append(loss);total+=float(loss.detach());count+=1
        if len(chunk)==16 or i==len(rows)-1:
            # Normalization uses full episode length, not the final TBPTT tail.
            (torch.stack(chunk).sum()/len(rows)).backward();p.detach_memory();chunk=[]
    grad=torch.nn.utils.clip_grad_norm_([v for v in p.parameters() if v.requires_grad],1.)
    if not torch.isfinite(grad):raise RuntimeError('nonfinite gradient; no update')
    opt.step();p.reset_memory();capacity();return total/count
def memory_diagnostics(p):
    if not p.num_mem_tokens:return dict(count=0)
    state=p.mem_state if p.mem_state is not None else p.memory.reset_state();x=state.detach().float()[0]
    u=F.normalize(x,dim=-1);cos=u@u.T;mask=~torch.eye(8,device=x.device,dtype=torch.bool)
    return dict(count=8,read_scale=float(p.memory.read_scale.detach()),tanh_gate=float(p.memory.read_scale.detach().tanh()),state_norm=float(x.norm()),slot_norm_mean=float(x.norm(dim=-1).mean()),offdiag_abs_cos=float(cos[mask].abs().mean()),slot_std_mean=float(x.std(0,unbiased=False).mean()))
def train_memory(p,arm):
    """Match A's per-decision reset; shared sanity helper is persistent by default."""
    if not arm.startswith('A'):return gate.memories(p)|dict(mode='persistent')
    original=p.predict;counts=[]
    def predict(sample):
        p.reset_memory('stateless_baseline')
        counts.append((p.session.center_state or {}).get('count',0))
        return original(sample)
    p.predict=predict
    try:result=gate.memories(p)
    finally:p.predict=original
    return result|dict(mode='stateless',decision_calls=len(counts),center_count_before_predict_max=max(counts,default=0))

def adapt(arm,data,deadline):
    p=build(8 if arm.startswith('C') else 0);p.train();torch.cuda.reset_peak_memory_stats();opt=torch.optim.AdamW([v for v in p.parameters() if v.requires_grad],lr=.001,weight_decay=.01)
    mode='stateless' if arm.startswith('A') else 'persistent';mem=data[mode]['memory'];events=[];rng=np.random.default_rng(1002)
    for i,rows in enumerate(mem):
        mloss=episode_update(p,rows,opt,arm.startswith('A'),False,deadline);gloss=[]
        for j in range(16):
            stateless=arm.startswith('A') or j>=8;pool=data['stateless' if stateless else 'persistent']['goals'];index=int(rng.integers(14))
            gloss.append(episode_update(p,pool[index],opt,stateless,True,deadline))
        events.append(dict(episode=i+1,memory_loss=mloss,goal_loss=float(np.mean(gloss)),goal_episodes=16))
        emit(dict(stage='adapt',arm=arm,**events[-1],**capacity()))
    p.eval();retention=gate.goals(p);memory=train_memory(p,arm);diagnostic=memory_diagnostics(p)
    stats=dict(retention=retention,train_memory=memory,slots=diagnostic,events=events,skips=0,peak=capacity())
    torch.save(p.learned_state_dict(),ROOT/(arm+'.pt'));write(ROOT/(arm+'-adaptation.json'),stats)
    emit(dict(stage='retention',arm=arm,goals=retention['clean'],memory=memory['clean'],slots=diagnostic,**capacity()))
    del p,opt;gc.collect();torch.cuda.empty_cache();return stats
def main():
    if (ROOT/'summary.json').exists():raise RuntimeError('refuse result overwrite')
    write(ROOT/'confirm-recipe.json',RECIPE|dict(phase='Confirm frozen before adaptation; preparation recipe preserved',note='Prior memory wheel/text auxiliary losses preserved before any adaptation result. Goal losses unchanged.'))
    data=torch.load(ROOT/'train-cache.pt',weights_only=False,map_location='cpu');deadline=time.monotonic()+65*60
    result=dict(status='running',heldout_opened=False,train={},eval={},phase='fixed practical Confirm')
    try:
        for arm in ARMS:result['train'][arm]=adapt(arm,data,deadline);write(ROOT/'summary.json',result)
        require_retention({a:v['retention'] for a,v in result['train'].items()})
        ab.make=build;ab.capacity=capacity;original=ab.metrics
        ab.metrics=lambda rows,timings:original(rows,timings)|dict(clean=sum(r['success'] and not r['false_clicks'] for r in rows))
        result['heldout_opened']=True
        for arm in ARMS:
            result['eval'][arm]=ab.eval_arm(ROOT,arm,deadline);r=result['eval'][arm];r['synthetic_ui']['clean']=sum(x['success'] and not x['false_clicks'] for x in r['synthetic_ui']['episodes']);r['complete_eval_peak']=capacity();write(ROOT/'summary.json',result)
        result['status']='complete'
    except Exception as e:result.update(status='blocked_or_incomplete',error=repr(e));raise
    finally:write(ROOT/'summary.json',result);emit(dict(stage='closed',status=result['status']))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);args=parser.parse_args();ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.8);{'prepare':prepare,'run':main}[args.stage]()
