"""Step8D fixed selective-memory recipe; no heldout until live retention passes."""
import os,sys,json,time,gc,hashlib,random,argparse
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
from legamer.adapters.hnets import HNetBCPolicy
import eval_step8c_mem8_postcenter as base
ab=base.ab;gate=base.gate
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step8d_mem8_selective');CACHE=base.ROOT/'train-cache.pt';WARM=base.WARM
ARMS=('A_hit','B_hit','C_hit_sel')
RECIPE=dict(seed=1101,memory_updates=48,unique_memory_episodes=24,goal_updates_per_memory=2,goal_modes=['persistent','stateless'],
    memory_order_seed=1102,goal_order_seed=1103,wait_weight=.25,choice_weight=1.,lr=.001,weight_decay=.01,clip=1.,tbptt=16,
    loss='reuse Step8C episode-mean H0 dx/dy CE+4LMB; memory .25wheelCE+.1textBCE; frozen calibration',
    feature_cache='immutable Step8C actual native base_hidden sequences; independent post-center memory',
    wall_minutes=65,peak_limit_mib=2560,retention='ALL3 clean14/14 live original train-goal sanity before heldout',
    architecture='post_center selective; orthogonal unit-RMS initial content + persistent orthogonal addresses; inputLN/querykeyLN;attention scale.25;affine-free writeLN',
    practical_minimum='retain goals; judge memory clean gain alongside false clicks and total cost; no isolated placement claim',
    tuning_budget='one fixed recipe/seed; no quality repairs or heldout retuning')
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
def emit(x):
    print(json.dumps(x),flush=True)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(x)+'\n')
def capacity():
    a=torch.cuda.max_memory_allocated()/2**20;r=torch.cuda.max_memory_reserved()/2**20
    if a>2560:raise RuntimeError(f'allocated{a} over2560MiB')
    return dict(allocated_mib=a,reserved_mib=r)
def build(mem=0):
    torch.manual_seed(1101);np.random.seed(1101);random.seed(1101)
    p=HNetBCPolicy.from_checkpoint(ab.CHECKPOINT,num_mem_tokens=mem,vision_backend='hit_precision',mem_placement='post_center' if mem else 'pre_center',mem_write_mode='selective' if mem else 'broadcast')
    loaded=p.load_state_dict(torch.load(WARM,map_location='cuda',weights_only=True),strict=False)
    assert not loaded.unexpected_keys and all(k.startswith(('lm.','memory.')) for k in loaded.missing_keys)
    p.requires_grad_(False);p.action.decoder.requires_grad_(True);p.memory.requires_grad_(True);p.eval();return p
def require_retention(results):
    if set(results)!=set(ARMS) or any(r['clean']!=14 or r['total']!=14 for r in results.values()):
        raise RuntimeError('all3 clean14/14 retention required; heldout refused')
def slot_state(p):
    if not p.num_mem_tokens:return dict(count=0)
    state=p.mem_state if p.mem_state is not None else p.memory.reset_state();x=state.detach().float()[0];mask=~torch.eye(8,device=x.device,dtype=torch.bool)
    with torch.autocast(x.device.type,enabled=False):
        u=F.normalize(x,dim=-1);cosine=float((u@u.T)[mask].abs().mean())
    return dict(count=8,read_scale=float(p.memory.read_scale.detach()),state_norm=float(x.norm()),slot_norm_mean=float(x.norm(dim=-1).mean()),
        mean_abs_cos=cosine,inter_slot_std=float(x.std(0,unbiased=False).mean()))
def diagnose(p,rows):
    """Actual TRAIN episode; detached instrumentation, no parameter update."""
    if not p.num_mem_tokens:return dict(count=0)
    p.reset_memory();initial=slot_state(p);events=[];reads=[];pre=[];oldweights=p.memory._slot_weights;oldread=p.memory.read
    def weights(*args,**kwargs):
        w=oldweights(*args,**kwargs);v=w.detach().float();events.append(dict(kind='write' if kwargs['write'] else 'read',max=float(v.max(-1).values.mean()),entropy=float(-(v*v.clamp_min(1e-20).log()).sum(-1).mean())));return w
    def read(h,s):
        out=oldread(h,s);reads.append(dict(base_dtype=str(h.dtype),residual_rms=float((out.detach().float()-h.detach().float()).square().mean().sqrt())));return out
    p.memory._slot_weights=weights;p.memory.read=read;handle=p.memory.write_norm.register_forward_hook(lambda m,a,z:pre.append(z.detach().float()))
    after4=None
    try:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            # Four real consecutive base snapshots; if an episode is shorter,
            # report its actual length rather than silently inventing steps.
            for i,(h,st,t,phase) in enumerate(rows):
                p.read_write_memory(h.to('cuda'))
                if i==3:after4=slot_state(p)
        final=slot_state(p)
    finally:p.memory._slot_weights=oldweights;p.memory.read=oldread;handle.remove()
    x=torch.cat([t.flatten() for t in pre]);read_events=[x for x in events if x['kind']=='read'];write_events=[x for x in events if x['kind']=='write']
    return dict(source='one fixed TRAIN goal episode; no parameter updates',steps=len(rows),initial=initial,after4=after4,final=final,
        write_pre_tanh_abs_gt5_fraction=float((x.abs()>5).float().mean()),write_pre_tanh_max=float(x.abs().max()),
        read_first=read_events[0],read_last=read_events[-1],write_first=write_events[0],write_last=write_events[-1],
        residual_rms=[x['residual_rms'] for x in reads],raw_attention=events)
def schedules():
    mr=np.random.default_rng(1102);order=np.concatenate([mr.permutation(24),mr.permutation(24)]).tolist()
    gr=np.random.default_rng(1103);modes=[]
    for _ in range(2):modes.append(np.concatenate([gr.permutation(14) for _ in range(4)])[:48].tolist())
    return dict(memory_indices=order,goal_indices=[[modes[0][i],modes[1][i]] for i in range(48)])
def prepare():
    if (ROOT/'prepared.json').exists():raise RuntimeError('refuse preparation overwrite')
    source=json.loads((base.ROOT/'provenance.json').read_text());digest=hashlib.sha256(CACHE.read_bytes()).hexdigest();assert digest==source[str(CACHE)]['sha256']
    assert hashlib.sha256(WARM.read_bytes()).hexdigest()=='36a17657f561c41075a17cf08e98e2366c6c1d92b94e1d879c6e76d8c1dbd6fe'
    data=torch.load(CACHE,weights_only=False,map_location='cpu');assert all(len(v['memory'])==24 and len(v['goals'])==14 for v in data.values())
    write(ROOT/'recipe.json',RECIPE|dict(cache=str(CACHE),cache_sha256=digest,warm=str(WARM),schedule=schedules(),eval_recipe=ab.RECIPE))
    p=build(0);c=build(8);samples=[];first=None
    for s,t in gate.goal_demonstrations(400):
        if first is None:first=s['episode_id']
        if s['episode_id']!=first:break
        samples.append(s)
    cache=data['persistent']['goals'][0];diff=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for s,row in zip(samples,cache):
            h,st=p.features(s);v,vt=c.features(s);assert torch.equal(h,row[0].to('cuda')) and torch.equal(h,v)
            a=p.action(h,[st]);b=c.action(v,[vt]);assert torch.equal(a['coarse_logits'],b['coarse_logits']) and torch.equal(a['channel_logits'],b['channel_logits'])
        p.reset_memory();c.reset_memory();c.memory.read_scale.fill_(.2);live=[c.features(s)[0] for s in samples];c.reset_memory()
        for row,expected in zip(cache,live):
            actual=c.read_write_memory(row[0].to('cuda'));diff.append(float((actual-expected).abs().max()));assert torch.equal(actual,expected)
        c.memory.read_scale.zero_()
    diagnostics=diagnose(c,cache);assert diagnostics['after4'] is not None
    assert diagnostics['after4']['mean_abs_cos']<.95 and diagnostics['after4']['inter_slot_std']>1e-4
    assert diagnostics['write_pre_tanh_abs_gt5_fraction']<.05 and diagnostics['read_first']['max']<.9 and diagnostics['write_first']['max']<.9
    write(ROOT/'prepared.json',dict(zero_init_exact=True,immutable_cache_live_exact=True,opened_gate_cached_live_max_abs=diff,diagnostics=diagnostics,peak=capacity()))
    emit(dict(stage='prepared',cached_live_diff=diff,diversity4=diagnostics['after4'],saturation=diagnostics['write_pre_tanh_abs_gt5_fraction']))
def adapt(arm,data,schedule,deadline):
    p=build(8 if arm.startswith('C') else 0);p.train();torch.cuda.reset_peak_memory_stats();opt=torch.optim.AdamW([v for v in p.parameters() if v.requires_grad],lr=.001,weight_decay=.01)
    initial=diagnose(p,data['persistent']['goals'][0]) if p.num_mem_tokens else dict(count=0);events=[]
    for i,index in enumerate(schedule['memory_indices']):
        mode='stateless' if arm.startswith('A') else 'persistent'
        mloss=base.episode_update(p,data[mode]['memory'][index],opt,arm.startswith('A'),False,deadline);gloss=[]
        for j,goal_index in enumerate(schedule['goal_indices'][i]):
            stateless=arm.startswith('A') or j==1;pool=data['stateless' if stateless else 'persistent']['goals']
            gloss.append(base.episode_update(p,pool[goal_index],opt,stateless,True,deadline))
        events.append(dict(update=i+1,memory_index=index,memory_loss=mloss,goal_loss=float(np.mean(gloss)),goal_updates=2))
        if (i+1)%4==0:emit(dict(stage='adapt',arm=arm,**events[-1],**capacity()))
    p.eval();retention=gate.goals(p);memory=base.train_memory(p,arm);slots=slot_state(p);final=diagnose(p,data['persistent']['goals'][0]) if p.num_mem_tokens else dict(count=0)
    result=dict(retention=retention,train_memory=memory,slots_after_memory=slots,initial_diagnostics=initial,final_diagnostics=final,events=events,skips=0,peak=capacity())
    torch.save(p.learned_state_dict(),ROOT/(arm+'.pt'));write(ROOT/(arm+'-adaptation.json'),result)
    emit(dict(stage='retention',arm=arm,goal_clean=retention['clean'],memory_clean=memory['clean'],slots=slots,**capacity()))
    p.reset_memory();del p,opt;gc.collect();torch.cuda.empty_cache();return result
def run():
    if (ROOT/'summary.json').exists():raise RuntimeError('refuse result overwrite')
    assert json.loads((ROOT/'prepared.json').read_text())['zero_init_exact']
    data=torch.load(CACHE,weights_only=False,map_location='cpu');schedule=schedules();deadline=time.monotonic()+65*60
    result=dict(status='running',heldout_opened=False,train={},eval={},phase='fixed practical Confirm')
    try:
        for arm in ARMS:result['train'][arm]=adapt(arm,data,schedule,deadline);write(ROOT/'summary.json',result)
        require_retention({a:x['retention'] for a,x in result['train'].items()})
        ab.make=build;ab.capacity=capacity;original=ab.metrics
        ab.metrics=lambda rows,timings:original(rows,timings)|dict(clean=sum(x['success'] and not x['false_clicks'] for x in rows))
        result['heldout_opened']=True
        for arm in ARMS:
            result['eval'][arm]=ab.eval_arm(ROOT,arm,deadline);r=result['eval'][arm];r['synthetic_ui']['clean']=sum(x['success'] and not x['false_clicks'] for x in r['synthetic_ui']['episodes']);r['complete_eval_peak']=capacity();write(ROOT/'summary.json',result)
        result['status']='complete'
    except Exception as e:result.update(status='blocked_or_incomplete',error=repr(e));raise
    finally:write(ROOT/'summary.json',result);emit(dict(stage='closed',status=result['status']))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','run']);args=parser.parse_args();ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.8);{'prepare':prepare,'run':run}[args.stage]()
