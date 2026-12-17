"""Step8B train-only Gate then frozen rehearsal/retention controlled comparison."""
import os,sys,json,time,random,gc,argparse
from pathlib import Path
import numpy as np,torch
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
from legamer.adapters.hnets import HNetBCPolicy
import eval_memory_ablation as ab
import eval_saturation_gate as gate
import eval_step8_policy_bridge as old
from legamer.envs.memory_cue import MemoryCueEnv,MemoryCueOracle,balanced_memory_cases
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step8b_hit_bridge')
EYE=Path(r'E:\dev\ml_proj\runs\legamer_step7c_precision_loc\L2_hit_priors_2000\final.pt')
HAND=Path(r'E:\dev\ml_proj\runs\legamer_step8_vision_policy_bridge\head_sanity\gate-passed.pt')
RECIPE=dict(seed=901,goal_updates=[500,1500],joint_updates=[500,1500],memory_episodes=12,rehearsal_updates=16,
    peak_limit_mib=2560,gate_minutes=30,confirm_minutes=65,goal_retention_required=14,goal_total=14,
    primary='Memory36 clean successes with false-click counts; Goal12/Synthetic12 secondary',
    practical_minimum='retain14/14 train goals; memory gains judged alongside false clicks and memory/runtime cost',
    training='frozen learned eye/LM, decoder-only cached Gate; memory adaptation decoder+MEM with16 goal updates/episode',
    heldout='fixed original Step8 seeds; no heldout tuning',tuning_budget='one bounded train-only Gate schedule; no post-heldout tuning')
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
def emit(x):
    print(json.dumps(x),flush=True)
    with (ROOT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(x)+'\n')
def capacity():
    a=torch.cuda.max_memory_allocated()/2**20;r=torch.cuda.max_memory_reserved()/2**20
    if a>2560:raise RuntimeError(f'allocated {a} exceeds2560MiB')
    return dict(allocated_mib=a,reserved_mib=r)
def build(mem=0):
    torch.manual_seed(901);np.random.seed(901);random.seed(901)
    p=HNetBCPolicy.from_checkpoint(ab.CHECKPOINT,num_mem_tokens=mem,vision_backend='hit_precision')
    eye=torch.load(EYE,map_location='cpu',weights_only=True)
    for name in ('encoder','priors','film'):
        getattr(p.vision,name).load_state_dict({k[len(name)+1:]:v for k,v in eye.items() if k.startswith(name+'.')},strict=True)
    hand=torch.load(HAND,map_location='cpu',weights_only=True)
    prefixes=('goal_text_projection.','goal_projection.','vision_adapter.','action.','fusion.',
              'vision.query.','vision.context_query.','vision.appearance.','vision.role')
    chosen={k:v for k,v in hand.items() if k.startswith(prefixes)}
    state=p.state_dict();assert chosen and all(k in state and v.shape==state[k].shape for k,v in chosen.items())
    load=p.load_state_dict(chosen,strict=False);assert not load.unexpected_keys
    return p
def cache_row(p,s,t):
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):h,st=p.features(s)
    return h.detach().float(),st,(t.dx,t.dy,t.commands[0])
def goal_cache(p):
    rows=[]
    for scene in range(400,404):
        for s,t in gate.goal_demonstrations(scene):p.reset_memory();rows.append(cache_row(p,s,t))
    p.reset_memory();return rows
def memory_cache(p):
    rows=[];oracle=MemoryCueOracle()
    for i,(scene,cue) in enumerate(balanced_memory_cases(8,seed_base=600)):
        env=MemoryCueEnv();env.reset(scene,cue_index=cue,delay_ticks=8);p.reset_memory();frames=[];pictures={}
        try:
            while not env.done:
                s=ab.sample(env.observe(),env.action_state(),f'gate-memory-{i}',env.tick,frames,pictures);t=oracle.act(env)
                rows.append(cache_row(p,s,t));env.step(t)
        finally:env.close();p.reset_memory()
    return rows
def gpu_probe():
    p=build(8);p.train();s,t=next(gate.goal_demonstrations(400));torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda',dtype=torch.float16):loss=old.action_loss(p,s,t)
    loss.backward()
    names=['vision.encoder.patch_embed.proj.weight','vision.priors.project.weight','vision.film.affine.weight']
    grads={k:dict(finite=bool(torch.isfinite(v.grad).all()),norm=float(v.grad.float().norm())) for k,v in p.named_parameters() if k in names and v.grad is not None}
    assert len(grads)==3 and all(x['finite'] and x['norm']>0 for x in grads.values())
    result=dict(loss=float(loss.detach()),grads=grads,peak=capacity(),source_step=p.source_step)
    write(ROOT/'gpu-probe.json',result);emit(dict(stage='gpu_probe',**result));del p;gc.collect();torch.cuda.empty_cache()
def run_gate():
    out=ROOT/'gate';out.mkdir(exist_ok=False);write(out/'recipe.json',RECIPE)
    start=time.monotonic();deadline=start+RECIPE['gate_minutes']*60;p=build();p.requires_grad_(False);p.action.decoder.requires_grad_(True);p.eval()
    torch.cuda.reset_peak_memory_stats();goal=goal_cache(p);memory=memory_cache(p)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        x=torch.cat([torch.cat([h[:,0],p.action.state_encoder([st])[:,0]],-1).float() for h,st,_ in goal+memory])
    p.action.decoder.condition.calibrate(x);torch.save({'goal':goal,'memory':memory},out/'training-cache.pt')
    opt=torch.optim.AdamW(p.action.decoder.parameters(),lr=.001);rng=np.random.default_rng(902);monitor=ab.ConditionMonitor(p.action.decoder.condition)
    result=dict(status='running',heldout_opened=False,goal_checks=[],joint_checks=[],goal_rows=len(goal),memory_rows=len(memory))
    try:
        ok=False;last=0
        for n in RECIPE['goal_updates']:
            if time.monotonic()>deadline:raise TimeoutError('Gate wall budget')
            loss=gate.train(p,goal,opt,rng,n-last);last=n;g=gate.goals(p);result['goal_checks'].append(dict(updates=n,goals=g))
            emit(dict(stage='gate_goals',updates=n,clean=g['clean'],loss=loss));write(out/f'goal-{n}.json',g)
            if g['clean']==14:ok=True;break
        if not ok:result['status']='goal_gate_failed';return
        last=0
        for n in RECIPE['joint_updates']:
            if time.monotonic()>deadline:raise TimeoutError('Gate wall budget')
            loss=gate.train(p,goal+memory,opt,rng,n-last);last=n;m=gate.memories(p);g=gate.goals(p);sat=monitor.value();diag=old.diagnostics(p,next(gate.goal_demonstrations(400))[0])
            record=dict(updates=n,goals=g,memory=m,saturation=sat,diagnostics=diag);result['joint_checks'].append(record);write(out/f'joint-{n}.json',record)
            emit(dict(stage='gate_joint',updates=n,goals=g['clean'],memory=m['clean'],sat=sat,diag=diag,loss=loss))
            if g['clean']==14 and m['clean']>=6 and sat['abs_gt5_pct']<5 and diag['blank_action_logit_rms']>1e-5:
                result['status']='gate_pass';torch.save(p.learned_state_dict(),out/'gate-passed.pt');break
        if result['status']!='gate_pass':result['status']='memory_gate_failed'
    except Exception as e:result.update(status='error',error=repr(e));raise
    finally:
        torch.save(p.learned_state_dict(),out/'final.pt');result.update(elapsed_s=time.monotonic()-start,peak=capacity(),saturation=monitor.value());monitor.close();write(out/'summary.json',result);emit(dict(stage='gate_closed',status=result['status'],seconds=result['elapsed_s']))

def interleave(cases,memory_update,rehearse):
    for index,case in enumerate(cases):
        memory_update(index,case);rehearse(index)
def require_retention(results):
    if set(results)!=set(('A_hit','B_hit','C_hit')) or any(r['clean']!=14 or r['total']!=14 for r in results.values()):
        raise RuntimeError('post-adaptation train-goal retention failed; heldout refused')
def adapt(out,arm,deadline):
    p=build(8 if arm.startswith('C') else 0);loaded=p.load_state_dict(torch.load(ROOT/'gate/gate-passed.pt',map_location='cuda',weights_only=True),strict=False)
    assert not loaded.unexpected_keys and all(k.startswith(('lm.','memory.')) for k in loaded.missing_keys)
    p.requires_grad_(False);p.action.decoder.requires_grad_(True);p.memory.requires_grad_(True)
    opt=torch.optim.AdamW([v for v in p.parameters() if v.requires_grad],lr=.001);scaler=torch.amp.GradScaler('cuda',init_scale=1);rng=np.random.default_rng(903)
    goals=goal_cache(p);monitor=ab.ConditionMonitor(p.action.decoder.condition);skips=0;torch.cuda.reset_peak_memory_stats();oracle=MemoryCueOracle();events=[]
    def memory_update(index,case):
        nonlocal skips
        if time.monotonic()>deadline:raise TimeoutError('Confirm wall budget')
        env=MemoryCueEnv();env.reset(case[0],cue_index=case[1],delay_ticks=8);p.reset_memory();p.train();opt.zero_grad(set_to_none=True);frames=[];pictures={};chunk=[]
        try:
            with p.memory_chunk():
                while not env.done:
                    if arm.startswith('A'):p.reset_memory('stateless_baseline')
                    phase=env.phase;s=ab.sample(env.observe(),env.action_state(),f'adapt-{index}',env.tick,frames,pictures);t=oracle.act(env)
                    with torch.autocast('cuda',dtype=torch.float16):loss=ab.head_loss(p,s,t)*(.05 if phase!='choice' else 1.)
                    if not torch.isfinite(loss):raise RuntimeError('nonfinite adaptation loss')
                    chunk.append(loss);env.step(t)
                    if len(chunk)==16 or env.done:scaler.scale(torch.stack(chunk).sum()/4).backward();p.detach_memory();chunk=[]
                skips+=old.safe_step_optimizer(p,opt,scaler)
        finally:env.close();p.reset_memory()
        events.append(dict(kind='memory',index=index));capacity()
    def rehearse(index):
        nonlocal goals
        if arm.startswith('C'):goals=goal_cache(p)
        loss=gate.train(p,goals,opt,rng,16);events.append(dict(kind='goal_rehearsal',index=index,updates=16,features_refreshed=arm.startswith('C')))
        emit(dict(stage='adapt_rehearsal',arm=arm,episode=index+1,loss=loss,skips=skips,**capacity()))
    interleave(balanced_memory_cases(12,seed_base=1600),memory_update,rehearse)
    p.eval();retention=gate.goals(p);stats=dict(retention=retention,events=events,skips=skips,peak=capacity(),saturation=monitor.value());monitor.close()
    torch.save(p.learned_state_dict(),out/(arm+'.pt'));write(out/(arm+'-adaptation.json'),stats);emit(dict(stage='retention',arm=arm,clean=retention['clean']))
    del p,opt;gc.collect();torch.cuda.empty_cache();return stats
def run_confirm():
    g=json.loads((ROOT/'gate/summary.json').read_text());assert g['status']=='gate_pass'
    out=ROOT/'confirm';out.mkdir(exist_ok=False);write(out/'recipe.json',RECIPE|dict(phase='Confirm practical fixed recipe comparison',arms=['A_hit','B_hit','C_hit'],eval_recipe=ab.RECIPE))
    deadline=time.monotonic()+RECIPE['confirm_minutes']*60;result=dict(status='running',heldout_opened=False,train={},eval={})
    try:
        for arm in ('A_hit','B_hit','C_hit'):result['train'][arm]=adapt(out,arm,deadline);write(out/'summary.json',result)
        require_retention({arm:r['retention'] for arm,r in result['train'].items()})
        ab.make=build;ab.capacity=capacity
        original=ab.metrics
        def metrics(rows,timings):return original(rows,timings)|dict(clean=sum(bool(r['success']) and r['false_clicks']==0 for r in rows))
        ab.metrics=metrics;result['heldout_opened']=True
        for arm in ('A_hit','B_hit','C_hit'):
            result['eval'][arm]=ab.eval_arm(out,arm,deadline)
            synth=result['eval'][arm]['synthetic_ui'];synth['clean']=sum(bool(r['success']) and r['false_clicks']==0 for r in synth['episodes']);write(out/'summary.json',result)
        result['status']='complete'
    except Exception as e:result.update(status='blocked_or_incomplete',error=repr(e));raise
    finally:write(out/'summary.json',result);emit(dict(stage='confirm_closed',status=result['status']))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['probe','gate','confirm']);args=parser.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.8)
    {'probe':gpu_probe,'gate':run_gate,'confirm':run_confirm}[args.stage]()
