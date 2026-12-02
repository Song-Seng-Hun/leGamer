"""Step8 train-only Gate1. Never imports/opens heldout evaluation cohorts."""
import os,sys,json,time,argparse,random,gc
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(REPO/'scripts'))
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
from legamer.adapters.hnets import HNetBCPolicy
from legamer.envs.memory_cue import MemoryCueEnv,MemoryCueOracle,balanced_memory_cases
from eval_memory_ablation import sample,CHECKPOINT,head_loss,ConditionMonitor,step_optimizer
import eval_saturation_gate as gate
ROOT=Path(os.environ.get('LEGAMER_STEP8_RUN_DIR',r'E:\dev\ml_proj\runs\legamer_step8_vision_policy_bridge'))
EYE=Path(r'E:\dev\ml_proj\runs\legamer_step7c_precision_loc\L1_conv_2000\final.pt')
RECIPE={'phase':'Pilot train-only hard Gate1','seed':801,'goal_checks':[500,1000,2000],'memory_checks':[16,32,64],'memory_train_layouts':[600,601],'memory_delay':8,'goal_clean_required':14,'memory_clean_required':6,'pre_tanh_abs_gt5_required_pct_lt':5,'heldout_opened':False,'budget_minutes':40,'memory_goal_rehearsal_steps_per_episode':16,'optimizer':'AdamW lr.0003 wd.0001; train all nonLM parameters; FP16 scaler1 with recorded overflow skip/backoff; clip1','eye_init':'own Step7C L1 Conv encoder weights only; no external weights or benchmark query/heads','trainable':'vision Conv/FiLM/bridge, text projection, native prefix/fusion/action; frozen FP32 LM','goal_loss':'H0 CE(dx/dy)/2+4*CE(LMB)','memory_loss':'same plus wheel/text zero losses via head_loss; wait weight.1, choice1; full episode gradient','inputs':'decoded RGB, natural goal string, observed ActionState and causal session context only','peak_limit_mib':4800}


def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def emit(x):
    print(json.dumps(x),flush=True)
    with (ROOT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(x)+'\n')
def build(mem=0):
    torch.manual_seed(801);np.random.seed(801);random.seed(801)
    p=HNetBCPolicy.from_checkpoint(CHECKPOINT,num_mem_tokens=mem,vision_backend='conv_precision')
    eye=torch.load(EYE,map_location='cpu',weights_only=True)
    p.vision.encoder.load_state_dict({k.removeprefix('encoder.'):v for k,v in eye.items() if k.startswith('encoder.')},strict=True)
    p.train();return p
def action_loss(p,s,target):
    h,st=p.features(s);z=p.action(h,[st]);t=torch.tensor([[target.dx,target.dy,target.commands[0]]],device='cuda')
    return (F.cross_entropy(z['dx_logits'][:,0].float(),t[:,0])+F.cross_entropy(z['dy_logits'][:,0].float(),t[:,1]))/2+4*F.cross_entropy(z['channel_logits'][:,0,0].float(),t[:,2])
def safe_step_optimizer(policy,opt,scaler):
    """Never apply a nonfinite update; let GradScaler consume unscale checks.

    The original shared pilot helper raised before scaler.update(), preventing
    normal loss-scale backoff. This local training boundary records a skip and
    preserves parameters; no model/evaluator threshold is relaxed.
    """
    scaler.unscale_(opt)
    grad=torch.nn.utils.clip_grad_norm_([v for v in policy.parameters() if v.requires_grad],1.)
    if not torch.isfinite(grad):
        scaler.update();opt.zero_grad(set_to_none=True);return 1
    before=scaler.get_scale();scaler.step(opt);scaler.update()
    return int(scaler.get_scale()<before)

step_optimizer=safe_step_optimizer

def capacity():
    a=torch.cuda.max_memory_allocated()/2**20;r=torch.cuda.max_memory_reserved()/2**20
    if a>RECIPE['peak_limit_mib']:raise RuntimeError(f'peak VRAM {a:.1f}MiB exceeds frozen budget')
    return {'allocated_mib':a,'reserved_mib':r}
def train_goal(p,rows,opt,scaler,rng,count,deadline):
    click=[i for i,(_,t) in enumerate(rows) if t.commands[0]==3];move=[i for i,(_,t) in enumerate(rows) if t.commands[0]==0]
    skips=0;start=time.monotonic()
    for i in range(count):
        if time.monotonic()>deadline:raise TimeoutError('Gate1 wall budget')
        group=click if rng.random()<.5 else move;s,t=rows[int(rng.choice(group))]
        p.reset_memory();p.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):loss=action_loss(p,s,t)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite goal loss')
        scaler.scale(loss).backward();skips+=step_optimizer(p,opt,scaler);p.detach_memory();capacity()
        if i==0 or (i+1)%10==0:emit({'stage':'goal_train','local_update':i+1,'loss':float(loss.detach()),'seconds':time.monotonic()-start,'skips':skips,**capacity()})
    return skips
def diagnostics(p,s):
    p.eval();p.reset_memory()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        h,st=p.features(s);a=p.action(h,[st])['dx_logits'][:,0].float()
        p.reset_memory();h,st=p.features(dict(s,images=np.zeros_like(s['images'])));b=p.action(h,[st])['dx_logits'][:,0].float()
        p.reset_memory();h,st=p.features(dict(s,goal_text='A different goal.'));c=p.action(h,[st])['dx_logits'][:,0].float()
    p.reset_memory();return {'blank_action_logit_rms':float((a-b).square().mean().sqrt()),'swapped_goal_logit_rms':float((a-c).square().mean().sqrt())}
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'gate1_sanity.json').exists():raise RuntimeError('refuse overwrite existing gate result')
    write(ROOT/'recipe.json',RECIPE);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.80)
    start=time.monotonic();deadline=start+RECIPE['budget_minutes']*60;p=build();opt=torch.optim.AdamW([v for v in p.parameters() if v.requires_grad],lr=.0003,weight_decay=.0001)
    scaler=torch.amp.GradScaler('cuda',init_scale=1);rng=np.random.default_rng(801)
    rows=[pair for scene in range(400,404) for pair in gate.goal_demonstrations(scene)]
    source_steps=int(os.environ.get('LEGAMER_STEP8_SOURCE_STEPS','0'))
    source=os.environ.get('LEGAMER_STEP8_RESUME_ADAPTER')
    if source:
        loaded=p.load_state_dict(torch.load(source,map_location='cuda',weights_only=True),strict=False)
        assert not loaded.unexpected_keys and all(k.startswith('lm.') for k in loaded.missing_keys)
        click=[i for i,(_,t) in enumerate(rows) if t.commands[0]==3];move=[i for i,(_,t) in enumerate(rows) if t.commands[0]==0]
        for _ in range(source_steps):
            group=click if rng.random()<.5 else move;rng.choice(group)
    torch.cuda.reset_peak_memory_stats();monitor=ConditionMonitor(p.action.decoder.condition)
    result={'phase':'Pilot','status':'running','heldout_opened':False,'goal_checks':[],'memory_checks':[],'goal_rows':len(rows),'skips':0,'initial_diagnostics':diagnostics(p,rows[0][0]),'source_adapter':source,'source_steps_inferred':source_steps,'optimizer_reset':bool(source),'prior_failure_preserved':bool(source)}
    try:
        last=source_steps;goal_ok=False
        for update in RECIPE['goal_checks']:
            result['skips']+=train_goal(p,rows,opt,scaler,rng,update-last,deadline);last=update
            p.eval();g=gate.goals(p);result['goal_checks'].append(g|{'updates':update});write(ROOT/f'train-goals-{update}.json',g)
            emit({'stage':'goal_check','updates':update,'clean':g['clean'],'total':g['total'],'sat':monitor.value(),**capacity()})
            torch.save(p.learned_state_dict(),ROOT/'latest-training-adapter.pt')
            if g['clean']==14 and g['total']==14:goal_ok=True;break
        if not goal_ok:result['status']='goal_gate_failed';return
        oracle=MemoryCueOracle();cases=balanced_memory_cases(8,seed_base=600)
        for update in range(1,max(RECIPE['memory_checks'])+1):
            if time.monotonic()>deadline:raise TimeoutError('Gate1 wall budget')
            scene,cue=cases[(update-1)%len(cases)];env=MemoryCueEnv();env.reset(scene,cue_index=cue,delay_ticks=8)
            p.reset_memory();p.train();opt.zero_grad(set_to_none=True);frames=[];pictures={};losses=[]
            try:
                with p.memory_chunk():
                    while not env.done:
                        s=sample(env.observe(),env.action_state(),f'train-memory-{update}',env.tick,frames,pictures);target=oracle.act(env)
                        with torch.autocast('cuda',dtype=torch.float16):loss=head_loss(p,s,target)*(.1 if env.phase!='choice' else 1.)
                        losses.append(loss);env.step(target)
                    loss=torch.stack(losses).sum()/4
                    scaler.scale(loss).backward();result['skips']+=step_optimizer(p,opt,scaler)
            finally:env.close();p.reset_memory()
            capacity();result['skips']+=train_goal(p,rows,opt,scaler,rng,RECIPE['memory_goal_rehearsal_steps_per_episode'],deadline)
            if update in RECIPE['memory_checks']:
                p.eval();m=gate.memories(p);g=gate.goals(p);sat=monitor.value();diag=diagnostics(p,rows[0][0])
                record={'episodes':update,'memory':m,'goals':g,'saturation':sat,'diagnostics':diag};result['memory_checks'].append(record)
                write(ROOT/f'memory-check-{update}.json',record);emit({'stage':'joint_check','episodes':update,'memory_clean':m['clean'],'goal_clean':g['clean'],'sat':sat,**capacity()})
                if m['clean']>=6 and m['total']==8 and g['clean']==14 and g['total']==14 and sat['abs_gt5_pct']<5 and diag['blank_action_logit_rms']>1e-5:
                    result['status']='gate_pass';torch.save(p.learned_state_dict(),ROOT/'gate-passed.pt');break
        if result['status']!='gate_pass':result['status']='memory_gate_failed'
    except Exception as error:
        result.update(status='error',error=repr(error));raise
    finally:
        p.reset_memory();torch.save(p.learned_state_dict(),ROOT/'final-training-adapter.pt')
        torch.save({'adapter':p.learned_state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'rng':rng.bit_generator.state},ROOT/'training-state.pt')
        result.update(elapsed_s=time.monotonic()-start,saturation=monitor.value(),peak=capacity(),source_step=p.source_step)
        monitor.close();write(ROOT/'gate1_sanity.json',result);emit({'stage':'closed','status':result['status'],'seconds':result['elapsed_s']})
if __name__=='__main__':main()
