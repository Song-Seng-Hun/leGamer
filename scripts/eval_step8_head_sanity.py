"""One bounded train-only head isolation/calibration repair after collapsed Gate.
The policy implementation still supports end-to-end gradients. This control
freezes learned features, calibrates on TRAIN ONLY, and fits the action decoder.
No architecture/evaluator thresholds or heldout samples are changed.
"""
import os,sys,json,time
from pathlib import Path
import torch,numpy as np
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(REPO/'scripts'))
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
import eval_step8_policy_bridge as work
from eval_memory_ablation import sample,ConditionMonitor
from legamer.envs.memory_cue import MemoryCueEnv,MemoryCueOracle,balanced_memory_cases
gate=work.gate;ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step8_vision_policy_bridge');OUT=ROOT/'head_sanity'


def cache_row(p,s,target):
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):h,state=p.features(s)
    return h.detach().float(),state,(target.dx,target.dy,target.commands[0])


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'gate1_sanity.json').exists():raise RuntimeError('refuse overwrite head isolation result')
    start=time.monotonic();deadline=start+20*60
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.8);torch.cuda.reset_peak_memory_stats()
    p=work.build();load=p.load_state_dict(torch.load(ROOT/'repaired_scale1/latest-training-adapter.pt',map_location='cuda',weights_only=True),strict=False)
    assert not load.unexpected_keys and all(k.startswith('lm.') for k in load.missing_keys)
    p.requires_grad_(False);p.action.decoder.requires_grad_(True);p.eval();rng=np.random.default_rng(802)
    recipe={'phase':'single bounded train-only head isolation/quality repair','source':'repaired_scale1 500-update exact checkpoint (353 inferred original +147 continuation; optimizer reset noted)','trainable':'decoder only; full policy body frozen for cached-feature sanity; end-to-end capability separately tested','calibration':'one frozen mean/std fit on all train goal+memory feature inputs; floor.01 unchanged','goal_head_updates':[500,1500],'joint_head_updates':[500,1500],'batch':32,'optimizer':'AdamW .001 wd.01; F32 head cached training, live policy eval FP16','hard_gates':'14/14 clean goals;>=6/8 clean memory;pre-tanh abs>5 fraction<5%;image sensitivity>1e-5','heldout_opened':False,'wall_minutes':20,'no_further_quality_repairs':True}
    work.write(OUT/'recipe.json',recipe);goal=[];memory=[]
    for scene in range(400,404):
        for s,t in gate.goal_demonstrations(scene):p.reset_memory();goal.append(cache_row(p,s,t))
    oracle=MemoryCueOracle()
    for index,(scene,cue) in enumerate(balanced_memory_cases(8,seed_base=600)):
        env=MemoryCueEnv();env.reset(scene,cue_index=cue,delay_ticks=8);p.reset_memory();frames=[];pictures={}
        try:
            while not env.done:
                s=sample(env.observe(),env.action_state(),f'head-memory-cache-{index}',env.tick,frames,pictures);target=oracle.act(env)
                memory.append(cache_row(p,s,target));env.step(target)
        finally:env.close();p.reset_memory()
    values=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for h,state,_ in goal+memory:
            st=p.action.state_encoder([state]);values.append(torch.cat([h[:,0],st[:,0]],-1).float())
    x=torch.cat(values)
    calibration={'rows':len(values),'goal_rows':len(goal),'memory_rows':len(memory),'feature_std_mean':float(x.std(0,unbiased=False).mean()),'feature_std_min':float(x.std(0,unbiased=False).min()),'feature_mean_rms':float(x.mean(0).square().mean().sqrt())}
    p.action.decoder.condition.calibrate(x);work.write(OUT/'training_calibration.json',calibration)
    torch.save({'goal':goal,'memory':memory},OUT/'training-cache.pt')
    monitor=ConditionMonitor(p.action.decoder.condition)
    opt=torch.optim.AdamW(p.action.decoder.parameters(),lr=.001)
    result={'phase':'Pilot single head isolation','status':'running','heldout_opened':False,'goal_checks':[],'memory_checks':[],'calibration':calibration,'trainable_schedule':recipe['trainable']}
    try:
        last=0;goal_ok=False
        for update in recipe['goal_head_updates']:
            if time.monotonic()>deadline:raise TimeoutError('head isolation wall budget')
            loss=gate.train(p,goal,opt,rng,update-last);last=update;g=gate.goals(p)
            result['goal_checks'].append(g|{'updates':update,'kind':'cached_decoder_updates'});work.write(OUT/f'goals-{update}.json',g)
            work.emit({'stage':'head_goal_check','updates':update,'loss':loss,'clean':g['clean'],'total':g['total']})
            if g['clean']==14 and g['total']==14:goal_ok=True;break
        if not goal_ok:result['status']='goal_gate_failed';return
        last=0
        for update in recipe['joint_head_updates']:
            if time.monotonic()>deadline:raise TimeoutError('head isolation wall budget')
            loss=gate.train(p,goal+memory,opt,rng,update-last);last=update
            m=gate.memories(p);g=gate.goals(p);sat=monitor.value();diag=work.diagnostics(p,next(gate.goal_demonstrations(400))[0])
            record={'episodes':None,'decoder_updates':update,'memory':m,'goals':g,'saturation':sat,'diagnostics':diag};result['memory_checks'].append(record)
            work.write(OUT/f'joint-{update}.json',record);work.emit({'stage':'head_joint_check','updates':update,'loss':loss,'goal_clean':g['clean'],'memory_clean':m['clean'],'sat':sat})
            if g['clean']==14 and m['clean']>=6 and sat['abs_gt5_pct']<5 and diag['blank_action_logit_rms']>1e-5:
                result['status']='gate_pass';torch.save(p.learned_state_dict(),OUT/'gate-passed.pt');break
        if result['status']!='gate_pass':result['status']='memory_gate_failed'
    except Exception as error:result.update(status='error',error=repr(error));raise
    finally:
        p.reset_memory();torch.save(p.learned_state_dict(),OUT/'final-training-adapter.pt');torch.save(opt.state_dict(),OUT/'decoder-optimizer.pt')
        result.update(elapsed_s=time.monotonic()-start,saturation=monitor.value(),peak=work.capacity(),source_step=p.source_step)
        monitor.close();work.write(OUT/'gate1_sanity.json',result);work.emit({'stage':'head_closed','status':result['status'],'seconds':result['elapsed_s']})
if __name__=='__main__':main()
