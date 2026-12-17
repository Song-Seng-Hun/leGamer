"""One fixed-budget BC pilot; artifacts never go in the source repository."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from dataclasses import replace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from legamer.core.schema import FrameRecord
from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy
from legamer.dataset import EpisodeRecorder
from legamer.dataset.window import LeGamerWindowDataset,ObservationAssembler


def emit(path,value):
    def safe(v):
        if isinstance(v,float) and not math.isfinite(v): return str(v)
        if isinstance(v,dict): return {k:safe(x) for k,x in v.items()}
        if isinstance(v,(tuple,list)): return [safe(x) for x in v]
        return v
    value=safe(value)
    print(json.dumps(value,ensure_ascii=False,allow_nan=False),flush=True)
    with path.open('a',encoding='utf-8') as f: f.write(json.dumps(value,allow_nan=False)+'\n')


def checkpoint_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def evaluate(policy,dataset,torch):
    losses=[]
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):
        for eid in dataset.episode_ids:
            indices=[i for i,(ep,_) in enumerate(dataset.index) if ep==eid]
            out=policy.loss(dict(dataset[indices[len(indices)//2]],training_capabilities=(True,)+(False,)*111)); losses.append(float(out['loss']))
    return float(np.mean(losses))


def closed_loop(policy,torch):
    from legamer.runtime.synthetic_rollout import rollout
    results=[];timings=[]
    def predict(sample):
        torch.cuda.synchronize()
        with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16): step=policy.predict(sample)
        torch.cuda.synchronize();return step
    for task in ('click','toggle','drag'):
        for seed in (100,101):
            env=SyntheticUIEnv();env.reset(seed,'eval',task)
            result=rollout(env,predict,max_chunks=8,episode_id=f'{task}-{seed}')
            timings.extend(result.pop('latencies_ms'));result.pop('trace')
            result.update(task=task,seed=seed);results.append(result)
    return dict(episodes=results,success_by_task={t:sum(r['success'] for r in results if r['task']==t)/2 for t in ('click','toggle','drag')},
        macro_success=sum(r['success'] for r in results)/6,false_clicks=sum(r['false_clicks'] for r in results),
        stuck_holds=sum(r['stuck_holds'] for r in results),inference_ms_mean=float(np.mean(timings)),inference_ms_p95=float(np.quantile(timings,.95)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--hnets',required=True)
    args=p.parse_args(); out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=False)
    log=out/'events.jsonl'
    recipe=dict(phase='pilot',seed=123,steps=80,batch_size=1,horizon=4,lr=.0003,clip=1,
        train_seeds=list(range(8)),eval_seeds=[100,101],tasks=['click','toggle','drag'],eval_max_chunks=8,
        primary='macro_closed_loop_success',video_profile='h264_yuv420p',crf=20,
        vision_dims=[64,96,1024],vision_slots=2,action_hidden=64,base_frozen=True)
    (out/'recipe.json').write_text(json.dumps(recipe,indent=2),encoding='utf-8')
    dataset_root=out/'dataset'
    for split,seeds in [('train',range(8)),('eval',(100,101))]:
        for task in recipe['tasks']:
            for seed in seeds:
                env=SyntheticUIEnv(); env.reset(seed,split,task)
                with EpisodeRecorder(dataset_root,env) as writer:
                    result=OracleRelativePolicy(overshoot_recovery=True).run(env,on_events=writer.record_events)
                    if not result['success']: raise RuntimeError('oracle demonstration failed')
                    writer.finalize()
    train=LeGamerWindowDataset(dataset_root,split='train',horizon=4)
    evaluate_set=LeGamerWindowDataset(dataset_root,split='eval',horizon=4)
    stats=train.compute_stats(dataset_root/'meta'/'stats.json')
    emit(log,dict(event='data_ready',train_samples=len(train),eval_samples=len(evaluate_set),train_episodes=len(train.episode_ids),eval_episodes=len(evaluate_set.episode_ids)))
    os.environ['LEGAMER_HNETS_SOURCE']=args.hnets
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    torch.set_num_threads(2); random.seed(123); np.random.seed(123); torch.manual_seed(123); torch.cuda.manual_seed_all(123)
    before_hash=checkpoint_hash(Path(args.checkpoint))
    policy=HNetBCPolicy.from_checkpoint(args.checkpoint).cuda()
    assert all(p.dtype==torch.float32 and not p.requires_grad for p in policy.lm.parameters())
    opt=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=recipe['lr'])
    scaler=torch.amp.GradScaler('cuda')
    torch.cuda.reset_peak_memory_stats()
    # One real update is the smoke; it remains part of the frozen 80 attempts.
    order=np.random.default_rng(123).permutation(len(train)).tolist()
    policy.eval(); before=dict(offline_loss=evaluate(policy,evaluate_set,torch),closed_loop=closed_loop(policy,torch))
    emit(log,dict(event='before',**before))
    policy.train(); latencies=[]; skipped=0; losses=[]
    for step in range(1,recipe['steps']+1):
        sample=train[order[(step-1)%len(order)]]
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); start=time.perf_counter()
        with torch.amp.autocast('cuda',dtype=torch.float16): result=policy.loss(dict(sample,training_capabilities=(True,)+(False,)*111))
        loss=result['loss']
        if not torch.isfinite(loss): raise RuntimeError('nonfinite BC loss')
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        grad=torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad],recipe['clip'])
        if step==1:
            gradients={name:float(sum((p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None),torch.zeros((),device='cuda')).sqrt()) for name,module in [('vision',policy.vision),('action',policy.action),('fusion',policy.fusion)]}
            emit(log,dict(event='gradient_paths',norms=gradients))
        old=scaler.get_scale(); scaler.step(opt); scaler.update()
        skipped+=int(scaler.get_scale()<old)
        torch.cuda.synchronize(); latencies.append((time.perf_counter()-start)*1000); losses.append(float(loss.detach()))
        if step==1 or step%10==0:
            emit(log,dict(event='train',step=step,loss=float(loss.detach()),grad_norm=float(grad),skipped=skipped,peak_mib=torch.cuda.max_memory_allocated()/1024**2,ms=latencies[-1]))
    policy.eval(); after=dict(offline_loss=evaluate(policy,evaluate_set,torch),closed_loop=closed_loop(policy,torch))
    frozen_grad=any(p.grad is not None for p in policy.lm.parameters())
    after_hash=checkpoint_hash(Path(args.checkpoint))
    if frozen_grad or before_hash!=after_hash: raise RuntimeError('protected base invariant failed')
    torch.save(dict(model=policy.learned_state_dict(),recipe=recipe,steps=80,source_checkpoint_sha256=before_hash),out/'adapter.pt')
    summary=dict(recipe=recipe,before=before,after=after,attempts=80,skipped=skipped,
        train_loss_first10=float(np.mean(losses[:10])),train_loss_last10=float(np.mean(losses[-10:])),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
        train_step_ms_mean=float(np.mean(latencies)),source_checkpoint_sha256=before_hash,base_grad_present=frozen_grad,
        trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad),base_parameters=sum(p.numel() for p in policy.lm.parameters()))
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    emit(log,dict(event='complete',**summary))


if __name__=='__main__': main()
