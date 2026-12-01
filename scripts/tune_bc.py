"""One bounded diagnostic->sanity->train->heldout BC recipe. No eval-driven tuning."""
import argparse,json,os,sys,time
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_bc_pilot import emit,checkpoint_hash,evaluate
from legamer.dataset import EpisodeRecorder
from legamer.dataset.window import LeGamerWindowDataset
from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy
from legamer.runtime.synthetic_rollout import rollout


def record(root,split,task,seed):
    eid=f'{split}-{task}-{seed}'
    if (root/'meta'/'episodes'/f'{eid}.parquet').exists(): return
    e=SyntheticUIEnv();e.reset(seed,split,task)
    with EpisodeRecorder(root,e,episode_id=eid) as writer:
        score=OracleRelativePolicy(overshoot_recovery=True).run(e,on_events=writer.record_events)
        if not score['success']:raise RuntimeError('oracle failed')
        writer.finalize()


def score(model,specs,split,torch):
    results=[];latencies=[]
    model.eval()
    def predict(sample):
        torch.cuda.synchronize()
        with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16): s=model.predict(sample)
        torch.cuda.synchronize();return s
    for task,seed in specs:
        e=SyntheticUIEnv();e.reset(seed,split,task)
        r=rollout(e,predict,max_chunks=12,episode_id=f'{split}-{task}-{seed}')
        latencies.extend(r.pop('latencies_ms'));r.update(task=task,seed=seed);results.append(r)
    tasks=sorted({t for t,_ in specs})
    return dict(episodes=results,success=sum(r['success'] for r in results),total=len(results),
        success_by_task={t:sum(r['success'] for r in results if r['task']==t)/sum(r['task']==t for r in results) for t in tasks},
        false_clicks=sum(r['false_clicks'] for r in results),stuck_holds=sum(r['stuck_holds'] for r in results),
        latency_ms_mean=float(np.mean(latencies)),latency_ms_p95=float(np.quantile(latencies,.95)))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--hnets',required=True)
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False);log=out/'events.jsonl';root=out/'dataset'
    recipe=dict(phase='pilot',seed=321,recording='microstep-v2',vision_patch=16,vision_slots=8,
        sanity_specs=[['click',s] for s in range(4)],sanity_budget=240,sanity_checkpoints=[80,160,240],sanity_gate=3,
        train_seeds=list(range(40)),tasks=['click','toggle','drag'],final_eval_seeds=list(range(10000,10004)),
        full_steps=760,total_budget_max=1000,eval_max_chunks=12,lr=.001,warmup=20,init_scale=128,first_step_aux_weight=1.,H=4)
    (out/'recipe.json').write_text(json.dumps(recipe,indent=2),encoding='utf-8')
    for task,seed in recipe['sanity_specs']:record(root,'train',task,seed)
    data=LeGamerWindowDataset(root,split='train')
    os.environ['LEGAMER_HNETS_SOURCE']=args.hnets
    import torch
    import torch.nn.functional as F
    from legamer.adapters.hnets import HNetBCPolicy,VisionHiTConfig
    torch.set_num_threads(2);torch.manual_seed(321);torch.cuda.manual_seed_all(321)
    original_hash=checkpoint_hash(Path(args.checkpoint))
    vc=VisionHiTConfig(patch_size=16,d_lv1=64,d_lv2=96,d_lv3=1024,heads_lv1=4,heads_lv2=4,heads_lv3=16,num_slots=8,window_size=2,ffn_mult=2.)
    model=HNetBCPolicy.from_checkpoint(args.checkpoint,vision_cfg=vc)
    initial={k:v.clone() for k,v in model.learned_state_dict().items()}
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    scaler=torch.amp.GradScaler('cuda',init_scale=128)
    rng=np.random.default_rng(321);attempts=0;skipped=0;latencies=[]
    torch.cuda.reset_peak_memory_stats()
    def train(count,dataset,phase):
        nonlocal attempts,skipped
        model.train();order=[];cursor=0
        for local in range(count):
            if cursor>=len(order):order=rng.permutation(len(dataset)).tolist();cursor=0
            sample=dataset[order[cursor]];cursor+=1;attempts+=1
            for group in opt.param_groups:group['lr']=.001*min(1.,attempts/20)
            opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
            with torch.amp.autocast('cuda',dtype=torch.float16):
                result=model.loss(sample);loss=result['loss']
                if sample['action_loss_mask'][0]:
                    step=sample['target_steps'][0]
                    aux=(F.cross_entropy(result['dx_logits'][:,0].float(),torch.tensor([step.dx],device='cuda'))+
                         F.cross_entropy(result['dy_logits'][:,0].float(),torch.tensor([step.dy],device='cuda')))/2
                    aux=aux+F.cross_entropy(result['channel_logits'][:,0,0].float(),torch.tensor([step.commands[0]],device='cuda'))
                    loss=loss+aux
            if not torch.isfinite(loss):raise RuntimeError('nonfinite tune loss')
            scaler.scale(loss).backward();scaler.unscale_(opt)
            grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            old=scaler.get_scale();scaler.step(opt);scaler.update();skipped+=int(scaler.get_scale()<old)
            torch.cuda.synchronize();latencies.append((time.perf_counter()-start)*1000)
            if attempts==1 or attempts%20==0:emit(log,dict(event='train',phase=phase,attempt=attempts,loss=float(loss.detach()),grad=float(grad),skipped=skipped,peak_mib=torch.cuda.max_memory_allocated()/1024**2,ms=latencies[-1]))
    sanity=[]
    for checkpoint in (80,160,240):
        train(80,data,'sanity')
        result=score(model,[tuple(x) for x in recipe['sanity_specs']],'train',torch);result['attempt']=attempts;sanity.append(result)
        (out/f'sanity_{checkpoint}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        emit(log,dict(event='sanity',attempt=attempts,success=result['success'],total=result['total'],false_clicks=result['false_clicks']))
        if result['success']>=3:break
    if sanity[-1]['success']<3:
        summary=dict(status='sanity_failed',recipe=recipe,sanity=sanity,attempts=attempts,skipped=skipped,
                     peak_mib=torch.cuda.max_memory_allocated()/1024**2,source_checkpoint_sha256=original_hash)
        torch.save(dict(model=model.learned_state_dict(),recipe=recipe),out/'sanity_failed.pt')
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');emit(log,dict(event='closed_sanity_failed',attempts=attempts));return
    for task in recipe['tasks']:
        for seed in recipe['train_seeds']:record(root,'train',task,seed)
        for seed in recipe['final_eval_seeds']:record(root,'eval',task,seed)
    train_data=LeGamerWindowDataset(root,split='train');eval_data=LeGamerWindowDataset(root,split='eval')
    train_data.compute_stats(root/'meta'/'stats.json')
    # The final holdout is first accessed only after the train sanity gate. No
    # choice is made from its baseline score; the fixed recipe runs once.
    learned=model.learned_state_dict();missing,unexpected=model.load_state_dict(initial,strict=False)
    assert not unexpected and all(k.startswith('lm.') for k in missing)
    specs=[(t,s) for t in recipe['tasks'] for s in recipe['final_eval_seeds']]
    before=dict(offline_loss=evaluate(model,eval_data,torch),rollout=score(model,specs,'eval',torch))
    (out/'before.json').write_text(json.dumps(before,indent=2),encoding='utf-8')
    emit(log,dict(event='before_final',loss=before['offline_loss'],success=before['rollout']['success']))
    model.load_state_dict(learned,strict=False)
    train(recipe['full_steps'],train_data,'full')
    model.eval();after=dict(offline_loss=evaluate(model,eval_data,torch),rollout=score(model,specs,'eval',torch))
    if original_hash!=checkpoint_hash(Path(args.checkpoint)) or any(p.grad is not None for p in model.lm.parameters()):raise RuntimeError('base changed')
    torch.save(dict(model=model.learned_state_dict(),recipe=recipe),out/'adapter.pt')
    summary=dict(status='complete',recipe=recipe,sanity=sanity,before=before,after=after,attempts=attempts,skipped=skipped,
        peak_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
        train_step_ms_mean=float(np.mean(latencies)),source_checkpoint_sha256=original_hash)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    emit(log,dict(event='complete',attempts=attempts,success_before=before['rollout']['success'],success_after=after['rollout']['success'],loss_before=before['offline_loss'],loss_after=after['offline_loss']))

if __name__=='__main__':main()
