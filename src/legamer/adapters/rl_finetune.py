"""BC-anchored AWR / clipped actor-surrogate updates, never a second central LM.

The actor score is the supported first-step head-factor log likelihood before
execution projection, not the weighted BC loss, text-payload probability or full
OS-program distribution. Its squared deviation is a sample proximity proxy, not
analytical full-distribution KL. Offline ppo_clip is not an on-policy PPO claim.
"""
from contextlib import contextmanager
from pathlib import Path
import os,json,math
import numpy as np
from ..dataset.feedback import FeedbackEvent,read_episode_feedback


def compute_episode_advantages(signals,feedback_events,*,gamma=.95,normalize=True,clip=5.):
    if not math.isfinite(gamma) or not 0<=gamma<=1 or not math.isfinite(clip) or clip<=0:raise ValueError('invalid discount/advantage bound')
    n=len(signals)
    if not n or not feedback_events:return np.zeros(n,dtype=np.float32)
    times=np.array([r.get('decision_ns',r.get('occurred_ns')) for r in signals],dtype=np.int64);reward=np.zeros(n,np.float64)
    for row in feedback_events:
        e=row if isinstance(row,FeedbackEvent) else FeedbackEvent(**row)
        summary=e.event_tag=='episode_summary' and e.window_ms==0
        hit=np.ones(n,bool) if summary else (times>=e.occurred_ns-e.window_ms*1_000_000)&(times<=e.occurred_ns)
        value=e.reward
        if summary and value==0:value=1. if e.outcome=='win' else -1. if e.outcome=='loss' else 0.
        reward[hit]+=value
    returns=np.empty(n,np.float64);tail=0.
    for i in range(n-1,-1,-1):tail=reward[i]+gamma*tail;returns[i]=tail
    if not np.isfinite(returns).all():raise ValueError('nonfinite reward-to-go')
    advantage=returns-returns.mean()
    if normalize:advantage/=max(float(advantage.std()),1e-6)
    return np.clip(advantage,-clip,clip).astype(np.float32)


def first_action_log_score(action_out,sample):
    """Supported first-step factor product, BEFORE modifier/text execution repair.

    Physical factors are conditional on no text commit. Unsupported KEEP channels
    contribute no likelihood. Impossible observed targets are refused, not silently
    assigned a probability from another support. No text payload generator exists.
    """
    import torch
    from torch.nn import functional as F
    if not bool(sample['action_loss_mask'][0]):raise ValueError('RL requires a valid first action label')
    step=sample['target_steps'][0];state=sample['state'];dev=action_out['dx_logits'].device
    zero=action_out['dx_logits'][0,0].float().sum()*0;score=zero;has_text=step.text is not None
    text_ok=bool(action_out['text_feasible'][0,0])
    if has_text and not text_ok:raise ValueError('text target is infeasible')
    if text_ok:
        gate=action_out['text_commit_gate'][0,0].float();score=score-F.binary_cross_entropy_with_logits(gate,gate.new_tensor(float(has_text)))
    if has_text:return score
    for name,target in (('dx',step.dx),('dy',step.dy),('wheel',step.wheel_y+1)):
        logits=action_out[name+'_logits'][0,0].float();score=score+F.log_softmax(logits,dim=-1)[target]
    supported=torch.tensor(state.supported,device=dev,dtype=torch.bool);labels=torch.tensor(step.commands,device=dev,dtype=torch.long)
    feasible=action_out['feasible'][0,0].gather(-1,labels[:,None]).squeeze(-1)
    if ((labels!=0)&~supported).any() or (supported&~feasible).any():raise ValueError('PC target lies outside supported actor factors')
    logprobs=F.log_softmax(action_out['channel_logits'][0,0].float(),dim=-1).gather(-1,labels[:,None]).squeeze(-1)
    return score+logprobs[supported].sum()


def _forward(policy,sample,recon_weight=0.):
    import torch
    from .trainer import compute_joint_step_loss
    policy.eval();policy.lm.eval();policy.reset_memory('episode_start');device=next(policy.parameters()).device
    with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        out=compute_joint_step_loss(policy,sample,recon_weight=recon_weight)
        out['logp']=first_action_log_score(out['action_out'],sample)
    return out


class BCReferenceSnapshot:
    def __init__(self,policy):
        self.weights={k:v.detach().cpu().clone() for k,v in policy.learned_state_dict().items() if not k.startswith('lm.')}
        self.bytes=sum(v.numel()*v.element_size() for v in self.weights.values())
    @contextmanager
    def reference(self,policy):
        import torch
        current={k:v.detach().cpu().clone() for k,v in policy.learned_state_dict().items() if not k.startswith('lm.')}
        if set(current)!=set(self.weights):raise ValueError('BC reference learned-weight contract mismatch')
        training=policy.training;policy.reset_memory('discontinuity')
        try:
            with torch.no_grad():
                policy.load_state_dict(self.weights,strict=False);policy.eval();policy.lm.eval();yield policy
        finally:
            with torch.no_grad():policy.load_state_dict(current,strict=False)
            policy.train(training);policy.lm.requires_grad_(False).eval();policy.reset_memory('discontinuity')
    def evaluate_reference_nll(self,policy,sample):
        with self.reference(policy):return -float(_forward(policy,sample)['logp'])


def _summary(root,data):
    temp=root/'rl_summary.tmp'
    with temp.open('w',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(temp,root/'rl_summary.json')


def finetune_bc_policy_rl(policy,data_root,*,out_dir,mode='awr',steps=8,lr=1e-4,beta=1.,min_weight=.05,max_weight=3.,kl_coef=.1,clip_eps=.2,max_kl=.1,gamma=.95,recon_weight=.05,grad_clip=1.,use_voice_goals=False,seed=0,reference_snapshot=None,trainer_kwargs=None):
    if getattr(policy,'action_format','action-v1')!='action-v1':raise ValueError('v2 RL actor score is not implemented; use explicit v2 BC training')
    import torch
    from .trainer import MixedGameTrainer
    from .vpt import _optimize,_atomic_checkpoint
    if mode not in ('awr','ppo_clip') or type(steps) is not int or steps<1:raise ValueError('valid mode and positive bounded steps required')
    if any(not math.isfinite(v) for v in (lr,beta,min_weight,max_weight,kl_coef,clip_eps,max_kl,gamma,recon_weight,grad_clip)) or lr<=0 or beta<=0 or not 0<min_weight<=max_weight or kl_coef<0 or not 0<clip_eps<1 or max_kl<0 or not 0<=gamma<=1 or recon_weight<0 or grad_clip<=0:raise ValueError('invalid RL hyperparameters')
    root=Path(out_dir)
    if root.exists() and any(root.iterdir()):raise ValueError('RL output directory must be fresh/empty')
    root.mkdir(parents=True,exist_ok=True);phase='prepare';rows=[];stopped=False;checkpoint_written=False;accel=policy.realtime_accel;policy.realtime_accel='off'
    try:
        policy.lm.requires_grad_(False).eval();reference=reference_snapshot or BCReferenceSnapshot(policy)
        kwargs=dict(trainer_kwargs or {})
        if any(k in kwargs for k in ('policy','data_root','use_quality_weights','drop_prob','use_voice_goals','lr','seed')):raise ValueError('reserved RL sampler settings')
        kwargs.setdefault('keep_idle_ratio',1.)
        sampler=MixedGameTrainer(policy,data_root,lr=lr,drop_prob=0.,use_quality_weights=False,use_voice_goals=use_voice_goals,seed=seed,**kwargs)
        # MixedGameDataset lists all episodes; RL admits only the selected train split/window index.
        sampler.mixed.games={game:[r for r in refs if (r.episode_id,r.tick_index) in sampler.lookup[game]] for game,refs in sampler.mixed.games.items()}
        sampler.mixed.games={g:refs for g,refs in sampler.mixed.games.items() if refs}
        if not sampler.mixed.games:raise ValueError('no train-split supervised RL ticks')
        sampler.mixed.game_names=tuple(sampler.mixed.games);sampler.mixed.probabilities=sampler.mixed._compute_probabilities(kwargs.get('weighting','equal'))
        advantages={}
        for game,ds in sampler.datasets.items():
            advantages[game]={}
            for eid,episode in ds.episodes.items():
                signals=episode['signals'];n=sum(r['decision_ns']<=episode['terminal_ns'] for r in signals);values=np.zeros(len(signals),np.float32)
                values[:n]=compute_episode_advantages(signals[:n],read_episode_feedback(ds.root,eid),gamma=gamma);advantages[game][eid]=values
        refs=[sampler.mixed.sample(sampler.rng) for _ in range(steps)]
        key=lambda r:(r.game,r.episode_id,r.tick_index)
        unique={key(r):r for r in refs};old={};bc={}
        phase='old_scores'
        with torch.no_grad():
            for k,ref in unique.items():old[k]=float(_forward(policy,sampler._next_sample(ref)[1])['logp'])
        phase='reference_scores'
        with reference.reference(policy):
            for k,ref in unique.items():bc[k]=float(_forward(policy,sampler._next_sample(ref)[1])['logp'])
        if not all(math.isfinite(v) for v in [*old.values(),*bc.values()]):raise ValueError('nonfinite frozen actor scores')
        phase='update'
        for ref in refs:
            k=key(ref);sample=sampler._next_sample(ref)[1];adv=float(advantages[ref.game][ref.episode_id][ref.tick_index])
            sampler.optimizer.zero_grad(set_to_none=True);out=_forward(policy,sample,recon_weight);logp=out['logp'];penalty=.5*(logp-bc[k]).square()
            if not torch.isfinite(penalty):raise ValueError('nonfinite BC proximity')
            if float(penalty.detach())>max_kl:stopped=True;break
            weight=float(np.clip(math.exp(float(np.clip(adv/beta,-20,20))),min_weight,max_weight))
            if mode=='awr':actor=weight*out['action_loss']
            else:
                ratio=(logp-old[k]).clamp(-10,10).exp();actor=-torch.minimum(ratio*adv,ratio.clamp(1-clip_eps,1+clip_eps)*adv)
            loss=actor+kl_coef*penalty+out['recon_loss']
            row=_optimize(policy,sampler.optimizer,sampler.scaler,loss,grad_clip)
            # Drop every live graph before post-update scoring or any later reference swap.
            del out,logp,penalty,loss,actor
            with torch.no_grad():post_logp=float(_forward(policy,sample)['logp'])
            post_kl=.5*(post_logp-bc[k])**2
            if not math.isfinite(post_kl):raise ValueError('nonfinite post-update proximity')
            row.update(kl=post_kl,advantage=adv,awr_weight=weight,old_logp=old[k],reference_logp=bc[k]);rows.append(row)
            if np.mean([r['kl'] for r in rows])>max_kl:stopped=True;break
        if any(not torch.isfinite(p).all() for p in policy.parameters() if p.requires_grad):raise ValueError('nonfinite learned parameters')
        checkpoint=_atomic_checkpoint({k:v.detach().cpu().clone() for k,v in policy.learned_state_dict().items() if not k.startswith('lm.')},root/'rl_policy.pt')
        checkpoint_written=True
        result=dict(status='complete',phase='update',mode=mode,sampling_probabilities={g:float(p) for g,p in zip(sampler.mixed.game_names,sampler.mixed.probabilities)},updates_applied=sum(1-r['skipped'] for r in rows),steps_requested=steps,steps_completed=len(rows),mean_loss=float(np.mean([r['loss'] for r in rows])) if rows else 0.,mean_kl=float(np.mean([r['kl'] for r in rows])) if rows else 0.,mean_advantage=float(np.mean([r['advantage'] for r in rows])) if rows else 0.,kl_early_stopped=stopped,checkpoint=str(checkpoint),reference_cpu_bytes=reference.bytes,central_lm_copies=1,actor_score='first-step supported head factors before execution projection; no text payload likelihood',kl_kind='squared sample log-score proximity',history=rows)
        _summary(root,result);return result
    except Exception as error:
        if checkpoint_written:
            owned=(root/'rl_policy.pt').resolve()
            if owned.parent!=root.resolve():raise ValueError('unsafe RL output cleanup target')
            owned.unlink(missing_ok=True)
        _summary(root,dict(status='failed',phase=phase,mode=mode,steps_completed=len(rows),error=type(error).__name__+': '+str(error)));raise
    finally:policy.realtime_accel=accel;policy.lm.requires_grad_(False).eval();policy.reset_memory('discontinuity')


def run_rl_finetune_round(policy,*,round_dir,rollout_fn,grade_fn,mode='awr',steps=8,**kwargs):
    import torch
    from .rest import _release_cuda
    root=Path(round_dir)
    if root.exists() and any(root.iterdir()):raise ValueError('RL round requires a fresh empty directory')
    root.mkdir(parents=True,exist_ok=True);device=next(policy.parameters()).device;phase='collect'
    try:
        try:
            policy.eval()
            with torch.no_grad():collected=rollout_fn(policy,root/'episodes')
        finally:policy.zero_grad(set_to_none=True);policy.reset_memory('discontinuity');policy.to('cpu');_release_cuda()
        phase='score'
        try:scored=grade_fn(root/'episodes')
        finally:
            close=getattr(grade_fn,'close',None)
            if close is not None:close()
            _release_cuda()
        phase='update';policy.to(device)
        result=finetune_bc_policy_rl(policy,root/'episodes',out_dir=root/'update',mode=mode,steps=steps,**kwargs)
        result.update(collected=collected,scored=scored);_summary(root,result);return result
    except Exception as error:_summary(root,dict(status='failed',phase=phase,mode=mode,error=type(error).__name__+': '+str(error)));raise


def run_synthetic_rl_demo(out_dir,*,mode='awr',steps=2,**kwargs):
    """CPU smoke: warm up BC once, then collect/score/update the SAME policy/LM."""
    from .rest import synthetic_demo_components
    from .trainer import MixedGameTrainer
    policy,collect,grader=synthetic_demo_components();root=Path(out_dir);bc_root=root.with_name(root.name+'.bc-source')
    if bc_root.exists() or (root.exists() and any(root.iterdir())):raise ValueError('demo output and BC-source paths must be fresh')
    collect(policy,bc_root)
    warmup=MixedGameTrainer(policy,{'bc':bc_root},keep_idle_ratio=1.,drop_prob=0.).train_steps(1)
    result=run_rl_finetune_round(policy,round_dir=root,rollout_fn=collect,grade_fn=grader,mode=mode,steps=steps,**kwargs)
    result.update(bc_warmup_steps=1,bc_warmup_loss=warmup[0]['loss'],bc_dataset=str(bc_root));_summary(root,result);return result
