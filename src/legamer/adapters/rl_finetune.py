"""BC-anchored AWR / clipped actor-surrogate updates, never a second central LM.

The actor score is the supported first-step head-factor log likelihood before
execution projection, not the weighted BC loss, text-payload probability or full
OS-program distribution. Its squared deviation is a sample proximity proxy, not
analytical full-distribution KL. Offline ppo_clip is not an on-policy PPO claim.
"""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
import os,json,math
import numpy as np
import pyarrow as pa
from ..core.frame_stack import FRAME_PERIOD_NS
from ..dataset.episode_sidecar import episode_sidecar_path
from ..dataset.feedback import _read_feedback_events, feedback_tick_times, iter_feedback_tick_ranges, read_episode_feedback


def compute_episode_advantages(signals,feedback_events,*,gamma=.95,normalize=True,clip=5.):
    if not math.isfinite(gamma) or not 0<=gamma<=1 or not math.isfinite(clip) or clip<=0:raise ValueError('invalid discount/advantage bound')
    n=len(signals)
    if not n or not feedback_events:return np.zeros(n,dtype=np.float32)
    return _advantages_for_times(feedback_tick_times(signals), feedback_events,
                                 gamma=gamma, normalize=normalize, clip=clip)


def _advantages_for_times(times, feedback_events, *, gamma, normalize=True, clip=5.):
    n = len(times)
    reward=np.zeros(n,np.float64)
    for e, summary, hit in iter_feedback_tick_ranges(times, feedback_events):
        value=e.reward
        if summary and value==0:value=1. if e.outcome=='win' else -1. if e.outcome=='loss' else 0.
        reward[hit]+=value
    returns=np.empty(n,np.float64);tail=0.
    for i in range(n-1,-1,-1):tail=reward[i]+gamma*tail;returns[i]=tail
    if not np.isfinite(returns).all():raise ValueError('nonfinite reward-to-go')
    advantage=returns-returns.mean()
    if normalize:advantage/=max(float(advantage.std()),1e-6)
    return np.clip(advantage,-clip,clip).astype(np.float32)


def _episode_training_advantages(episode, feedback_events, ticks, *, gamma, cache=None, feedback_snapshot=None):
    ticks = np.asarray(ticks, dtype=np.intp)
    values = np.zeros(len(ticks), dtype=np.float32)
    if not feedback_events and feedback_snapshot is None:
        return values

    # Normalize over the full verified prefix, then keep only sampled values.
    signals = episode['signals']
    start = episode['replay'].meta.start_ns
    terminal_tick = (episode['terminal_ns'] - start) // FRAME_PERIOD_NS
    count = max(0, min(len(signals), terminal_tick + 1))
    before_terminal = ticks < count
    times = (signals.table['decision_ns'].slice(0, count).to_numpy().astype(np.int64, copy=False)
             if before_terminal.any() else None)
    key = all_values = None
    if times is not None and cache is not None:
        from .rl_score_cache import episode_advantage_key, episode_advantage_source_key

        if feedback_snapshot is None:
            key = episode_advantage_key(times, feedback_events, gamma)
        else:
            eid, content = feedback_snapshot
            key = episode_advantage_source_key(times, content, eid, gamma)
        all_values = cache.read_advantages(key, count)
    if all_values is None and feedback_snapshot is not None:
        # Still validate the source if no sampled tick can receive an advantage.
        eid, content = feedback_snapshot
        feedback_events = tuple(_read_feedback_events(pa.BufferReader(content), eid))
    if all_values is None and times is not None and feedback_events:
        all_values = _advantages_for_times(times, feedback_events, gamma=gamma)
        if key is not None and np.isfinite(all_values).all():
            cache.write_advantages(key, all_values)
    if all_values is not None:
        values[before_terminal] = all_values[ticks[before_terminal]]
    return values


def _sampled_advantages(datasets, keys, *, gamma, cache=None):
    by_episode = {}
    for game, eid, tick in keys:
        by_episode.setdefault((game, eid), []).append(tick)
    advantages = {}
    for (game, eid), ticks in by_episode.items():
        dataset = datasets[game]
        snapshot = None
        if cache is None:
            feedback = read_episode_feedback(dataset.root, eid)
        else:
            feedback = None
            path = episode_sidecar_path(dataset.root, eid, 'feedback')
            try:
                snapshot = eid, path.read_bytes()
            except FileNotFoundError:
                pass
        values = _episode_training_advantages(dataset.episodes[eid], feedback, ticks,
                                              gamma=gamma, cache=cache, feedback_snapshot=snapshot)
        advantages.update(((game, eid, tick), float(value)) for tick, value in zip(ticks, values, strict=True))
    return advantages


def first_action_log_score(action_out, sample, head, *, index, held, owned):
    """Fixed-support Action actor score before inference projection.

    Motion uses the target anchor and a unit Gaussian in cell-normalized
    residual space. Button support comes from labels, deployment capabilities,
    and observed ownership. Greedy feasibility repairs must not change the
    support between the frozen actor and its update.
    """
    import torch
    from torch.nn import functional as F
    if not 0 <= index < len(sample['target_steps']) or not sample['action_loss_mask'][index]:
        raise ValueError('RL requires a valid first executable action label')
    if any(any(mask) for mask in sample.get('pen_label_mask', ())):
        raise ValueError('RL actor scoring requires keyboard/mouse labels')
    step = sample['target_steps'][index]
    if step.text is not None or any(abs(value) > limit for value, limit in
                                    zip((step.dx, step.dy), sample['motion'].axis_range, strict=True)):
        raise ValueError('RL action target outside supported motion/text contract')
    batched_head = hasattr(head, 'decoder')
    slot = index if batched_head else 0
    coarse = action_out['coarse_logits'][0, slot].float()
    xy = coarse.new_tensor([[step.dx, step.dy]])
    hidden = action_out['hidden'][:, slot]
    if batched_head:
        decoder = head.decoder
        anchor = decoder.anchor_targets(xy)
        prediction = decoder.residual(hidden, anchor)
        center = decoder.anchors[anchor]
        scale = coarse.new_full((1, 2), 32)
    else:
        anchor = (xy[:, None] - head.anchors[None]).square().sum(-1).argmin(-1)
        prediction = head.residual_head(torch.cat((hidden, head.anchor_embedding(anchor)), -1))
        center = head.anchors[anchor]
        scale = head.anchor_half[anchor].float()
    z = (xy - center.float() - prediction.float()) / scale
    score = coarse.log_softmax(-1)[anchor[0]]
    score = score - (0.5 * z.square() + scale.log() + 0.5 * math.log(2 * math.pi)).sum()
    wheel = action_out['wheel_logits'][0, slot].float().log_softmax(-1)
    score = score + wheel[step.wheel_y + 1]
    raw = action_out['raw_channel_logits'][0, slot] if batched_head else action_out['raw_channel_logits'][0]
    support = [observed and capability and not (command == 2 and down and not owner)
               for observed, capability, command, down, owner in zip(
                   sample['channel_label_mask'][index], sample['training_capabilities'],
                   step.commands, held, owned, strict=True)]
    mask = torch.tensor(support, device=raw.device, dtype=torch.bool)
    target = torch.tensor(step.commands, device=raw.device, dtype=torch.long)
    selected = raw.float().log_softmax(-1).gather(-1, target[:, None]).squeeze(-1)
    score = score + selected.masked_fill(~mask, 0).sum()
    if 'text_feasible' in action_out and bool(action_out['text_feasible'][0, slot]):
        score = score - F.softplus(action_out['text_commit_gate'][0, slot].float())
    return score


def _forward(policy,sample,recon_weight=0.,*,score_only=False):
    import torch
    from .trainer import compute_joint_step_loss
    policy.eval();policy.lm.eval();policy.reset_memory('episode_start');device=next(policy.parameters()).device
    with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        if score_only:
            return {'logp': policy.loss(sample, actor_score=True, score_only=True)['actor_log_score']}
        out=compute_joint_step_loss(policy,sample,recon_weight=recon_weight,actor_score=True)
        out['logp']=out['action_out']['actor_log_score']
    return out


class BCReferenceSnapshot:
    def __init__(self,policy):
        self.weights={k:v.detach().cpu().clone() for k,v in policy.learned_state_dict().items()}
        self.bytes=sum(v.numel()*v.element_size() for v in self.weights.values())
    @contextmanager
    def reference(self,policy):
        import torch
        current={k:v.detach().cpu().clone() for k,v in policy.learned_state_dict().items()}
        if set(current)!=set(self.weights):raise ValueError('BC reference learned-weight contract mismatch')
        training=policy.training;policy.reset_memory('discontinuity')
        try:
            with torch.no_grad():
                policy.load_state_dict(self.weights,strict=False);policy.eval();policy.lm.eval();yield policy
        finally:
            with torch.no_grad():policy.load_state_dict(current,strict=False)
            policy.train(training);policy.lm.requires_grad_(False).eval();policy.reset_memory('discontinuity')
    def evaluate_reference_nll(self,policy,sample):
        with self.reference(policy):return -float(_forward(policy,sample,score_only=True)['logp'])


_ROUND_RGB_BYTES = 16 * 1024**2
_ROUND_SAMPLE_LIMIT = 8


def _round_sample_loader(sampler, key, *, enabled):
    # Stock RL uses immutable observations and deterministic zero-dropout sampling.
    samples = {}
    rgb_bytes = 0

    def load(ref):
        nonlocal rgb_bytes
        sample_key = key(ref)
        if sample_key in samples:
            return samples[sample_key]
        sample = sampler._next_sample(ref)[1]
        if enabled and len(samples) < _ROUND_SAMPLE_LIMIT:
            images = sample['images']
            if isinstance(images, np.ndarray) and images.flags.owndata and rgb_bytes + images.nbytes <= _ROUND_RGB_BYTES:
                samples[sample_key] = sample
                rgb_bytes += images.nbytes
        return sample

    return load


def _frozen_scores(policy, sampler, unique, cache, environment, load_sample):
    if cache is None or environment is None:
        return {key: float(_forward(policy, load_sample(ref), score_only=True)['logp'])
                for key, ref in unique.items()}
    from .rl_score_cache import (
        SCORE_LOOKUP_BATCH, score_model_key, score_sample_key, score_source_key, verified_video_key,
    )

    model_key = score_model_key(policy, environment)
    scores = {}
    rows = []
    video_keys = {}
    refs = iter(unique.items())
    while batch := tuple(islice(refs, SCORE_LOOKUP_BATCH)):
        # RL fixes condition dropout at zero. Preparing metadata ahead of
        # the individual fallback reads does not consume sampler RNG.
        sources = {}
        for key, ref in batch:
            episode_key = ref.game, ref.episode_id
            dataset = sampler.datasets[ref.game]
            if episode_key not in video_keys:
                video_keys[episode_key] = verified_video_key(dataset, ref.episode_id)
            video_key = video_keys[episode_key]
            if video_key is not None:
                metadata = dataset._sample(ref.episode_id, ref.tick_index, _include_images=False)
                _, metadata = sampler._next_sample(ref, loaded=metadata)
                source_key = score_source_key(model_key, video_key, metadata)
                if source_key is not None:
                    sources[key] = source_key, video_key
        cached = cache.read_many(source_key for source_key, _ in sources.values())
        for key, ref in batch:
            source_key, video_key = sources.get(key, (None, None))
            score = cached.get(source_key)
            if score is None:
                sample = load_sample(ref)
                cache_key = score_sample_key(model_key, sample)
                score = cache.read(cache_key) if cache_key is not None else None
                if score is None:
                    score = float(_forward(policy, sample, score_only=True)['logp'])
                    if cache_key is not None and math.isfinite(score):
                        rows.append(cache.row(cache_key, score))
                if source_key is not None and math.isfinite(score):
                    loaded_metadata = {field: value for field, value in sample.items() if field != 'images'}
                    if score_source_key(model_key, video_key, loaded_metadata) == source_key:
                        rows.append(cache.row(source_key, score))
            scores[key] = score
    if rows and all(math.isfinite(v) for v in scores.values()):
        cache.write(rows)
    return scores


def _summary(root,data):
    temp=root/'rl_summary.tmp'
    with temp.open('w',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(temp,root/'rl_summary.json')


def _mean_kl_exceeds(kl_sum, rows, max_kl):
    if kl_sum == 0.:
        return False  # Every KL term is nonnegative and the limit is nonnegative.
    count = len(rows)
    mean = kl_sum / count
    # With nonnegative terms, both summation orders have rounding error
    # proportional to the term count. Keep NumPy's comparison when the
    # rounding margin could change the strict stop decision.
    if math.isfinite(mean) and abs(mean - max_kl) > 4 * count * math.ulp(mean):
        return mean > max_kl
    return bool(np.mean([row['kl'] for row in rows]) > max_kl)


def finetune_bc_policy_rl(policy,data_root,*,out_dir,mode='awr',steps=8,lr=1e-4,beta=1.,min_weight=.05,max_weight=3.,kl_coef=.1,clip_eps=.2,max_kl=.1,gamma=.95,recon_weight=.05,grad_clip=1.,use_voice_goals=False,seed=0,reference_snapshot=None,trainer_kwargs=None,score_cache=None):
    if getattr(policy,'action_format',None)!=ACTION_WIRE_FORMAT:raise ValueError('offline RL requires an Action policy')
    import torch
    from .trainer import MixedGameTrainer
    from .hnets import HNetBCPolicy
    from .optimizer_step import optimizer_step
    from .checkpoint_io import save_checkpoint_atomic
    from .rl_score_cache import frozen_score_cache, score_environment
    if mode not in ('awr','ppo_clip') or type(steps) is not int or steps<1:raise ValueError('valid mode and positive bounded steps required')
    if any(not math.isfinite(v) for v in (lr,beta,min_weight,max_weight,kl_coef,clip_eps,max_kl,gamma,recon_weight,grad_clip)) or lr<=0 or beta<=0 or not 0<min_weight<=max_weight or kl_coef<0 or not 0<clip_eps<1 or max_kl<0 or not 0<=gamma<=1 or recon_weight<0 or grad_clip<=0:raise ValueError('invalid RL hyperparameters')
    root=Path(out_dir)
    if root.exists() and any(root.iterdir()):raise ValueError('RL output directory must be fresh/empty')
    root.mkdir(parents=True,exist_ok=True);phase='prepare';rows=[];stopped=False;checkpoint_written=False;accel=policy.realtime_accel;policy.realtime_accel='off'
    try:
        policy.lm.requires_grad_(False).eval()
        kwargs=dict(trainer_kwargs or {})
        if any(k in kwargs for k in ('policy','data_root','use_quality_weights','drop_prob','use_voice_goals','lr','seed')):raise ValueError('reserved RL sampler settings')
        kwargs.setdefault('keep_idle_ratio',1.)
        if policy.deployment_contract is not None:
            kwargs.setdefault('training_capabilities',policy.deployment_contract.capability_limits)
        elif policy.training_capabilities is not None:
            kwargs.setdefault('training_capabilities',policy.training_capabilities)
        sampler=MixedGameTrainer(policy,data_root,lr=lr,drop_prob=0.,use_quality_weights=False,use_voice_goals=use_voice_goals,seed=seed,**kwargs)
        refs=[sampler.mixed.sample(sampler.rng) for _ in range(steps)]
        key=lambda r:(r.game,r.episode_id,r.tick_index)
        unique={key(r):r for r in refs}
        load_sample = _round_sample_loader(sampler, key, enabled=type(policy) is HNetBCPolicy)
        with frozen_score_cache(score_cache) as cache, torch.no_grad():
            advantages = _sampled_advantages(sampler.datasets, unique, gamma=gamma, cache=cache)
            phase='old_scores'
            try:
                environment = score_environment(policy) if cache is not None else None
            except OSError:
                environment = None
            old = _frozen_scores(policy, sampler, unique, cache, environment, load_sample)
            phase='reference_scores'
            if reference_snapshot is None:
                # The default anchor has exactly the pre-update actor weights.
                bc = old
            else:
                with reference_snapshot.reference(policy):
                    bc = _frozen_scores(policy, sampler, unique, cache, environment, load_sample)
            score_cache_hits = cache.hits if cache is not None else 0
        if not all(math.isfinite(v) for v in [*old.values(),*bc.values()]):raise ValueError('nonfinite frozen actor scores')
        phase='update'
        kl_sum = 0.
        for ref in refs:
            k=key(ref);sample=load_sample(ref);adv=advantages[k]
            sampler.optimizer.zero_grad(set_to_none=True);out=_forward(policy,sample,recon_weight);logp=out['logp'];penalty=.5*(logp-bc[k]).square()
            if not torch.isfinite(penalty):raise ValueError('nonfinite BC proximity')
            if float(penalty.detach())>max_kl:stopped=True;break
            weight=float(np.clip(math.exp(float(np.clip(adv/beta,-20,20))),min_weight,max_weight))
            if mode=='awr':actor=weight*out['action_loss']
            else:
                ratio=(logp-old[k]).clamp(-10,10).exp();actor=-torch.minimum(ratio*adv,ratio.clamp(1-clip_eps,1+clip_eps)*adv)
            loss=actor+kl_coef*penalty+out['recon_loss']
            row=optimizer_step(policy,sampler.optimizer,sampler.scaler,loss,grad_clip)
            # Drop every live graph before post-update scoring or any later reference swap.
            if not row['skipped']:policy.successful_updates+=1
            del out,logp,penalty,loss,actor
            with torch.no_grad():post_logp=float(_forward(policy,sample,score_only=True)['logp'])
            post_kl=.5*(post_logp-bc[k])**2
            if not math.isfinite(post_kl):raise ValueError('nonfinite post-update proximity')
            row.update(kl=post_kl,advantage=adv,awr_weight=weight,old_logp=old[k],reference_logp=bc[k]);rows.append(row)
            kl_sum += post_kl
            if _mean_kl_exceeds(kl_sum, rows, max_kl):stopped=True;break
        del load_sample
        if any(not torch.isfinite(p).all() for p in policy.parameters() if p.requires_grad):raise ValueError('nonfinite learned parameters')
        learned={k:v.detach().cpu().clone() for k,v in policy.learned_state_dict().items()}
        checkpoint=save_checkpoint_atomic(policy.checkpoint_payload(learned),root/'rl_policy.pt')
        checkpoint_written=True
        result=dict(status='complete',phase='update',mode=mode,sampling_probabilities={g:float(p) for g,p in zip(sampler.mixed.game_names,sampler.mixed.probabilities)},updates_applied=sum(1-r['skipped'] for r in rows),steps_requested=steps,steps_completed=len(rows),mean_loss=float(np.mean([r['loss'] for r in rows])) if rows else 0.,mean_kl=float(np.mean([r['kl'] for r in rows])) if rows else 0.,mean_advantage=float(np.mean([r['advantage'] for r in rows])) if rows else 0.,kl_early_stopped=stopped,checkpoint=str(checkpoint),reference_cpu_bytes=0 if reference_snapshot is None else reference_snapshot.bytes,central_lm_copies=1,score_cache_hits=score_cache_hits,actor_score='Action first executable anchor, normalized Gaussian residual, wheel and observed supported buttons before projection',kl_kind='squared sample log-score proximity',history=rows)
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
    if getattr(policy,'action_format',None)!=ACTION_WIRE_FORMAT:raise ValueError('offline RL requires an Action policy')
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
    from .rl_demo import synthetic_rl_components
    from .trainer import MixedGameTrainer
    policy,collect,grader=synthetic_rl_components();root=Path(out_dir);bc_root=root.with_name(root.name+'.bc-source')
    if bc_root.exists() or (root.exists() and any(root.iterdir())):raise ValueError('demo output and BC-source paths must be fresh')
    collect(policy,bc_root)
    warmup=MixedGameTrainer(policy,{'bc':bc_root},keep_idle_ratio=1.,drop_prob=0.,training_capabilities=policy.training_capabilities).train_steps(1)
    result=run_rl_finetune_round(policy,round_dir=root,rollout_fn=collect,grade_fn=grader,mode=mode,steps=steps,**kwargs)
    result.update(bc_warmup_steps=1,bc_warmup_loss=warmup[0]['loss'],bc_dataset=str(bc_root));_summary(root,result);return result
