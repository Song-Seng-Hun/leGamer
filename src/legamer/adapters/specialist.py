"""Lazy own-HiT game specialist; game actions never enter the universal policy head."""
from pathlib import Path
from dataclasses import asdict
import sys,math
import numpy as np
from ..runtime.teacher_adapter import TeacherActionSpace,ActionDef


def __getattr__(name):
    if name!='GameSpecialistPolicy':raise AttributeError(name)
    import torch
    from torch import nn
    from .hnets import LearnedHiTPrecisionBridge
    from .vpt import load_vision_checkpoint
    class GameSpecialistPolicy(nn.Module):
        def __init__(self,action_space,*,dim=768,vision_checkpoint=None,freeze_vision=True):
            super().__init__()
            if not isinstance(action_space,TeacherActionSpace):raise ValueError('explicit teacher action semantics required')
            self.action_space=action_space;self.dim=int(dim);self.freeze_vision=bool(freeze_vision)
            self.vision=LearnedHiTPrecisionBridge(self.dim)
            if vision_checkpoint is not None:load_vision_checkpoint(self.vision,vision_checkpoint)
            self.vision.requires_grad_(not self.freeze_vision)
            if self.freeze_vision:self.vision.eval()
            self.head=nn.Sequential(nn.Linear(320,128),nn.LayerNorm(128),nn.GELU())
            self.actor=nn.Linear(128,len(action_space.actions));self.critic=nn.Linear(128,1)
        def train(self,mode=True):
            super().train(mode)
            if self.freeze_vision:self.vision.eval()
            return self
        def _encode(self,frames):
            if frames.ndim!=4 or frames.size(1)!=3:raise ValueError('NCHW RGB frames required')
            query=frames.new_zeros(frames.size(0),15)
            features,_=self.vision.encode_with_skips(self.vision.priors(frames,frames),query)
            return torch.cat([features.mean((-2,-1)),features.amax((-2,-1))],-1)

        def _readout(self,features):
            x=self.head(features)
            return self.actor(x),self.critic(x).squeeze(-1)

        def forward(self,frames):
            return self._readout(self._encode(frames))

        def act(self,frame_chw_uint8,*,deterministic=False):
            result,_=self._act(frame_chw_uint8,deterministic=deterministic)
            return result

        def _act(self,frame_chw_uint8,*,deterministic=False,keep_features=False):
            frame=np.asarray(frame_chw_uint8)
            if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[0]!=3:raise ValueError('uint8 CHW observation required')
            device=next(self.parameters()).device;was=self.training;self.eval()
            try:
                with torch.no_grad(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    frames=torch.as_tensor(frame.copy(),device=device,dtype=torch.float32)[None]/255
                    features=self._encode(frames) if keep_features else None
                    logits,value=self._readout(features) if keep_features else self(frames)
                    dist=torch.distributions.Categorical(logits=logits.float());action=logits.argmax(-1) if deterministic else dist.sample()
                    result=int(action[0]),float(dist.log_prob(action)[0]),float(value[0])
                    return result,features[0].cpu() if keep_features else None
            finally:self.train(was)
    globals()[name]=GameSpecialistPolicy
    return GameSpecialistPolicy


def save_specialist_checkpoint(policy,path,*,metadata=None):
    from .checkpoint_io import save_checkpoint_atomic
    return save_checkpoint_atomic(dict(format='legamer-specialist-v1',vision_backend='hit_learned',dim=policy.dim,
                                   freeze_vision=policy.freeze_vision,action_space=asdict(policy.action_space),metadata=dict(metadata or {}),
                                   state_dict={k:v.detach().cpu() for k,v in policy.state_dict().items()}),path)


def load_specialist_checkpoint(path,*,device='cpu',action_space=None):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('format')!='legamer-specialist-v1' or payload.get('vision_backend')!='hit_learned':raise ValueError('invalid specialist checkpoint')
    data=payload['action_space'];saved=TeacherActionSpace(data['game'],tuple(ActionDef(**a) for a in data['actions']),data['metadata'])
    if action_space is not None and action_space!=saved:raise ValueError('specialist action semantics mismatch')
    cls=getattr(sys.modules[__name__],'GameSpecialistPolicy');model=cls(saved,dim=payload['dim'],freeze_vision=payload['freeze_vision'])
    model.load_state_dict(payload['state_dict'],strict=True);model.checkpoint_metadata=payload['metadata'];return model.to(device).eval()


def specialist_teacher(policy, cache):
    """Return a frozen RGB-to-action callback and its per-rollout counters."""
    from hnets.vision_hit import WindowVisionStage
    from .rl_score_cache import cpu_model_environment, score_model_key, score_sample_key

    stats = dict(decision_cache_hits=0, teacher_forwards=0)
    model_key = None
    if cache is not None:
        cls = getattr(sys.modules[__name__], 'GameSpecialistPolicy')
        if type(policy) is not cls or next(policy.parameters()).device.type != 'cpu':
            raise ValueError('decision cache requires the stock CPU specialist')
        try:
            environment = cpu_model_environment((
                'specialist-action-v1', policy.action_space, policy.dim, policy.freeze_vision,
                repr(policy),
            ), WindowVisionStage)
            model_key = score_model_key(policy, environment)
        except OSError:
            # Source identity could not be read. Compute decisions normally.
            pass

    def decide(obs, space):
        image = obs.image
        key = score_sample_key(model_key, image) if model_key is not None else None
        if key is not None:
            cached = cache.read(key)
            if cached is not None and cached.is_integer() and 0 <= cached < len(space.actions):
                stats['decision_cache_hits'] += 1
                return int(cached)
        stats['teacher_forwards'] += 1
        action = policy.act(image, deterministic=True)[0]
        if key is not None:
            cache.store_point(key, action)
        return action

    return decide, stats


def generalized_advantages(rewards,values,terminated,bootstrap,*,gamma=.99,gae_lambda=.95):
    """Terminal states stop GAE; a time-budget truncation uses the next value."""
    rewards=np.asarray(rewards,dtype=np.float32);values=np.asarray(values,dtype=np.float32);terminated=np.asarray(terminated,dtype=bool)
    if rewards.ndim!=1 or rewards.shape!=values.shape or terminated.shape!=values.shape or not np.isfinite(rewards).all() or not np.isfinite(values).all() or not math.isfinite(bootstrap):raise ValueError('invalid bounded rollout values')
    if not 0<=gamma<=1 or not 0<=gae_lambda<=1:raise ValueError('discounts must lie in[0,1]')
    advantages=np.zeros_like(rewards);last=0.;next_value=float(bootstrap)
    for i in range(len(rewards)-1,-1,-1):
        alive=float(not terminated[i]);delta=rewards[i]+gamma*next_value*alive-values[i]
        last=delta+gamma*gae_lambda*alive*last;advantages[i]=last;next_value=float(values[i])
    return advantages,advantages+values


class SpecialistRLTrainer:
    """Bounded on-policy PPO-clip/GAE on any reset(seed)/step(action) image env.

    Each step returns(CHWuint8,reward,done,info). info['truncated'] distinguishes
    time limits. Small minibatches avoid stacking a whole episode in GPU VRAM.
    """
    def __init__(self,policy,env_factory,*,lr=3e-4,gamma=.99,gae_lambda=.95,clip_ratio=.2,entropy_coef=.01,value_coef=.5,max_steps=32,ppo_epochs=2,minibatch_size=4,seed=0):
        import torch
        if any(type(n) is not int or n<1 for n in (max_steps,ppo_epochs,minibatch_size)) or not 0<=gamma<=1 or not 0<=gae_lambda<=1 or clip_ratio<=0:raise ValueError('invalid bounded PPO settings')
        self.policy=policy;self.env_factory=env_factory;self.gamma=gamma;self.gae_lambda=gae_lambda;self.clip_ratio=clip_ratio;self.entropy_coef=entropy_coef;self.value_coef=value_coef
        self.max_steps=max_steps;self.ppo_epochs=ppo_epochs;self.minibatch_size=minibatch_size;self.seed=seed;self.episodes=0;self.rng=np.random.default_rng(seed)
        self.device=next(policy.parameters()).device;self.optimizer=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=lr)
        self.scaler=torch.amp.GradScaler('cuda',init_scale=32) if self.device.type=='cuda' else None
    def train_episode(self):
        import torch
        from .optimizer_step import optimizer_step
        # Only the built-in policy promises a frozen, per-image eval encoder.
        frozen_vision = (type(self.policy) is globals().get('GameSpecialistPolicy')
                         and self.policy.freeze_vision
                         and not any(p.requires_grad for p in self.policy.vision.parameters()))
        reuse_features = frozen_vision and self.device.type == 'cpu'
        env=self.env_factory();observations=[];actions=[];logprobs=[];rewards=[];values=[];terminals=[];done=False
        try:
            obs=env.reset(seed=self.seed+self.episodes)
            if isinstance(obs,tuple):obs=obs[0]
            for _ in range(self.max_steps):
                if reuse_features:
                    (action,logprob,value),features=self.policy._act(obs,keep_features=True)
                    observations.append(features)
                else:
                    action,logprob,value=self.policy.act(obs)
                    observations.append(np.asarray(obs).copy())
                actions.append(action);logprobs.append(logprob);values.append(value)
                obs,reward,done,info=env.step(action)
                if not math.isfinite(reward):raise ValueError('nonfinite environment reward')
                rewards.append(float(reward));terminals.append(bool(done and not info.get('truncated',False)))
                if done:break
            bootstrap=0. if terminals[-1] else self.policy.act(obs,deterministic=True)[2]
        finally:
            close=getattr(env,'close',None)
            if close:close()
        advantages,returns=generalized_advantages(rewards,values,terminals,bootstrap,gamma=self.gamma,gae_lambda=self.gae_lambda)
        if len(advantages)>1:advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
        self.policy.train();metrics=[]
        # A 320-float feature per observation stays below 1.25 MiB at this bound.
        reuse_cuda = (frozen_vision and self.device.type == 'cuda' and self.ppo_epochs > 1
                      and self.minibatch_size <= len(observations) <= 1024)
        cached_features = None
        cached_indices = set()
        for _ in range(self.ppo_epochs):
            order=self.rng.permutation(len(observations))
            for first in range(0,len(order),self.minibatch_size):
                indices=order[first:first+self.minibatch_size]
                self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type,dtype=torch.float16,enabled=self.device.type=='cuda'):
                    if reuse_features:
                        batch = [observations[int(i)] for i in indices]
                        logits,predicted=self.policy._readout(torch.stack(batch).to(self.device))
                    elif reuse_cuda and len(indices) == self.minibatch_size:
                        # CUDA autocast may change the result when batch size changes.
                        # Populate this cache with the ordinary full-size PPO minibatches.
                        index = torch.as_tensor(indices, dtype=torch.long, device=self.device)
                        if all(i in cached_indices for i in indices):
                            features = cached_features.index_select(0, index)
                        else:
                            batch = np.stack([observations[int(i)] for i in indices])
                            features = self.policy._encode(torch.as_tensor(batch, device=self.device, dtype=torch.float32)/255)
                            if cached_features is None:
                                cached_features = features.new_empty(len(observations), features.size(1))
                            cached_features.index_copy_(0, index, features)
                            cached_indices.update(indices)
                        logits, predicted = self.policy._readout(features)
                    else:
                        batch = np.stack([observations[int(i)] for i in indices])
                        logits,predicted=self.policy(torch.as_tensor(batch,device=self.device,dtype=torch.float32)/255)
                    dist=torch.distributions.Categorical(logits=logits.float());chosen=torch.tensor(np.array(actions)[indices],device=self.device)
                    old=torch.tensor(np.array(logprobs,dtype=np.float32)[indices],device=self.device);adv=torch.tensor(advantages[indices],device=self.device);targets=torch.tensor(returns[indices],device=self.device)
                    ratio=(dist.log_prob(chosen)-old).exp();actor=-torch.minimum(ratio*adv,ratio.clamp(1-self.clip_ratio,1+self.clip_ratio)*adv).mean()
                    value_loss=(predicted.float()-targets).square().mean();entropy=dist.entropy().mean();loss=actor+self.value_coef*value_loss-self.entropy_coef*entropy
                row=optimizer_step(self.policy,self.optimizer,self.scaler,loss,5.);row.update(actor_loss=float(actor.detach()),value_loss=float(value_loss.detach()),entropy=float(entropy.detach()));metrics.append(row)
        self.episodes+=1
        return dict(loss=float(np.mean([r['loss'] for r in metrics])),actor_loss=float(np.mean([r['actor_loss'] for r in metrics])),value_loss=float(np.mean([r['value_loss'] for r in metrics])),entropy=float(np.mean([r['entropy'] for r in metrics])),skipped=sum(r['skipped'] for r in metrics),episode_return=sum(rewards),steps=len(observations),terminated=terminals[-1],bootstrap=bootstrap)
    def train(self,episodes):
        if type(episodes) is not int or episodes<1:raise ValueError('positive episode count required')
        return [self.train_episode() for _ in range(episodes)]
