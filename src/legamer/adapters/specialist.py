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
        def forward(self,frames):
            if frames.ndim!=4 or frames.size(1)!=3:raise ValueError('NCHW RGB frames required')
            query=frames.new_zeros(frames.size(0),15)
            features,_=self.vision.encode_with_skips(self.vision.priors(frames,frames),query)
            x=self.head(torch.cat([features.mean((-2,-1)),features.amax((-2,-1))],-1))
            return self.actor(x),self.critic(x).squeeze(-1)
        def act(self,frame_chw_uint8,*,deterministic=False):
            frame=np.asarray(frame_chw_uint8)
            if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[0]!=3:raise ValueError('uint8 CHW observation required')
            device=next(self.parameters()).device;was=self.training;self.eval()
            try:
                with torch.no_grad(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    logits,value=self(torch.as_tensor(frame.copy(),device=device,dtype=torch.float32)[None]/255)
                    dist=torch.distributions.Categorical(logits=logits.float());action=logits.argmax(-1) if deterministic else dist.sample()
                    return int(action[0]),float(dist.log_prob(action)[0]),float(value[0])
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
        env=self.env_factory();frames=[];actions=[];logprobs=[];rewards=[];values=[];terminals=[];done=False
        try:
            obs=env.reset(seed=self.seed+self.episodes)
            if isinstance(obs,tuple):obs=obs[0]
            for _ in range(self.max_steps):
                action,logprob,value=self.policy.act(obs);frames.append(np.asarray(obs).copy());actions.append(action);logprobs.append(logprob);values.append(value)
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
        for _ in range(self.ppo_epochs):
            order=self.rng.permutation(len(frames))
            for first in range(0,len(order),self.minibatch_size):
                indices=order[first:first+self.minibatch_size];images=np.stack([frames[int(i)] for i in indices])
                self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type,dtype=torch.float16,enabled=self.device.type=='cuda'):
                    logits,predicted=self.policy(torch.as_tensor(images,device=self.device,dtype=torch.float32)/255)
                    dist=torch.distributions.Categorical(logits=logits.float());chosen=torch.tensor(np.array(actions)[indices],device=self.device)
                    old=torch.tensor(np.array(logprobs,dtype=np.float32)[indices],device=self.device);adv=torch.tensor(advantages[indices],device=self.device);targets=torch.tensor(returns[indices],device=self.device)
                    ratio=(dist.log_prob(chosen)-old).exp();actor=-torch.minimum(ratio*adv,ratio.clamp(1-self.clip_ratio,1+self.clip_ratio)*adv).mean()
                    value_loss=(predicted.float()-targets).square().mean();entropy=dist.entropy().mean();loss=actor+self.value_coef*value_loss-self.entropy_coef*entropy
                row=optimizer_step(self.policy,self.optimizer,self.scaler,loss,5.);row.update(actor_loss=float(actor.detach()),value_loss=float(value_loss.detach()),entropy=float(entropy.detach()));metrics.append(row)
        self.episodes+=1
        return dict(loss=float(np.mean([r['loss'] for r in metrics])),actor_loss=float(np.mean([r['actor_loss'] for r in metrics])),value_loss=float(np.mean([r['value_loss'] for r in metrics])),entropy=float(np.mean([r['entropy'] for r in metrics])),skipped=sum(r['skipped'] for r in metrics),episode_return=sum(rewards),steps=len(frames),terminated=terminals[-1],bootstrap=bootstrap)
    def train(self,episodes):
        if type(episodes) is not int or episodes<1:raise ValueError('positive episode count required')
        return [self.train_episode() for _ in range(episodes)]
