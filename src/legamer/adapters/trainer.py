"""Step 9C unified multi-game trainer for hit_learned + U-Net recon + ActionHNet.

Reuses LeGamerWindowDataset and MixedGameDataset directly without duplicating
video decoding or observation assembly. Keeps the central H-nets LM frozen in FP32/eval.
"""
from pathlib import Path
import numpy as np
from ..dataset.mixed import MixedGameDataset, discover_game_roots
from ..dataset.window import LeGamerWindowDataset
from ..runtime.instruction_slot import SOURCE_TAG

CURRICULUM_STAGES = ('base', 'instruct', 'thinking')


def apply_condition_dropout(goal_text, *, stage='instruct', drop_prob=0.25, source='sys2', rng=None):
    """Apply Lumine-style curriculum and condition dropout for autonomous + override learning."""
    if stage not in CURRICULUM_STAGES:
        raise ValueError(f'stage must be one of {CURRICULUM_STAGES}')
    if not (0.0 <= drop_prob <= 1.0):
        raise ValueError('drop_prob must be in [0, 1]')
    if stage == 'base':
        return ''
    text = (goal_text or '').strip()
    if not text:
        return ''
    generator = rng if rng is not None else np.random.default_rng(0)
    if drop_prob > 0.0 and float(generator.random()) < drop_prob:
        return ''
    if text.startswith(('[USER]', '[SYS2]', '[SELF]')):
        if stage!='thinking':return text
        text=text.split(']',1)[1].lstrip()  # Thinking curriculum explicitly changes speaker to SELF.
    tag = SOURCE_TAG['self'] if stage == 'thinking' else SOURCE_TAG.get(source, SOURCE_TAG['sys2'])
    return f'{tag} {text}'


def compute_joint_step_loss(policy, sample, *, recon_weight=0.1, quality_weight=1.0):
    """Compute ActionHNet loss + training-only HiT U-Net RGB reconstruction loss.

    Never enables gradients on the frozen central LM. Reconstruction runs only when
    policy.vision exposes `reconstruction_loss` and recon_weight > 0.
    """
    import torch
    action_out = policy.loss(sample)
    policy_loss=action_out['loss']
    action_loss = action_out.get('action_loss',policy_loss)
    recon_loss = action_loss.new_zeros(())
    if recon_weight > 0.0 and hasattr(policy.vision, 'reconstruction_loss'):
        images = sample['images']
        # Latest valid frame (last slot in causal window), normalized to [0, 1] NCHW.
        latest = torch.as_tensor(images[-1:], device=action_loss.device, dtype=torch.float32) / 255.0
        recon_out = policy.vision.reconstruction_loss(latest, weight=float(recon_weight))
        recon_loss = recon_out['loss']
    total = policy_loss + recon_loss if quality_weight == 1.0 else quality_weight * policy_loss + recon_loss
    result=dict(loss=total,action_loss=action_loss,recon_loss=recon_loss,action_out=action_out)
    if 'talk_loss' in action_out:result['talk_loss']=action_out['talk_loss']
    return result


class MixedGameTrainer:
    """Multi-game balanced trainer connecting MixedGameDataset to HNetBCPolicy."""

    def __init__(
        self,
        policy,
        data_root,
        *,
        split='train',
        stage='instruct',
        weighting='equal',
        keep_idle_ratio=0.05,
        drop_prob=0.25,
        recon_weight=0.1,
        lr=3e-4,
        weight_decay=1e-5,
        grad_clip=5.0,
        seed=0,
        allowed_profiles=('ui_client_px',),
        cache_bytes=128 * 1024 * 1024,
        ffmpeg=None,
        use_voice_goals=False,
        use_quality_weights=False,
        exclude_negative=True,
        max_quality_weight=3.0,
        frame_stack=None,
        architecture=None,
        tick_stride_range=(1,1),
        training_capabilities=None,
    ):
        if stage not in CURRICULUM_STAGES:
            raise ValueError(f'stage must be one of {CURRICULUM_STAGES}')
        self.policy = policy
        actual_architecture=getattr(policy,'architecture','legacy')
        if architecture is not None and architecture!=actual_architecture:raise ValueError('trainer/policy architecture mismatch')
        self.architecture=actual_architecture
        self.action_format=getattr(policy,'action_format','action-v1')
        if self.action_format=='action-v2' and (not isinstance(training_capabilities,tuple) or len(training_capabilities)!=112 or any(type(v) is not bool for v in training_capabilities)):
            raise ValueError('v2 trainer requires112 explicit training-deployment capability booleans')
        self.training_capabilities=training_capabilities
        if self.action_format=='action-v2':self.policy.training_capabilities=training_capabilities
        self.policy.lm.requires_grad_(False).eval()
        self.stage = stage
        self.drop_prob = drop_prob
        self.recon_weight = float(recon_weight)
        self.grad_clip = float(grad_clip)
        self.rng = np.random.default_rng(seed)
        temporal=getattr(policy,'frame_stack',1)
        frame_stack=temporal if frame_stack is None else frame_stack
        if frame_stack!=temporal:raise ValueError('dataset frame_stack must match policy temporal patch')
        self.frame_stack=frame_stack;self.tick_stride_range=tuple(tick_stride_range)

        roots = discover_game_roots(data_root) if isinstance(data_root, (str, Path)) else dict(data_root)
        self.mixed = MixedGameDataset(
            roots,
            keep_idle_ratio=keep_idle_ratio,
            weighting=weighting,
            seed=seed,
            allowed_profiles=allowed_profiles,
            action_format=self.action_format,
        )
        self.datasets = {}
        self.lookup = {}
        self.use_quality_weights=bool(use_quality_weights);self.quality_weights={}
        self.use_voice_goals=bool(use_voice_goals);self.voice_goals={}
        for game in self.mixed.game_names:
            ds = LeGamerWindowDataset(
                self.mixed.games[game][0].root,
                split=split,
                horizon=policy.action.cfg.horizon,
                cache_bytes=cache_bytes,
                ffmpeg=ffmpeg,
                frame_stack=frame_stack,tick_stride_range=tick_stride_range,seed=seed,
                frame_size=getattr(policy,'frame_size',None) or (256,256),
                action_format=self.action_format,
            )
            self.datasets[game] = ds
            recipe=ds.deployment_contract
            if self.action_format=='action-v2' and recipe is not None:
                if policy.deployment_contract is None:policy.bind_deployment_contract(recipe)
                else:policy.deployment_contract.match(recipe)
            elif policy.deployment_contract is not None:raise ValueError('unverified dataset cannot train verified deployment artifact')
            if self.action_format=='action-v2' and (vars(ds.motion)!=vars(policy.motion) or tuple(ds.motion.axis_range)!=(256.,256.)):
                raise ValueError('dataset/policy MotionSpec mismatch or unsupported fixed head range')
            if self.use_voice_goals:
                from ..dataset.voice_goals import read_episode_goals
                self.voice_goals[game]={eid:read_episode_goals(ds.root,eid) for eid in ds.episodes}
            self.lookup[game] = {pair: idx for idx, pair in enumerate(ds.index)}
            self.mixed.games[game]=[ref for ref in self.mixed.games[game] if (ref.episode_id,ref.tick_index) in self.lookup[game]]

        if policy.deployment_contract is not None and any(ds.deployment_contract is None for ds in self.datasets.values()):raise ValueError('unverified dataset cannot train verified deployment artifact')
        if policy.deployment_contract is not None:policy.checkpoint_metadata(self.training_capabilities)
        if self.use_quality_weights:
            from ..dataset.feedback import read_episode_feedback,compute_tick_weights
            for game,ds in self.datasets.items():
                self.quality_weights[game]={}
                for eid,episode in ds.episodes.items():
                    weights=compute_tick_weights(episode['signals'],read_episode_feedback(ds.root,eid),exclude_negative=exclude_negative,max_weight=max_quality_weight)
                    self.quality_weights[game][eid]=weights
                refs=self.mixed.games[game]
                self.mixed.games[game]=[ref for ref in refs if self.quality_weights[game][ref.episode_id][ref.tick_index]>0]
        self.mixed.games={game:refs for game,refs in self.mixed.games.items() if refs}
        if not self.mixed.games:raise ValueError('quality feedback excludes all supervised training ticks' if self.use_quality_weights else 'requested split excludes all supervised training ticks')
        self.mixed.game_names=tuple(self.mixed.games)
        self.mixed.probabilities=self.mixed._compute_probabilities(weighting)
        if self.use_quality_weights:
            for game in self.mixed.game_names:self.mixed.stats[game]['quality_kept']=len(self.mixed.games[game])

        trainable = [p for p in self.policy.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError('policy has no trainable parameters')
        import torch
        self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
        self.use_cuda = next(self.policy.parameters()).is_cuda
        self.scaler = torch.amp.GradScaler('cuda', init_scale=32) if self.use_cuda else None

    def _next_sample(self,reference=None):
        ref = self.mixed.sample(self.rng) if reference is None else reference
        ds = self.datasets[ref.game]
        idx = self.lookup[ref.game][(ref.episode_id, ref.tick_index)]
        sample = dict(ds[idx])
        if self.action_format=='action-v2':sample['training_capabilities']=self.training_capabilities
        if self.use_quality_weights:
            weights=self.quality_weights[ref.game][ref.episode_id];tick=ref.tick_index
            sample['quality_weight']=float(weights[tick])
            mask=sample['action_loss_mask'].copy()
            for i in range(len(mask)):
                if tick+i<len(weights) and weights[tick+i]<=0:mask[i]=False
            sample['action_loss_mask']=mask
        if self.use_voice_goals:
            from ..dataset.voice_goals import resolve_goal_for_tick
            sample['goal_text']=resolve_goal_for_tick(ref.decision_ns,self.voice_goals[ref.game][ref.episode_id],fallback_goal=sample.get('goal_text',''))
        sample['goal_text'] = apply_condition_dropout(
            sample.get('goal_text', ''),
            stage=self.stage,
            drop_prob=self.drop_prob,
            rng=self.rng,source=sample.get('goal_source','sys2'),
        )
        if sample.get('deployment_contract') is not None and sample['goal_text']:
            from ..core.deployment import format_goal
            sample['goal_text'],sample['goal_source']=format_goal(sample['goal_text'])
        return ref.game, sample

    def train_step(self):
        import torch
        self.policy.train()
        self.policy.lm.eval()
        self.policy.reset_memory('episode_start')
        self.optimizer.zero_grad(set_to_none=True)
        game, sample = self._next_sample()
        trainable = [p for p in self.policy.parameters() if p.requires_grad]

        if self.use_cuda:
            with torch.autocast('cuda', dtype=torch.float16):
                out = compute_joint_step_loss(self.policy, sample, recon_weight=self.recon_weight,quality_weight=sample.get('quality_weight',1.0))
            self.scaler.scale(out['loss']).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, self.grad_clip))
            before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            skipped = int(self.scaler.get_scale() < before)
        else:
            out = compute_joint_step_loss(self.policy, sample, recon_weight=self.recon_weight,quality_weight=sample.get('quality_weight',1.0))
            out['loss'].backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, self.grad_clip))
            self.optimizer.step()
            skipped = 0

        assert not self.policy.lm.training and not any(p.requires_grad for p in self.policy.lm.parameters())
        if not skipped:self.policy.successful_updates+=1
        self.policy.detach_memory()
        return dict(
            game=game,
            loss=float(out['loss'].detach()),
            action_loss=float(out['action_loss'].detach()),
            recon_loss=float(out['recon_loss'].detach()),
            grad_norm=grad_norm,
            skipped=skipped,
            **({'talk_loss':float(out['talk_loss'].detach())} if 'talk_loss' in out else {}),
            **({'quality_weight':sample['quality_weight']} if self.use_quality_weights else {}),
        )

    def train_steps(self, num_steps):
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError('num_steps must be a positive integer')
        return [self.train_step() for _ in range(num_steps)]

    def save_checkpoint(self, path):
        import torch
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy.checkpoint_payload(), dest)
        return dest
