"""Step 9C unified multi-game trainer for hit_learned + U-Net recon + ActionHNet.

Reuses LeGamerWindowDataset and MixedGameDataset directly without duplicating
video decoding or observation assembly. Keeps the central H-nets LM frozen in FP32/eval.
"""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
from collections import Counter
from itertools import compress, groupby
from pathlib import Path
import json
import re
import warnings
import numpy as np
from ..dataset.mixed import MixedGameDataset
from ..dataset.window import DecodedFrameCache, LeGamerWindowDataset
from ..dataset.decoded_frame_disk_cache import DEFAULT_FRAME_DISK_BYTES
from ..runtime.instruction_slot import SOURCE_TAG
from ..core.frame_stack import FRAME_PERIOD_NS
from .checkpoint_io import save_checkpoint_atomic
from .optimizer_step import optimizer_step

CURRICULUM_STAGES = ('base', 'instruct', 'thinking')
_TRAINING_FRAME_UPLOAD_LIMIT = 16 * 1024**2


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
    from ..core.deployment import format_goal
    return format_goal(text, 'self' if stage=='thinking' else source)[0]


def compute_joint_step_loss(policy, sample, *, recon_weight=0.1, quality_weight=1.0, actor_score=False):
    """Compute ActionHNet loss + training-only HiT U-Net RGB reconstruction loss.

    Never enables gradients on the frozen central LM. Reconstruction runs only when
    policy.vision exposes `reconstruction_loss` and recon_weight > 0.
    """
    import torch
    action_out = policy.loss(sample, actor_score=True) if actor_score else policy.loss(sample)
    policy_loss=action_out['loss']
    action_loss = action_out.get('action_loss',policy_loss)
    recon_loss = action_loss.new_zeros(())
    if recon_weight > 0.0 and hasattr(policy.vision, 'reconstruction_loss'):
        images = sample['images']
        # Latest valid frame (last slot in causal window), normalized to [0, 1] NCHW.
        latest = torch.as_tensor(images[-1:], device=action_loss.device, dtype=torch.float32) / 255.0
        objective = getattr(policy.vision, 'reconstruction_objective', None)
        if objective is None:
            recon_loss = policy.vision.reconstruction_loss(latest, weight=float(recon_weight))['loss']
        else:
            recon_loss = objective(latest, weight=float(recon_weight))
    total = policy_loss + recon_loss if quality_weight == 1.0 else quality_weight * policy_loss + recon_loss
    result=dict(loss=total,action_loss=action_loss,recon_loss=recon_loss,weighted_policy_loss=quality_weight*policy_loss,action_out=action_out)
    if 'talk_loss' in action_out:result['talk_loss']=action_out['talk_loss']
    return result


def _stage_shared_training_frames(rows, device):
    """Upload the used span of the loader's shared uint8 pixel slab."""
    if len(rows) < 2:
        return rows
    first_clip = rows[0][1]['images']
    slab = first_clip.base if isinstance(first_clip, np.ndarray) else None
    if (not isinstance(slab, np.ndarray) or slab.ndim != 4 or slab.shape[1] != 3
        or slab.dtype != np.uint8 or not slab.flags.c_contiguous):
        return rows
    frame_bytes = slab.strides[0]
    if not frame_bytes:
        return rows
    base = slab.ctypes.data
    offsets = []
    for _, item in rows:
        clip = item['images']
        if (not isinstance(clip, np.ndarray) or clip.base is not slab
            or clip.shape != (4, *slab.shape[1:]) or clip.dtype != slab.dtype
            or not clip.flags.c_contiguous):
            return rows
        offset, remainder = divmod(clip.ctypes.data - base, frame_bytes)
        if remainder or not 0 <= offset <= len(slab) - 4:
            return rows
        offsets.append(offset)
    start, stop = min(offsets), max(offsets) + 4
    if stop - start >= 4 * len(rows) or (stop - start) * frame_bytes > _TRAINING_FRAME_UPLOAD_LIMIT:
        return rows

    import torch
    staged = torch.as_tensor(slab[start:stop], device=device)
    return [(game, dict(item, images=staged[offset-start:offset-start+4]))
            for (game, item), offset in zip(rows, offsets, strict=True)]


def _quality_reference_weights(dataset, refs, episode_weights):
    """Yield the weight of each reference's first executable action, or zero when absent."""
    for eid, group in groupby(refs, key=lambda ref: ref.episode_id):
        episode = list(group)
        weights, times = episode_weights[eid]
        first = dataset.first_action_index
        if first >= dataset.horizon:
            yield episode, np.zeros(len(episode), dtype=weights.dtype)
            continue
        ticks = np.fromiter((ref.tick_index for ref in episode), dtype=np.intp, count=len(episode))
        windows = dataset.episodes[eid]['replay_action_windows']
        if windows is None:
            eligible = slice(None)
        else:
            # Widen uint8 slot indices before adding them to nanosecond timestamps.
            first = np.maximum(first, windows[ticks, 0]).astype(np.int64)
            eligible = first < dataset.horizon
            first = first[eligible]
        if times is None:
            positions = ticks[eligible] + first
        else:
            anchors = np.fromiter((ref.decision_ns for ref in episode), dtype=np.int64, count=len(episode))
            positions = times.searchsorted(anchors[eligible] + first * FRAME_PERIOD_NS)
        first_weights = np.zeros(len(episode), dtype=weights.dtype)
        first_weights[eligible] = weights[positions]
        yield episode, first_weights


def _quality_training_refs(dataset, refs, episode_weights):
    return [ref for episode, weights in _quality_reference_weights(dataset, refs, episode_weights)
            for ref in compress(episode, weights > 0)]


class MixedGameTrainer:
    """Multi-game balanced trainer connecting MixedGameDataset to HNetBCPolicy.

    With an automatic cache budget, four-frame stateful training in four-tick
    chunks shares one 32 MiB cache across games whose episodes support indexed seeks.
    This applies at unit stride with zero burn-in or a short native warm-up. Other paths use 128 MiB.
    """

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
        cache_bytes=None,
        frame_disk_cache=None,
        frame_disk_cache_bytes=DEFAULT_FRAME_DISK_BYTES,
        ffmpeg=None,
        use_voice_goals=False,
        use_quality_weights=False,
        exclude_negative=True,
        max_quality_weight=3.0,
        frame_stack=None,
        architecture=None,
        tick_stride_range=(1,1),
        training_capabilities=None,
        stateful=True,
        chunk_steps=4,
        burn_in=None,
        latency_replay=None,
    ):
        if stage not in CURRICULUM_STAGES:
            raise ValueError(f'stage must be one of {CURRICULUM_STAGES}')
        if (type(stateful) is not bool or type(chunk_steps) is not int or chunk_steps<1
                or (burn_in is not None and (type(burn_in) is not int or burn_in<0))):
            raise ValueError("stateful/chunk_steps/burn_in contract required")
        self.stateful=stateful;self.chunk_steps=chunk_steps
        self.policy = policy
        actual_architecture=getattr(policy,'architecture','legacy')
        if architecture is not None and architecture!=actual_architecture:raise ValueError('trainer/policy architecture mismatch')
        self.architecture=actual_architecture
        self.action_format=getattr(policy,'action_format',None)
        if self.action_format!=ACTION_WIRE_FORMAT:raise ValueError('trainer requires an Action policy')
        if training_capabilities is None:
            training_capabilities=getattr(policy,'training_capabilities',None)
        if (not isinstance(training_capabilities,tuple) or len(training_capabilities)!=112 or any(type(v) is not bool for v in training_capabilities)):
            raise ValueError('Action trainer requires112 explicit training-deployment capability booleans')
        self.training_capabilities=training_capabilities
        if self.action_format==ACTION_WIRE_FORMAT:self.policy.training_capabilities=training_capabilities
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

        cache_options = {} if cache_bytes is None else {'cache_bytes': cache_bytes}
        executable_suffix = (
            hasattr(policy, 'first_action_index') and not policy.pen_enabled
            and (policy.first_action_index == 1 or policy.successful_updates == 0)
        )

        if latency_replay is not None and (not executable_suffix or not stateful):
            raise ValueError('latency replay requires stateful executable-suffix Platon')

        def load_window(root, info, episode_inputs):
            return LeGamerWindowDataset(
                root, split=split,
                horizon=policy.horizon if hasattr(policy, 'horizon') else policy.action.cfg.horizon,
                ffmpeg=ffmpeg, frame_stack=frame_stack, tick_stride_range=tick_stride_range, seed=seed,
                frame_size=getattr(policy, 'frame_size', None) or (256, 256),
                action_format=self.action_format, _episode_inputs=episode_inputs, _dataset_info=info,
                _executable_suffix=executable_suffix, latency_replay=latency_replay,
                frame_disk_cache=frame_disk_cache, frame_disk_cache_bytes=frame_disk_cache_bytes,
                **cache_options,
            )

        self.mixed = MixedGameDataset(
            data_root if isinstance(data_root, (str, Path)) else dict(data_root),
            keep_idle_ratio=keep_idle_ratio,
            weighting=weighting,
            seed=seed,
            allowed_profiles=allowed_profiles,
            action_format=self.action_format,
            _training_index=True,
            _window_split=split,
            _window_factory=load_window if self.action_format == ACTION_WIRE_FORMAT and frame_stack == 4 else None,
        )
        self.datasets = {}
        self.lookup = {}
        provenance = {'idm_pseudo_labels': Counter(), 'stt_goals': Counter()}
        self.use_quality_weights=bool(use_quality_weights);self.quality_weights={}
        self.use_voice_goals=bool(use_voice_goals);self.voice_goals={};self.speech_fill={}
        for game in self.mixed.game_names:
            ds = self.mixed._windows.pop(game, None)
            if ds is None:
                info, episode_inputs = self.mixed._window_inputs.pop(game)
                ds = load_window(self.mixed.games[game][0].root, info, episode_inputs)
            self.datasets[game] = ds
            from ..dataset.speech_fill import SpeechFillIndex, read_speech_fill_plan
            fill_plan = read_speech_fill_plan(ds.root, _training_cache=True)
            if fill_plan is not None:
                self.speech_fill[game] = SpeechFillIndex(fill_plan)
            del fill_plan
            recipe=ds.deployment_contract
            if self.action_format==ACTION_WIRE_FORMAT and recipe is not None:
                if policy.deployment_contract is None:policy.bind_deployment_contract(recipe)
                else:policy.deployment_contract.match(recipe)
            elif policy.deployment_contract is not None:raise ValueError('unverified dataset cannot train verified deployment artifact')
            if self.action_format==ACTION_WIRE_FORMAT and vars(ds.motion)!=vars(policy.motion):
                raise ValueError('dataset/policy MotionSpec mismatch')
            if self.use_voice_goals:
                from ..dataset.voice_goals import load_episode_dialogue
                self.voice_goals[game] = {}
                for eid in ds.episodes:
                    _, timeline, pin = load_episode_dialogue(ds.root, eid, include_provenance=True)
                    self.voice_goals[game][eid] = timeline
                    if pin is not None:
                        provenance['stt_goals'][pin] += 1
            for episode in ds.episodes.values():
                pseudo = episode['replay'].marker.get('pseudo_json')
                if pseudo is not None:
                    try:
                        pin = json.loads(pseudo)['model_sha256']
                    except (ValueError, KeyError, TypeError):
                        pin = None
                    if not isinstance(pin, str) or not re.fullmatch(r'[a-f0-9]{64}', pin):
                        pin = 'untracked'
                    provenance['idm_pseudo_labels'][pin] += 1
            self.lookup[game] = ds.tick_lookup
            self.mixed.games[game]=[ref for ref in self.mixed.games[game] if (ref.episode_id,ref.tick_index) in self.lookup[game]]

        self.label_provenance = {label: dict(sorted(counts.items())) for label, counts in provenance.items() if counts}
        for label, counts in self.label_provenance.items():
            if len(counts) > 1:
                warnings.warn(f'{label} uses mixed model provenance: {counts}', RuntimeWarning, stacklevel=2)
        if policy.deployment_contract is not None and any(ds.deployment_contract is None for ds in self.datasets.values()):raise ValueError('unverified dataset cannot train verified deployment artifact')
        if hasattr(policy, 'first_action_index'):
            policy.first_action_index = max(ds.first_action_index for ds in self.datasets.values())
            if policy.first_action_index and policy.successful_updates==0:
                policy.state_recipe='observed-state-v2'
        native_warmup = stateful and getattr(policy,'state_recipe',None)=='observed-state-v2'
        self.burn_in = burn_in if burn_in is not None else (8 if native_warmup else 0)
        if cache_bytes is not None:
            # An explicit budget bounds decoded frames across the whole trainer.
            shared_cache = DecodedFrameCache(cache_bytes)
            for ds in self.datasets.values():
                ds.cache = shared_cache
        else:
            indexed_datasets = [
                ds for ds in self.datasets.values()
                if all(ep['replay'].indexed_video for ep in ds.episodes.values())
            ]
            compact_cache = (frame_stack == 4 and self.tick_stride_range == (1, 1)
                             and stateful and chunk_steps == 4
                             and (self.burn_in == 0 or native_warmup and self.burn_in <= 8))
            if indexed_datasets and (compact_cache or len(indexed_datasets) > 1):
                shared_cache = (DecodedFrameCache(32 * 1024 * 1024) if compact_cache
                                else DecodedFrameCache())
                for ds in indexed_datasets:
                    ds.cache = shared_cache
        if policy.deployment_contract is not None:policy.checkpoint_metadata(self.training_capabilities)
        if self.use_quality_weights:
            from ..dataset.feedback import episode_tick_weights
            for game,ds in self.datasets.items():
                self.quality_weights[game]={}
                for eid,episode in ds.episodes.items():
                    aligned = episode['aligned']
                    signals, times = (episode['signals'], None) if aligned is None else (aligned[0], aligned[2])
                    weights = episode_tick_weights(ds.root, eid, signals, times=times,
                                                   exclude_negative=exclude_negative, max_weight=max_quality_weight)
                    self.quality_weights[game][eid] = (weights, times)
                self.mixed.games[game] = _quality_training_refs(
                    ds, self.mixed.games[game], self.quality_weights[game],
                )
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

    def _feedback_weights(self, ref, decision_ns, horizon):
        weights, times = self.quality_weights[ref.game][ref.episode_id]
        if times is None:
            return weights[ref.tick_index:ref.tick_index + horizon]
        expected = decision_ns + np.arange(horizon, dtype=np.int64) * FRAME_PERIOD_NS
        return weights[times.searchsorted(expected)]

    def _next_sample(self,reference=None,*,drop_override=None,loaded=None):
        ref = self.mixed.sample(self.rng) if reference is None else reference
        if loaded is None:
            idx = self.lookup[ref.game][ref.episode_id, ref.tick_index]
            loaded = self.datasets[ref.game][idx]
        sample = dict(loaded)
        fill_index = self.speech_fill.get(ref.game)
        if fill_index is not None:
            # Supervision metadata only; never an observation/goal feature.
            sample['speech_fill_pending'] = fill_index.pending_at(ref.episode_id, sample['decision_ns'])
        if self.action_format==ACTION_WIRE_FORMAT:sample['training_capabilities']=self.training_capabilities
        if any(any(m) for m in sample.get('pen_label_mask',())) and not getattr(self.policy,'pen_enabled',False):raise ValueError('pen labels require a pen-enabled adapter')
        if self.use_quality_weights:
            mask=sample['action_loss_mask'].copy()
            weights = self._feedback_weights(ref, sample['decision_ns'], len(mask))
            first = self.datasets[ref.game].first_train_action(ref.episode_id,ref.tick_index)
            sample['quality_weight'] = float(weights[first]) if first<len(weights) else 0.
            mask[:len(weights)] &= weights > 0
            sample['action_loss_mask']=mask
        if self.use_voice_goals:
            from ..dataset.voice_goals import resolve_dialogue_for_tick
            dialogue = resolve_dialogue_for_tick(sample['decision_ns'], self.voice_goals[ref.game][ref.episode_id])
            sample['voice_dialogue'] = dialogue
            if dialogue['user_goal']:
                sample['goal_text'] = dialogue['user_goal']
                sample['goal_source'] = 'user'
        sample['goal_text'] = apply_condition_dropout(
            sample.get('goal_text', ''),
            stage=self.stage,
            drop_prob=self.drop_prob if drop_override is None else float(drop_override),
            rng=self.rng,source=sample.get('goal_source','sys2'),
        )
        if sample['goal_text']:
            from ..core.deployment import format_goal
            sample['goal_text'],sample['goal_source']=format_goal(sample['goal_text'])
        else:
            sample['goal_source'] = None
        return ref.game, sample

    def _ordered_samples(self):
        first=self.mixed.sample(self.rng)
        if not self.stateful:return [self._next_sample(first)],0
        drop=bool(self.drop_prob>0 and self.rng.random()<self.drop_prob)
        ds=self.datasets[first.game];eid=first.episode_id
        # Sample a supervised start; retain every preceding causal observation for burn-in.
        index=self.lookup[first.game][eid,first.tick_index]
        lo=max(0,index-self.burn_in)
        indices=[j for j in range(lo,min(len(ds),index+self.chunk_steps)) if ds.index[j][0]==eid]
        rows=[]
        from dataclasses import replace
        loaded = ds.load_chunk(indices) if self.frame_stack == 4 else [None] * len(indices)
        warm_count=sum(j<index for j in indices)
        if warm_count and loaded[warm_count] is not None:
            # Replay only the causal suffix of the same observation stream.
            # The normal policy reset at a boundary inside the supervised
            # portion still applies.
            start=warm_count
            keys = getattr(self.policy, 'memory_stream_fields', ('target_version', 'control_source', 'input_epoch'))
            while start:
                after,before=loaded[start],loaded[start-1]
                if (after.get('discontinuity') or after['decision_ns'] <= before['decision_ns']
                        or any(after.get(key) != before.get(key) for key in keys)):
                    break
                start-=1
            indices=indices[start:]
            loaded=loaded[start:]
            warm_count-=start
        for j, sample in zip(indices, loaded):
            _,tick=ds.index[j]
            if (eid,tick) not in self.lookup[first.game]:continue
            decision_ns = sample['decision_ns'] if sample is not None else ds.episodes[eid]['signals'][tick]['decision_ns']
            ref = replace(first, tick_index=tick, decision_ns=decision_ns)
            rows.append(self._next_sample(ref, drop_override=drop, loaded=sample))
        return rows,warm_count

    def train_step(self):
        import torch
        self.policy.train()
        self.policy.lm.eval()
        self.policy.reset_memory('episode_start')
        self.optimizer.zero_grad(set_to_none=True)
        rows,warm_count=self._ordered_samples()
        selected=next(((i,g,s) for i,(g,s) in reversed(list(enumerate(rows))) if i>=warm_count and s.get('quality_weight',1.)>0 and s['action_loss_mask'].any()),None)
        if selected is None:raise ValueError('ordered chunk has no supervised step')
        last_supervised,game,sample=selected
        def chunk_loss():
            losses=[]
            # memory_chunk owns TBPTT; lifecycle still resets source/epoch discontinuities.
            from contextlib import nullcontext
            training_rows = (_stage_shared_training_frames(rows, next(self.policy.parameters()).device)
                             if self.use_cuda and self.frame_stack == 4 else rows)
            with self.policy.memory_chunk() if hasattr(self.policy,'memory_chunk') else nullcontext():
                for i,(_,item) in enumerate(training_rows):
                    if i<warm_count or i>last_supervised:
                        with torch.no_grad():self.policy.features(item)
                        self.policy.detach_memory()
                    elif item.get('quality_weight',1.)<=0 or not item['action_loss_mask'].any():
                        self.policy.features(item)  # Preserve in-chunk autograd through unsupervised observations.
                    else:losses.append(compute_joint_step_loss(self.policy,item,recon_weight=self.recon_weight,quality_weight=item.get('quality_weight',1.0)))
            if not losses:raise ValueError('ordered chunk has no supervised step')
            return {key:torch.stack([v[key] for v in losses]).mean() for key in ('loss','action_loss','recon_loss','weighted_policy_loss')+ (('talk_loss',) if all('talk_loss' in v for v in losses) else ())}

        if self.use_cuda:
            with torch.autocast('cuda', dtype=torch.float16):
                out = chunk_loss()
        else:
            out = chunk_loss()
        # BC delegates nonfinite CUDA updates to GradScaler and keeps its existing CPU behavior.
        update = optimizer_step(self.policy,self.optimizer,self.scaler,out['loss'],self.grad_clip,check_finite=False)
        self.optimizer.zero_grad(set_to_none=True)

        assert not self.policy.lm.training and not any(p.requires_grad for p in self.policy.lm.parameters())
        if not update['skipped']:self.policy.successful_updates+=1
        self.policy.detach_memory()
        return dict(
            game=game,
            loss=update['loss'],
            action_loss=float(out['action_loss'].detach()),
            recon_loss=float(out['recon_loss'].detach()),
            weighted_policy_loss=float(out['weighted_policy_loss'].detach()),
            grad_norm=update['grad_norm'],
            skipped=update['skipped'],
            **({'talk_loss':float(out['talk_loss'].detach())} if 'talk_loss' in out else {}),
            **({'quality_weight':float(np.mean([s['quality_weight'] for i,(_,s) in enumerate(rows) if i>=warm_count and s['quality_weight']>0 and s['action_loss_mask'].any()]))} if self.use_quality_weights else {}),
        )

    def train_steps(self, num_steps):
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError('num_steps must be a positive integer')
        return [self.train_step() for _ in range(num_steps)]

    def save_checkpoint(self, path):
        return save_checkpoint_atomic(self.policy.checkpoint_payload(), path)
