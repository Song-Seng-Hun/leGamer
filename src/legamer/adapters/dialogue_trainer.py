"""Interleave ordinary BC and assistant-only byte AR without duplicating the LM.

ratio=0 and no reply timelines delegates unchanged to MixedGameTrainer. Importing
this module does not import torch; construct a trainer to opt into neural work.
"""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import platform
import math
import numpy as np
from ..dataset.dialogue import DialogueDataset,ChatMessage,format_chat_bytes
from ..dataset.voice_goals import load_episode_dialogue


_MIN_DIALOGUE_FEEDBACK_TICKS = 1024
_MAX_DIALOGUE_FEEDBACK_TICKS = 262_144


def _dialogue_episode_weights(dataset, eid, *, use_feedback, advantage_beta):
    """Load dialogue weights over the full canonical signal grid."""
    import pyarrow as pa
    from ..dataset.aligned_label_cache import load_or_compile
    from ..dataset.episode_sidecar import episode_sidecar_path
    from ..dataset.feedback import _apply_tick_weights, _read_feedback_events, _weight_ranges, feedback_tick_times
    from .rl_finetune import _advantages_for_times
    from .rl_score_cache import _advantage_source_revision

    root = Path(dataset.root)
    path = episode_sidecar_path(root, eid, 'feedback')
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None

    episode = dataset.episodes[eid]
    signals = episode['signals']
    count = len(signals)
    with_advantage = advantage_beta is not None

    def compute():
        events = tuple(_read_feedback_events(pa.BufferReader(content), eid))
        if not events:
            return None
        times = feedback_tick_times(signals)
        weights = (_apply_tick_weights(count, _weight_ranges(times, events)) if use_feedback
                   else np.ones(count, dtype=np.float32))
        advantage = (_advantages_for_times(times, events, gamma=.95) if with_advantage
                     else np.zeros(count, dtype=np.float32))
        return weights, advantage

    signal_sha = episode.get('stack_signal_sha')  # The window loader verified these canonical bytes.
    if (not signal_sha or not _MIN_DIALOGUE_FEEDBACK_TICKS <= count <= _MAX_DIALOGUE_FEEDBACK_TICKS
        or any((base/'staging_manifest.json').is_file() for base in (root, root.parent))):
        components = compute()
    else:
        recipe = ('dialogue-feedback-components-v1', signal_sha, eid, count, use_feedback, with_advantage,
                  _advantage_source_revision(), np.__version__, pa.__version__,
                  platform.node(), platform.machine())
        key = sha256(repr(recipe).encode() + sha256(content).digest()).digest()
        schema = pa.schema([('weight', pa.float32()), ('advantage', pa.float32())])

        def compile_table():
            values = compute()
            return pa.Table.from_arrays(values if values is not None else ([], []), schema=schema)

        table = load_or_compile(root/'.dialogue-feedback-cache', eid, key, compile_table,
                                validate=lambda value: value.schema == schema and value.num_rows in (0, count)
                                and all(not column.null_count for column in value.columns))
        components = tuple(column.to_numpy() for column in table.columns) if table.num_rows else None
    if components is None:
        return None
    weights, advantage = components
    if with_advantage:
        weights = weights * np.exp(np.clip(advantage_beta * advantage, -3., 3.))
    return weights


def _format_game_reply(prompt, reply, max_bytes):
    return format_chat_bytes((ChatMessage('user', prompt), ChatMessage('assistant', reply)),
                             max_bytes=max_bytes)


def _trainable_parameters_finite(policy):
    import torch

    cuda_checks = {}
    for parameter in policy.parameters():
        if not parameter.requires_grad:
            continue
        finite = torch.isfinite(parameter).all()
        if parameter.is_cuda:
            cuda_checks.setdefault(parameter.device, []).append(finite)
        elif not finite:
            return False
    # Read one scalar per CUDA device instead of synchronizing for each parameter.
    return all(torch.stack(checks).all() for checks in cuda_checks.values())


class JointDialogueTrainer:
    def __init__(self,policy,data_root,*,dialogue_jsonl=None,dialogue_targets=None,dialogue_ratio=0.,lora_rank=4,lora_alpha=8.,text_weight=1.,speak_weight=1.,max_bytes=512,lr=3e-4,seed=0,dialogue_feedback=False,dialogue_advantage_beta=None,**game_kwargs):
        if getattr(policy,'architecture','legacy')!='legacy':raise ValueError('JointDialogueTrainer owns legacy text events; unified_haru uses policy.loss talk targets')
        if not math.isfinite(dialogue_ratio) or not 0<=dialogue_ratio<=1 or not all(math.isfinite(x) and x>=0 for x in (text_weight,speak_weight)):raise ValueError('valid dialogue ratio and loss weights required')
        if dialogue_ratio>0 and dialogue_jsonl is None:raise ValueError('positive dialogue_ratio requires a chat JSONL')
        from .trainer import MixedGameTrainer
        use_voice_goals = bool(game_kwargs.pop('use_voice_goals', False))
        self.policy=policy;self.game=MixedGameTrainer(policy,data_root,lr=lr,seed=seed,**game_kwargs)
        approved = {}
        if dialogue_targets is not None:
            from ..dataset.dialogue_augmentation import load_augmentation_targets
            if isinstance(dialogue_targets,(str,Path)):
                if len(self.game.datasets)!=1:raise ValueError('multi-game dialogue targets require explicit game-to-export mapping')
                dialogue_targets={next(iter(self.game.datasets)):dialogue_targets}
            if not isinstance(dialogue_targets,dict) or not dialogue_targets.keys()<=self.game.datasets.keys():raise ValueError('unknown dialogue target game')
            for game,path in dialogue_targets.items():
                approved[game] = load_augmentation_targets(self.game.datasets[game].root, path)
        # Exports can cover multiple splits; only selected episodes enter training.
        self.rows = {}
        self.dialogue_weights = {}
        if type(dialogue_feedback) is not bool or (dialogue_advantage_beta is not None and
                (not math.isfinite(dialogue_advantage_beta) or dialogue_advantage_beta < 0)):
            raise ValueError('valid dialogue feedback and advantage settings required')
        timelines = {}
        for game, dataset in self.game.datasets.items():
            self.rows[game], timelines[game] = {}, {}
            for eid in dataset.episodes:
                rows, timeline = load_episode_dialogue(dataset.root, eid, approved_rows=approved.get(game, {}).get(eid, ()))
                self.rows[game][eid], timelines[game][eid] = rows, timeline
                if dialogue_feedback or dialogue_advantage_beta is not None:
                    weights = _dialogue_episode_weights(
                        dataset, eid, use_feedback=dialogue_feedback, advantage_beta=dialogue_advantage_beta)
                    if weights is not None:
                        self.dialogue_weights[game, eid] = weights
        self.active=dialogue_ratio>0 or any(r['speaker'] in ('assistant','self') for game in self.rows.values() for rows in game.values() for r in rows) or any(n.endswith('.lora_A') for n,_ in policy.lm.named_parameters())
        self.dialogue_ratio=float(dialogue_ratio);self.text_weight=float(text_weight);self.speak_weight=float(speak_weight);self.max_bytes=max_bytes;self.rank=lora_rank;self.alpha=lora_alpha
        self.chat=DialogueDataset(dialogue_jsonl,max_bytes=max_bytes) if dialogue_jsonl is not None else None
        self.rng=np.random.default_rng(seed);self.last_finite=True
        self.game.use_voice_goals = self.active or use_voice_goals
        if self.game.use_voice_goals:
            self.game.voice_goals = timelines
        if not self.active:return
        self._cached_game_reply = lru_cache(maxsize=32)(_format_game_reply)
        import torch
        from .dialogue_lora import attach_dialogue_lora,SpeakGateHead,LoRALinear
        attach_dialogue_lora(policy,rank=lora_rank,alpha=lora_alpha)
        self.targets=tuple(name for name,module in policy.lm.named_modules() if isinstance(module,LoRALinear))
        if any(module.rank!=lora_rank or module.alpha!=lora_alpha for module in policy.lm.modules() if isinstance(module,LoRALinear)):raise ValueError('all attached LoRA modules must share trainer rank/alpha')
        if not hasattr(policy,'speak_gate'):policy.speak_gate=SpeakGateHead(policy.action.cfg.d_center).to(next(policy.parameters()).device)
        self.speak_gate=policy.speak_gate
        self.optimizer=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=lr,weight_decay=game_kwargs.get('weight_decay',1e-5))
        self.game.optimizer=self.optimizer
        # MixedGameTrainer has already selected the split and applied quality weights.
        self.references = [ref for refs in self.game.mixed.games.values() for ref in refs]

    def _game_reply_bytes(self, prompt, reply):
        max_bytes = self.max_bytes
        if (type(max_bytes) is int and 2 <= max_bytes <= 1024
            and isinstance(prompt, str) and isinstance(reply, str) and len(prompt) + len(reply) <= 2048):
            return self._cached_game_reply(prompt, reply, max_bytes)
        return _format_game_reply(prompt, reply, max_bytes)

    def train_step(self,*,kind=None):
        if not self.active:
            if kind not in (None,'game'):raise ValueError('dialogue adaptation is disabled')
            return self.game.train_step()
        import torch
        from torch.nn import functional as F
        from .trainer import compute_joint_step_loss
        from .dialogue_lora import compute_text_ar_loss
        from .optimizer_step import optimizer_step
        if kind is None:kind='chat' if self.rng.random()<self.dialogue_ratio else 'game'
        if kind not in ('chat','game') or (kind=='chat' and self.chat is None):raise ValueError('available training kind required')
        self.policy.train()
        # LoRA attachment and checkpoint loading set the gradient flags.
        if self.policy.lm.training:
            self.policy.lm.eval()
        self.policy.reset_memory('discontinuity')
        self.optimizer.zero_grad(set_to_none=True)
        zero=next(self.policy.parameters()).new_zeros(());action=recon=gate=text=zero;game=None
        self.last_finite=False
        dialogue_weight = 1.
        with torch.autocast('cuda',dtype=torch.float16,enabled=self.game.use_cuda):
            if kind=='chat':
                sample=self.chat[int(self.rng.integers(len(self.chat)))];text=compute_text_ar_loss(self.policy,sample['input_ids'],sample['target_ids'],mask=sample['assistant_mask']);loss=self.text_weight*text
            else:
                ref=self.game.mixed.sample(self.game.rng);game,sample=self.game._next_sample(reference=ref)
                dialogue=sample['voice_dialogue']
                weights = self.dialogue_weights.get((ref.game, ref.episode_id))
                if weights is not None:
                    dialogue_weight = float(weights[ref.tick_index])
                out=compute_joint_step_loss(self.policy,sample,recon_weight=self.game.recon_weight,quality_weight=sample.get('quality_weight',1.))
                action=out['action_loss'];recon=out['recon_loss']
                if dialogue['reply_text'] or not sample.get('speech_fill_pending',False):
                    gate_logits=self.speak_gate(out['action_out']['central_hidden']);gate=F.binary_cross_entropy_with_logits(gate_logits,torch.full_like(gate_logits,float(bool(dialogue['reply_text']))))
                if dialogue['reply_text']:
                    prompt=dialogue['user_goal'] or sample['goal_text'] or 'Continue.'
                    chat = self._game_reply_bytes(prompt, dialogue['reply_text'])
                    text=compute_text_ar_loss(self.policy,chat['input_ids'],chat['target_ids'],mask=chat['assistant_mask'])
                loss=out['loss']+dialogue_weight*(self.speak_weight*gate+self.text_weight*text)
        result=optimizer_step(self.policy,self.optimizer,self.game.scaler,loss,self.game.grad_clip)
        finite = _trainable_parameters_finite(self.policy)
        self.last_finite = finite and not result['skipped']
        self.policy.detach_memory()
        if not finite:raise ValueError('nonfinite joint update; checkpoint refused')
        return dict(result,kind=kind,game=game,dialogue_weight=dialogue_weight,action_loss=float(action.detach()),recon_loss=float(recon.detach()),speak_gate_loss=float(gate.detach()),text_loss=float(text.detach()))

    def train_steps(self,num_steps):
        if type(num_steps) is not int or num_steps<1:raise ValueError('positive step count required')
        return [self.train_step() for _ in range(num_steps)]

    def save_checkpoint(self,path):
        if not self.active:return self.game.save_checkpoint(path)
        from .dialogue_lora import extract_lora_state_dict
        from .checkpoint_io import save_checkpoint_atomic
        if not self.last_finite or not _trainable_parameters_finite(self.policy):raise ValueError('refusing nonfinite checkpoint')
        learned={k:v for k,v in self.policy.learned_state_dict().items() if not k.startswith('speak_gate.')}
        fmt='legamer-joint-dialogue-v2' if self.policy.action_format=='action-v2' else 'legamer-joint-dialogue-v1'
        return save_checkpoint_atomic(dict(format=fmt,learned=self.policy.checkpoint_payload(learned),speak_gate={k:v.detach().cpu() for k,v in self.speak_gate.state_dict().items()},lora=extract_lora_state_dict(self.policy),rank=self.rank,alpha=self.alpha,targets=self.targets),path)


def load_joint_checkpoint(policy,path):
    import torch
    from .dialogue_lora import attach_dialogue_lora,load_lora_state_dict,SpeakGateHead
    payload=torch.load(path,map_location='cpu',weights_only=True)
    fmt='legamer-joint-dialogue-v2' if policy.action_format=='action-v2' else 'legamer-joint-dialogue-v1'
    if payload.get('format')!=fmt:raise ValueError('joint dialogue checkpoint action format mismatch')
    learned=policy.unpack_policy_checkpoint(payload['learned'])
    if any(k.startswith('lm.') for k in learned):raise ValueError('base LM keys forbidden')
    expected={k:v for k,v in policy.state_dict().items() if not k.startswith(('lm.','speak_gate.'))}
    if set(expected)!=set(learned) or any(expected[k].shape!=v.shape or not torch.isfinite(v).all() for k,v in learned.items()):raise ValueError('policy checkpoint mismatch/nonfinite values')
    attach_dialogue_lora(policy,rank=payload['rank'],alpha=payload['alpha'],target_names=payload['targets'])
    if not hasattr(policy,'speak_gate'):policy.speak_gate=SpeakGateHead(policy.action.cfg.d_center).to(next(policy.parameters()).device)
    policy.load_state_dict(learned,strict=False);policy.speak_gate.load_state_dict(payload['speak_gate'],strict=True);load_lora_state_dict(policy,payload['lora'])
    if policy.action_format=='action-v2':policy.training_capabilities=tuple(payload['learned']['metadata']['training_capabilities'])
    policy.invalidate_policy_runtime();return payload['format']


def run_synthetic_demo(out_dir,*,steps=4):
    import json
    from .rest import synthetic_demo_components
    from .dialogue_lora import predict_with_dialogue
    from ..dataset.voice_goals import GoalSegment,write_episode_goals
    root=Path(out_dir);root.mkdir(parents=True,exist_ok=True);policy,collect,_=synthetic_demo_components();data=root/'data';collect(policy,data)
    # Real recorded synthetic episodes, with overlapping user/reply timelines.
    from ..dataset.window import LeGamerWindowDataset
    ds=LeGamerWindowDataset(data,split='train',horizon=policy.action.cfg.horizon)
    for eid,ep in ds.episodes.items():
        end=int(ep['terminal_ns'])+1
        write_episode_goals(data,eid,[GoalSegment(eid,0,end,'Click the target.','manual_timeline',speaker='user'),GoalSegment(eid,0,end,'On it.','manual_timeline',speaker='assistant')])
    chat=root/'chat.jsonl';chat.write_text(json.dumps(dict(messages=[dict(role='user',content='Hello'),dict(role='assistant',content='Hi!')]))+'\n',encoding='utf8')
    trainer=JointDialogueTrainer(policy,{'demo':data},dialogue_jsonl=chat,dialogue_ratio=.5,keep_idle_ratio=1.,drop_prob=0.,max_bytes=128)
    metrics=[trainer.train_step(kind='game' if i%2==0 else 'chat') for i in range(steps)]
    checkpoint=trainer.save_checkpoint(root/'joint.pt');policy.eval();policy.reset_memory('discontinuity');sample=trainer.game._next_sample(reference=trainer.references[0])[1]
    _,reply,prob=predict_with_dialogue(policy,sample,speak_gate=trainer.speak_gate,force_reply=True,max_new_bytes=8)
    result=dict(metrics=metrics,checkpoint=str(checkpoint),reply=reply,speak_prob=prob,base_lm_frozen=all(not p.requires_grad for n,p in policy.lm.named_parameters() if not n.endswith(('.lora_A','.lora_B'))))
    (root/'demo.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8');return result
