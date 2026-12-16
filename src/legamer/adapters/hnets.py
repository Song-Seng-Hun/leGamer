"""Explicit opt-in H-nets policy. No fallback model or implicit source checkout."""
import os
import sys
from pathlib import Path
from dataclasses import replace,asdict
import json
from collections import OrderedDict,deque
from contextlib import contextmanager
from functools import lru_cache
import time,math
import numpy as np
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
import torch
from torch import nn

_source=os.environ.get('LEGAMER_HNETS_SOURCE')
if _source:
    root=Path(_source).resolve()
    if not (root/'hnets'/'model.py').is_file(): raise ImportError('LEGAMER_HNETS_SOURCE is not an H-nets source root')
    sys.path.insert(0,str(root))
try:
    from hnets.model import HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec,StreamingState
    from hnets.vision_hit import VisionHiTConfig,VisionHiTEncoder,CentralPrefixAdapter,VisionPacket
    from hnets.action_hnet import ActionHNet,ActionHNetConfig
    from hnets.action_codec import ActionState as HActionState
    from hnets.action_head_v2 import ActionHNetV2,ActionV2Config
    from hnets.action_v2 import ActionStateV2 as HActionStateV2,MotionSpec as HMotionSpec
    from hnets.multimodal_session import MultimodalSession,PlatonSlotFusion,SessionConflict
except ImportError as exc:
    raise ImportError('H-nets adapter requires torch and an installed H-nets package or LEGAMER_HNETS_SOURCE') from exc


@lru_cache(maxsize=128)
def _goal_utf8(text):
    # frombuffer needs writable storage. Only the widened copy leaves _goal_ids.
    return bytearray(text, 'utf8')


def _goal_ids(text, device):
    if len(text) <= 32:
        return torch.tensor([list(text.encode('utf8')) or [256]], device=device, dtype=torch.long)
    encoded = _goal_utf8(text) if len(text) <= 512 else bytearray(text, 'utf8')
    return torch.frombuffer(encoded, dtype=torch.uint8).view(1, -1).to(device=device, dtype=torch.long)


def detached(value):
    if torch.is_tensor(value):return value.detach()
    if isinstance(value,dict):return {k:detached(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(detached(v) for v in value)
    if isinstance(value,list):return [detached(v) for v in value]
    if isinstance(value,StreamingState):return StreamingState(detached(value.rows))
    return value


class BoundedSession(MultimodalSession):
    """Native rolling session plus leGamer's CUDA training checkpoint boundary.

    Rolling KV eviction, absolute clocks and graph execution belong to H-nets.
    set_acceleration is selected by the policy only for CUDA/eval/no-grad.
    Checkpoint recomputation replays native append without replaying an event.
    """
    def __init__(self,*args,checkpoint_center=True,**kwargs):
        self.checkpoint_center=checkpoint_center
        self._native_runner=None;self.accel_active=False
        super().__init__(*args,rolling_window=True,**kwargs)

    def clear_cuda_graphs(self):
        if self._native_runner is not None:self._native_runner.clear()

    def set_acceleration(self,active):
        if active==self.accel_active:return
        self.clear_cuda_graphs()
        if active and self._native_runner is None:
            self._native_runner=self.center.create_cuda_graph_runner(max_center_tokens=self.max_center_tokens)
        self.accel_active=active
        self.graph_runner=self._native_runner if active else None

    def _append(self,tokens,kind,metadata=None):
        if self.checkpoint_center and tokens.is_cuda and torch.is_grad_enabled() and (tokens.requires_grad or self.center_state is not None):
            def replay(value,prior):
                with self._lock:
                    saved=(self.center_state,self.last_hidden,self.last_kind,self._active,self.graph_runner)
                    self.center_state=prior;self._active=True;self.graph_runner=None
                    try:
                        out=super(BoundedSession,self)._append(value,kind,metadata)
                        return out,self.center_state
                    finally:
                        self.center_state,self.last_hidden,self.last_kind,self._active,self.graph_runner=saved
            out,core=checkpoint(replay,tokens,self.center_state,use_reentrant=False)
            self.center_state=core;self.last_hidden=out[:,-1:];self.last_kind=kind
            return out
        return super()._append(tokens,kind,metadata)

    def detach(self):
        self.center_state=detached(self.center_state);self.text_cache=detached(self.text_cache);self.last_hidden=detached(self.last_hidden)


class RecurrentSlots(nn.Module):
    def __init__(self,dim,count,mem_write_mode='broadcast'):
        super().__init__()
        if type(count) is not int or count not in (0,8):raise ValueError('MEM tokens must be0 or8')
        if mem_write_mode not in ('broadcast','selective'):raise ValueError('invalid memory write mode')
        self.mem_write_mode=mem_write_mode
        self.count=count
        if not count:return
        rank=min(64,dim)
        self.initial=nn.Parameter(torch.randn(count,dim)*.02)
        self.query=nn.Linear(dim,rank,bias=False);self.key=nn.Linear(dim,rank,bias=False)
        self.down=nn.Linear(dim,rank);self.up=nn.Linear(rank,dim)
        self.gate=nn.Linear(rank,1);nn.init.constant_(self.gate.bias,-1.)
        self.read_scale=nn.Parameter(torch.tensor(.1));self.norm=nn.LayerNorm(dim)
        if mem_write_mode=='selective':
            # Content starts with unit-RMS distinct rows; zero post gate keeps
            # initial policy outputs unchanged. Addresses persist across writes.
            nn.init.orthogonal_(self.initial,gain=math.sqrt(dim))
            self.slot_address=nn.Parameter(torch.empty(count,rank))
            nn.init.orthogonal_(self.slot_address)
            self.input_norm=nn.LayerNorm(dim)
            self.write_norm=nn.LayerNorm(rank,elementwise_affine=False)
            self.write_query=nn.Linear(dim,rank,bias=False)
            self.write_key=nn.Linear(dim,rank,bias=False)
    def _slot_weights(self,normalized_hidden,normalized_state,*,write):
        query=self.write_query if write else self.query
        key=self.write_key if write else self.key
        rank=query.out_features
        q=F.layer_norm(query(normalized_hidden).float(),(rank,))
        k=F.layer_norm((key(normalized_state)+self.slot_address[None]).float(),(rank,))
        # Unit-RMS q/k and scale.25 bound logits to +/-2 at rank<=64.
        # With8slots, even the worst bound gives max weight<.9.
        return (.25*(q@k.transpose(-1,-2))/math.sqrt(rank)).softmax(-1)

    def reset_state(self):return self.initial.unsqueeze(0) if self.count else None
    def read(self,tokens,state):
        if not self.count:return tokens
        if self.mem_write_mode=='selective':
            normalized_state=self.norm(state)
            weights=self._slot_weights(self.input_norm(tokens),normalized_state,write=False).to(tokens.dtype)
            return tokens+torch.tanh(self.read_scale)*weights@normalized_state.to(tokens.dtype)
        weights=torch.softmax((self.query(tokens).float()@self.key(state).float().transpose(-1,-2))/math.sqrt(self.query.out_features),-1).to(tokens.dtype)
        return tokens+torch.tanh(self.read_scale)*weights@self.norm(state).to(tokens.dtype)
    def write(self,hidden,state):
        if not self.count:return None
        if self.mem_write_mode=='selective':
            h=self.input_norm(hidden);sn=self.norm(state)
            weights=self._slot_weights(h,sn,write=True)[:,0,:,None]
            x=torch.tanh(self.write_norm(self.down(sn+h)))
            gate=weights*torch.sigmoid(self.gate(x)).float()
            return state*(1-gate)+gate*self.up(x)
        x=torch.tanh(self.down(self.norm(state)+hidden));gate=torch.sigmoid(self.gate(x))
        return state*(1-gate)+gate*self.up(x)



class NormalizedCondition(nn.Linear):
    """Bound pre-tanh energy without clipping gradients or editing H-nets.

    Unit-variance input removes accidental feature-scale mismatch. Output LN
    removes learned common-mode projection growth. Gain is in(.5,1.5), so
    mean squared output is at most2.25 and <9% of units can exceed abs5.
    Existing Linear weight/bias names stay loadable; gain starts at1.
    """
    def __init__(self,in_features,out_features):
        super().__init__(in_features,out_features)
        nn.init.xavier_uniform_(self.weight,gain=.25);nn.init.zeros_(self.bias)
        self.gain_logit=nn.Parameter(torch.tensor(0.))
        self.register_buffer('feature_mean',torch.zeros(in_features))
        self.register_buffer('feature_scale',torch.ones(in_features))
    @torch.no_grad()
    def calibrate(self,training_inputs):
        """Fit once on frozen training features; never update from live/heldout."""
        if training_inputs.ndim!=2 or training_inputs.size(1)!=self.in_features or training_inputs.size(0)<2:
            raise ValueError('training calibration requires [N,in_features], N>=2')
        x=training_inputs.float()
        if not torch.isfinite(x).all():raise ValueError('nonfinite calibration features')
        self.feature_mean.copy_(x.mean(0));self.feature_scale.copy_(x.std(0,unbiased=False).clamp_min(.01))
    def forward(self,x):
        whitened=(x.float()-self.feature_mean)/self.feature_scale
        normalized=F.layer_norm(whitened,(self.in_features,))
        projected=F.linear(normalized,self.weight,self.bias)
        gain=.5+torch.sigmoid(self.gain_logit.float())
        return (F.layer_norm(projected.float(),(self.out_features,))*gain).to(projected.dtype)


class HNetBCPolicy(nn.Module):
    """B=1 causal window policy with explicitly bounded episode-local state.

    realtime_accel="auto" includes native graphs/prefix decode on CUDA eval
    under no_grad; CPU, training and gradient calls use plain native execution.
    Use "off" only for baseline comparisons or capture diagnostics. Active
    capture errors propagate. Mode/device/reset boundaries invalidate caches.

    Frozen text LM stays FP32/eval. Caller uses CUDA FP16 autocast. Synthetic UI
    exposes LMB only; profile conversion is an explicit old-H-nets boundary.
    """
    _frozen_lm_prefix = 'lm.'

    def __new__(cls,*args,**kwargs):
        if cls is HNetBCPolicy and kwargs.get('architecture')=='unified_platon':
            return object.__new__(UnifiedPlatonPolicy)
        return super().__new__(cls)

    def __init__(self,lm,*,horizon=4,vision_cfg=None,num_mem_tokens=0,max_center_tokens=256,vision_backend=None,architecture='legacy',mem_placement='pre_center',mem_write_mode='broadcast',realtime_accel="auto",action_profile="ui_client_px",generate_talk=False,max_talk_bytes=8,action_format='action-v1',motion=None,deployment_contract=None,with_audio=False,audio_cfg=None):
        super().__init__()
        if action_profile not in ("ui_client_px","game_raw_counts"):raise ValueError("unknown action profile")
        if architecture not in ('legacy','unified_haru'):raise ValueError('unknown policy architecture')
        self.architecture=architecture
        if action_format not in ('action-v1','action-v2'):raise ValueError('explicit action format required')
        if action_format=='action-v2' and architecture!='unified_haru':raise ValueError('action-v2 requires unified_haru')
        from ..core.deployment import DeploymentContract
        self.deployment_contract=DeploymentContract.from_dict(deployment_contract) if deployment_contract is not None else None
        self.successful_updates=0;self.artifact_verified=False;self.state_recipe='confirmed-prior-step-v1'
        self.action_format=action_format
        if action_format=='action-v2':
            if motion is None and self.deployment_contract is not None:motion=self.deployment_contract.motion
            if motion is None and action_profile=='ui_client_px':motion=HMotionSpec()
            if motion is None:raise ValueError('FPS v2 requires explicit raw-count MotionSpec')
            if not isinstance(motion,HMotionSpec):motion=HMotionSpec(**vars(motion))
            if motion.profile!=action_profile or tuple(motion.axis_range)!=(256.,256.):raise ValueError('policy requires matching profile and fixed +/-256 axis range')
        elif motion is not None:raise ValueError('motion metadata is action-v2 only')
        self.motion=motion
        self.training_capabilities=None
        if type(generate_talk) is not bool or type(max_talk_bytes) is not int or not 0<=max_talk_bytes<=256:raise ValueError('bool talk toggle and byte budget0..256 required')
        if generate_talk and architecture!='unified_haru':raise ValueError('shared-center talk requires unified_haru')
        self.generate_talk=generate_talk;self.max_talk_bytes=max_talk_bytes
        if vision_backend is None:vision_backend='hit' if architecture=='unified_haru' else 'hit_learned'
        if architecture=='unified_haru' and (vision_backend!='hit' or num_mem_tokens):raise ValueError('unified_haru requires direct hit vision and no extra recurrent slots')
        self.input_profile=action_profile
        self.lm=lm.requires_grad_(False).eval()
        if realtime_accel not in ("auto","off"):raise ValueError('realtime_accel must be auto or off')
        self.realtime_accel=realtime_accel
        d=lm.cfg.center.dim
        if vision_backend not in ('hit','conv_precision','hit_precision','hit_learned'):raise ValueError('unknown vision backend')
        if mem_placement not in ('pre_center','post_center'):raise ValueError('invalid memory placement')
        self.mem_placement=mem_placement
        self.vision_backend=vision_backend
        if isinstance(vision_cfg,dict):vision_cfg=VisionHiTConfig(**dict({'d_lv3':d},**vision_cfg))
        if architecture=='unified_haru':
            vision_cfg=vision_cfg or VisionHiTConfig(d_lv3=d,t_patch=4)
            if vision_cfg.t_patch not in (1,4) or vision_cfg.num_slots!=32 or vision_cfg.n_registers!=4:raise ValueError('unified_haru requires tpatch1/4,32 slots,4 registers')
        self.vision=LearnedHiTPrecisionBridge(d) if vision_backend=='hit_learned' else HiTPrecisionBridge(d) if vision_backend=='hit_precision' else ConvVisionBridge(d) if vision_backend=='conv_precision' else VisionHiTEncoder(vision_cfg or VisionHiTConfig(patch_size=32,d_lv1=64,d_lv2=96,d_lv3=d,
            heads_lv1=4,heads_lv2=4,heads_lv3=16,num_slots=2,window_size=2,ffn_mult=2.))
        self.frame_stack=self.vision.cfg.t_patch if vision_backend=='hit' else 1
        self.frame_size=self.vision.cfg.img_hw if vision_backend=='hit' else None
        if self.deployment_contract is not None:self.bind_deployment_contract(self.deployment_contract)
        self.vision_adapter=CentralPrefixAdapter(d,slot_order='row_major' if architecture=='unified_haru' else 'none',keep_first_slot=architecture!='unified_haru')
        action_cfg=ActionHNetConfig.parallel(d_center=d,hidden_dim=256,horizon=horizon) if architecture=='unified_haru' else ActionHNetConfig(d_center=d,hidden_dim=64,horizon=horizon)
        if action_profile=="game_raw_counts":action_cfg=replace(action_cfg,profiles=(action_profile,))
        self.action=ActionHNetV2(ActionV2Config(d_center=d,hidden_dim=256,horizon=horizon)) if action_format=='action-v2' else ActionHNet(action_cfg)
        if architecture=='legacy':self.action.decoder.condition=NormalizedCondition(2*d,self.action.cfg.hidden_dim)
        self.fusion=PlatonSlotFusion(d) if architecture=='legacy' else None
        if type(with_audio) is not bool or (audio_cfg is not None and not with_audio):
            raise ValueError('audio config requires explicit audio opt-in')
        self.audio_encoder = self.audio_adapter = None
        self.session=BoundedSession(self.lm,vision_adapter=self.vision_adapter,action_model=self.action,
                                      platon_fusion=self.fusion,enable_platon=architecture=='legacy',max_center_tokens=max_center_tokens,use_cuda_graph=False)

        if vision_backend=='hit' and architecture=='legacy':
            self.goal_embedding=nn.Embedding(258,64);self.goal_projection=nn.Linear(64,d)
            self.spatial_keys=nn.Linear(5,64);self.spatial_query=nn.Linear(d+64,64);self.spatial_projection=nn.Linear(64,d)
        else:
            self.goal_text_projection=nn.Linear(lm.embed.embedding_dim,64)
            self.goal_projection=nn.Linear(64,d)
        self.memory=RecurrentSlots(d,num_mem_tokens,mem_write_mode=mem_write_mode);self.num_mem_tokens=num_mem_tokens
        if mem_placement=='post_center' and num_mem_tokens:
            nn.init.zeros_(self.memory.read_scale)
        self.reset_count=0;self.reset_history=deque(maxlen=64);self._in_chunk=False;self.profile_latency=False
        if with_audio:
            from math import gcd
            from hnets.audio_hnet import AudioCentralAdapter, AudioHNet, AudioHNetConfig
            settings = dict(audio_cfg or {})
            settings.update(d_lv3=d, with_decoder=False, use_flow_head=False)
            settings.setdefault('head_dim', gcd(64, d))
            config = AudioHNetConfig(**settings)
            self.audio_encoder = AudioHNet(config)
            self.audio_adapter = AudioCentralAdapter(d, config.acoustic_dim, config.adapter_init_scale)
            self.session.audio_adapter = self.audio_adapter
        self.reset_memory()

    def _apply(self,fn):
        result=super()._apply(fn)
        if hasattr(self,'session'):
            self.session.set_acceleration(False)
            self.reset_memory('discontinuity')
        return result

    def _load_from_state_dict(self, *args, **kwargs):
        self._goal_bias_cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def reset_memory(self,reason='episode_start'):
        if not isinstance(reason,str) or not reason:raise ValueError('explicit reset reason required')
        self._goal_bias_cache = None
        self.session.reset();self.mem_state=self.memory.reset_state();self._binding=None;self._last_decision=None;self._goal_text=None
        self._context_start_ns=None if reason in ('window_change','user_takeover','source_change','discontinuity') else 0
        self._seen=OrderedDict();self.reset_count+=1;self.reset_history.append(reason);self.last_timings={}
        self._vision_state=None;self._last_clip=None;self._last_shared_hidden=None;self.last_talk=None

    def detach_memory(self):
        self.session.detach()
        if self.mem_state is not None:self.mem_state=self.mem_state.detach()

    @torch.no_grad()
    def prewarm(self,sample,*,steps=12):
        """Warm fixed signatures without retaining artificial observation history."""
        if self.training or type(steps) is not int or steps<1:raise ValueError('eval policy and positive warmup budget required')
        active=self.realtime_accel=='auto' and next(self.parameters()).is_cuda
        self.session.set_acceleration(active)
        policy_names=('mem_state','_binding','_last_decision','_goal_text','_context_start_ns','_vision_state','_last_clip','_last_shared_hidden','last_talk','last_timings','_goal_bias_cache')
        saved={name:getattr(self,name) for name in policy_names};saved['_seen']=self._seen.copy()
        session_names=('session_epoch','revision','event_seq','last_available_at_ms','center_state','text_cache','last_hidden','last_kind','session_mode','raw_cursors','observations','frames','pending_proposals','tape')
        prior={name:getattr(self.session,name) for name in session_names}
        try:
            for i in range(steps):
                warm=dict(sample,decision_ns=sample['decision_ns']+i*50_000_000,
                          frame_ids=tuple(f'prewarm:{i}:{j}' for j in range(len(sample['images']))))
                self.predict_chunk(warm,commit_prefix=self.action.cfg.horizon)
        finally:
            for name,value in saved.items():setattr(self,name,value)
            for name,value in prior.items():setattr(self.session,name,value)

    @contextmanager
    def memory_chunk(self):
        if self._in_chunk:raise RuntimeError('nested memory chunk')
        self._in_chunk=True
        try:yield self
        finally:self.detach_memory();self._in_chunk=False

    def _clock(self):
        if self.profile_latency and next(self.parameters()).is_cuda:torch.cuda.synchronize()
        return time.perf_counter()

    def _lifecycle(self,sample):
        binding=(sample.get('episode_id','anonymous'),sample.get('target_hwnd',sample.get('target_version','')),
                 sample.get('control_source','demo'),sample.get('input_epoch',0))
        decision=sample.get('decision_ns',0 if self._last_decision is None else self._last_decision+50_000_000)
        reason=None;already_active=self._binding is not None
        if self._binding is not None:
            if binding[0]!=self._binding[0]:reason='episode_start'
            elif binding[1]!=self._binding[1]:reason='window_change'
            elif binding[2]!=self._binding[2]:reason='user_takeover' if binding[2]=='user_takeover' else 'source_change'
            elif binding[3]!=self._binding[3] or sample.get('discontinuity') or decision<=self._last_decision:reason='discontinuity'
        if reason:self.reset_memory(reason)
        self._binding=binding;self._last_decision=decision
        if self._context_start_ns is None:self._context_start_ns=decision
        if not self._in_chunk and already_active and not reason:self.detach_memory()
        return decision//1_000_000

    @classmethod
    def from_checkpoint(cls,path,*,device='cuda',horizon=4,vision_cfg=None,num_mem_tokens=0,max_center_tokens=256,vision_backend=None,architecture='legacy',mem_placement='pre_center',mem_write_mode='broadcast',realtime_accel="auto",action_profile="ui_client_px",generate_talk=False,max_talk_bytes=8,action_format='action-v1',motion=None,deployment_contract=None,with_audio=False,central_every_n_ticks=2,pen_enabled=False,audio_cfg=None,_expected_frozen_lm_sha256=None,_offline_lm_hash_cache=None):
        if type(pen_enabled) is not bool or pen_enabled and architecture!='unified_platon':raise ValueError('pen_enabled requires unified_platon architecture')
        frozen_lm_sha256=None
        checkpoint_stamp = None
        if architecture=='unified_platon':
            from ..dataset.recorder import digest
            path=Path(path).resolve(strict=True)
            before=path.stat()
            # Only the offline trainer provides a hash cache. Artifact checks
            # use a full read before native execution can become eligible.
            if _offline_lm_hash_cache is not None and _expected_frozen_lm_sha256 is None:
                from ..dataset.staging_asset_cache import archive_stamp
                from ..tools.stt_model_hash import cached_weight_sha256
                checkpoint_stamp = archive_stamp(path)
                frozen_lm_sha256 = cached_weight_sha256(path, _offline_lm_hash_cache)
            else:
                frozen_lm_sha256=digest(path)
            if _expected_frozen_lm_sha256 is not None and frozen_lm_sha256!=_expected_frozen_lm_sha256:
                raise ValueError('Platon frozen LM SHA-256 mismatch')
        checkpoint=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        saved=dict(checkpoint['config'])
        saved['stages']=tuple(StageSpec(**s) for s in saved['stages']); saved['center']=CenterSpec(**saved['center'])
        lm=HierarchicalHNetLM(HierarchicalHNetConfig(**saved))
        lm.load_state_dict(checkpoint['model'],strict=True)
        if frozen_lm_sha256 is not None:
            after=path.stat()
            if (not os.path.samestat(before,after)
                    or (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
                    or (checkpoint_stamp is not None and archive_stamp(path) != checkpoint_stamp)):
                raise ValueError('Platon frozen LM checkpoint changed while loading')
        model=cls(lm,horizon=horizon,vision_cfg=vision_cfg,num_mem_tokens=num_mem_tokens,max_center_tokens=max_center_tokens,vision_backend=vision_backend,architecture=architecture,mem_placement=mem_placement,mem_write_mode=mem_write_mode,realtime_accel=realtime_accel,action_profile=action_profile,generate_talk=generate_talk,max_talk_bytes=max_talk_bytes,action_format=action_format,motion=motion,deployment_contract=deployment_contract,**({'with_audio':with_audio,'central_every_n_ticks':central_every_n_ticks,'pen_enabled':pen_enabled} if architecture=='unified_platon' else {'with_audio':with_audio,'audio_cfg':audio_cfg})).to(device)  # No half conversion: lattice weights must stay FP32.
        if frozen_lm_sha256 is not None:model.frozen_lm_sha256=frozen_lm_sha256
        model.reset_memory();model.source_step=checkpoint['step']
        return model

    def train(self,mode=True):
        changed=self.training!=mode
        super().train(mode); self.lm.eval()
        if changed and hasattr(self,'session'):
            self.session.set_acceleration(False);self.reset_memory('execution_mode')
        return self

    def _state(self,state):
        if getattr(state,'action_format','action-v1')!=getattr(self,'action_format','action-v1'):raise ValueError('sample/policy action format mismatch; explicit Step B v2 selection required')
        if state.profile!=self.input_profile: raise ValueError('sample/policy action profile mismatch')
        values=dict(vars(state))
        if self.action_format=='action-v1':values['profile']=self.action.cfg.profiles[0]
        return (HActionStateV2 if self.action_format=='action-v2' else HActionState)(**values)

    def _goal_features(self, text, device):
        cacheable = not self.training and not torch.is_grad_enabled()
        if cacheable:
            autocast = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
            key = (text, device, autocast)
            cached = self._goal_bias_cache
            if cached is not None and cached[0] == key:
                return cached[1]
        else:
            self._goal_bias_cache = None

        ids = _goal_ids(text, device)
        if self.architecture == 'unified_haru':
            goal = self.goal_text_projection(self.lm.embed(ids).mean(1))
        elif self.vision_backend == 'hit':
            goal = self.goal_embedding(ids).mean(1)
        else:
            # Frozen native byte embeddings, kept in FP32 before the goal projection.
            goal = self.goal_text_projection(self.lm.embed(ids).mean(1).float())
        features = (ids, goal, self.goal_projection(goal).unsqueeze(1) * .1)
        if cacheable:
            self._goal_bias_cache = (key, features)
        return features

    def _audio_tokens(self, sample, device):
        audio, tokens, embed = sample.get('audio'), sample.get('audio_tokens'), sample.get('audio_embed')
        if sum(value is not None for value in (audio, tokens, embed)) > 1:
            raise ValueError('choose one audio input')
        if audio is None and tokens is None and embed is None:
            return None
        if self.audio_encoder is None:
            raise ValueError('audio requires with_audio=True')
        if audio is not None:
            fields = audio if isinstance(audio, dict) else {'mel': audio}
            mel = torch.as_tensor(fields['mel'], device=device, dtype=torch.float32)
            acoustic = fields.get('acoustic')
            valid = fields.get('valid')
            if acoustic is not None:
                acoustic = torch.as_tensor(acoustic, device=device, dtype=mel.dtype)
            if valid is not None:
                valid = torch.as_tensor(valid, device=device, dtype=torch.bool)
            packet = self.audio_encoder(mel, acoustic=acoustic, valid=valid)['packet']
            indices = packet.valid[0].nonzero(as_tuple=True)[0]
            return self.audio_adapter.project_audio(packet)[:, indices] if indices.numel() else None
        tokens = torch.as_tensor(tokens if tokens is not None else embed, device=device)
        if (tokens.ndim != 3 or tokens.shape[0] != 1 or not tokens.shape[1]
                or tokens.shape[-1] != self.lm.cfg.center.dim or not tokens.dtype.is_floating_point):
            raise ValueError('audio tokens must be floating [1,T,Dcenter]')
        return tokens

    def _unified_features(self,sample):
        started=self._clock();device=next(self.parameters()).device
        active=self.realtime_accel=='auto' and device.type=='cuda' and not self.training and not torch.is_grad_enabled()
        if active!=self.session.accel_active:
            self.reset_memory('execution_mode');self.session.set_acceleration(active)
        at_ms=self._lifecycle(sample);state=self._state(sample['state'])
        _, _, goal = self._goal_features(sample.get('goal_text', ''), device)
        images=torch.as_tensor(sample['images'],device=device,dtype=torch.float32)/255.
        if self.frame_stack==4:
            if sample.get('frame_stack')!=4 or images.shape[0]!=4:raise ValueError('temporal4 sample required')
            image=images.permute(1,0,2,3).unsqueeze(0)
        else:image=images[-1:]
        mark=self._clock()
        packet,self._vision_state=self.vision.encode_stream_step(image,self._vision_state,frame_id=at_ms,use_cuda_graph=None if active else False)
        vision_ms=(self._clock()-mark)*1000;mark=self._clock()
        out=self.session.step_parallel(packet,state,self.session.stamp(at_ms,source='window',frame_seq=at_ms,target_version=sample.get('target_version','')),decode_action=False,action_state_bias=goal,audio_tokens=self._audio_tokens(sample, device))
        self._last_shared_hidden=out['hidden']
        self.last_timings=dict(vision=vision_ms,center=(self._clock()-mark)*1000,memory=0.,action=0.,total=(self._clock()-started)*1000)
        return out['hidden'],state

    def features(self,sample):
        if self.state_recipe=='legacy-zero-v0':sample=dict(sample,state=replace(sample['state'],last_executed=(0.,0.,0.)))
        if self.deployment_contract is not None:
            from ..core.deployment import format_goal
            self.deployment_contract.match(sample.get('deployment_contract'))
            sample=dict(sample,goal_text=format_goal(sample.get('goal_text',''),sample.get('goal_source'))[0])
        if self.architecture=='unified_haru':return self._unified_features(sample)
        started=self._clock();device=next(self.parameters()).device
        active=self.realtime_accel=="auto" and device.type=="cuda" and not self.training and not torch.is_grad_enabled()
        if active!=self.session.accel_active:
            self.reset_memory('execution_mode');self.session.set_acceleration(active)
        at_ms=self._lifecycle(sample)
        state = self._state(sample['state'])
        ids, goal, goal_token = self._goal_features(sample['goal_text'], device)
        timing={k:0. for k in ('vision','center','memory','action')}
        mark=self._clock()
        if sample['goal_text']!=self._goal_text:
            if self.vision_backend in ('conv_precision','hit_precision','hit_learned'):
                # Goal representation already comes from frozen native byte
                # embeddings. Dispatch its bounded token through the center;
                # avoid re-running the outer byte hierarchy for every reset.
                self.session.consume_aligned_slot({'text':goal_token},self.session.stamp(at_ms,source='goal'))
            else:self.session.consume_text(ids,self.session.stamp(at_ms,source='goal'))
            self._goal_text=sample['goal_text']
        timing['center']+=(self._clock()-mark)*1000
        mark=self._clock()
        versions=sample.get('frame_target_versions',(sample.get('target_version',''),)*len(sample['frame_ids']))
        available=sample.get('frame_available_ns',(self._context_start_ns,)*len(sample['frame_ids']))
        eligible=[i for i,fid in enumerate(sample['frame_ids']) if fid is not None and versions[i]==sample.get('target_version',versions[i]) and available[i]>=self._context_start_ns]
        new=[i for i in eligible if sample['frame_ids'][i] not in self._seen]
        temporal_indices=None
        if self.frame_stack>1:
            if sample.get('frame_stack')!=self.frame_stack or len(sample['images'])!=self.frame_stack:raise ValueError('temporal sample/policy frame-stack mismatch')
            temporal_indices=([eligible[0]]*(self.frame_stack-len(eligible))+eligible[-self.frame_stack:]) if eligible else []
            clip_key=tuple(sample['frame_ids'][i] for i in temporal_indices)
            new=eligible if temporal_indices and clip_key!=self._last_clip else []
        # A repeated frame ID is not a new observation. Stateless resets naturally
        # ingest the whole four-frame tape; persistent sessions ingest only new IDs.
        images=torch.as_tensor(sample['images'],device=device,dtype=torch.float32)/255.
        if new:
            unique=[]
            for i in new:
                fid=sample['frame_ids'][i]
                if fid not in self._seen:unique.append(i);self._seen[fid]=None
            while len(self._seen)>self.session.max_center_tokens:self._seen.popitem(last=False)
            if self.vision_backend in ('conv_precision','hit_precision','hit_learned'):
                context=self.session.last_hidden[:,0] if self.session.last_hidden is not None else goal_token[:,0]*0
                if self.vision_backend in ('hit_precision','hit_learned'):
                    previous=[max((j for j in eligible if j<i),default=i) for i in unique]
                    packet=self.vision(images[unique],goal,state.cursor_uv,context,state.cursor_visible,previous_images=images[previous])
                else:packet=self.vision(images[unique],goal,state.cursor_uv,context,state.cursor_visible)
            elif self.frame_stack>1:
                clip=images[temporal_indices].permute(1,0,2,3).unsqueeze(0)
                packet,self._vision_state=self.vision.encode_stream_step(clip,self._vision_state,frame_id=at_ms,
                    use_cuda_graph=None if active else False)
                self._last_clip=clip_key
            else:packet=self.vision(images[unique])
            tokens=self.vision_adapter.project_vision(packet).reshape(1,-1,self.lm.cfg.center.dim)
        else:tokens=self.fusion.modal_idle['vision'].view(1,1,-1)
        valid=eligible
        if valid and self.vision_backend=='hit':
            pixels=F.adaptive_avg_pool2d(images[valid[-1]:valid[-1]+1],(8,8)).flatten(2).transpose(1,2)
            grid=torch.linspace(-1,1,8,device=device);yy,xx=torch.meshgrid(grid,grid,indexing='ij')
            xy=torch.stack([xx.flatten(),yy.flatten()],-1).unsqueeze(0)
            keys=torch.tanh(self.spatial_keys(torch.cat([pixels,xy],-1)))
            context=self.session.last_hidden[:,0] if self.session.last_hidden is not None else goal_token[:,0]*0
            query=self.spatial_query(torch.cat([context,goal],-1)).unsqueeze(1)
            attention=torch.softmax((query.float()@keys.float().transpose(1,2))/8,-1).to(keys.dtype)
            spatial=self.spatial_projection(attention@keys)
            tokens=torch.cat([tokens,spatial],1)
        tokens=tokens+goal_token
        timing['vision']+=(self._clock()-mark)*1000
        mark=self._clock()
        if self.mem_placement=='pre_center':tokens=self.memory.read(tokens,self.mem_state)
        timing['memory']+=(self._clock()-mark)*1000
        mark=self._clock()
        action_token=self.action.central_adapter.project(self.action.state_encoder([state]))
        streams = {'vision': tokens, 'action': action_token}
        audio = self._audio_tokens(sample, device)
        if audio is not None:
            streams['audio'] = audio
        self.session.consume_aligned_slot(streams,self.session.stamp(at_ms,source='window'),
                                          idle_modalities=('audio',) if audio is None else ())
        self.session.consume_action(state,self.session.stamp(at_ms,source='snapshot'))
        hidden=self.session.action_readout()+goal_token
        timing['center']+=(self._clock()-mark)*1000
        mark=self._clock()
        if self.mem_placement=='post_center':hidden=self.read_write_memory(hidden)
        else:self.mem_state=self.memory.write(hidden,self.mem_state)
        timing['memory']+=(self._clock()-mark)*1000
        timing['total']=(self._clock()-started)*1000;self.last_timings=timing
        return hidden,state

    def read_write_memory(self,base_hidden):
        """Post-center causal residual. Shared by live inference and cached TBPTT.

        The current base writes only NEXT tick's state; it never writes its own
        residual back into the frozen center or the next memory update.
        """
        hidden=self.memory.read(base_hidden,self.mem_state)
        self.mem_state=self.memory.write(base_hidden,self.mem_state)
        return hidden

    def loss(self,sample,*,score_only=False):
        if self.action_format=='action-v2':
            from ..core.action_v2 import MotionSpec as RecordMotionSpec
            observed_motion=sample.get('motion')
            if not isinstance(observed_motion,(RecordMotionSpec,HMotionSpec)) or HMotionSpec(**vars(observed_motion))!=self.motion:raise ValueError('sample/policy MotionSpec mismatch')
            caps=sample.get('training_capabilities')
            if not isinstance(caps,tuple) or len(caps)!=112 or any(type(v) is not bool for v in caps):raise ValueError('v2 training requires112 explicit independent deployment capability booleans')
        hidden,state=self.features(sample)
        device=hidden.device
        steps=sample['target_steps']
        mask=torch.tensor(sample['action_loss_mask'][None],device=device,dtype=torch.bool)
        if score_only and self.action_format == 'action-v1' and 'talk_target_ids' not in sample:
            from ..core.codec import ActionStep

            # The immutable v1 codec labels have already checked all target
            # ranges, including padding. The native head checks the mask.
            if len(steps) == self.action.cfg.horizon and all(type(step) is ActionStep for step in steps):
                return self.action(hidden, [state], mask)
        targets=dict(dx=torch.tensor([[s.dx for s in steps]],device=device),dy=torch.tensor([[s.dy for s in steps]],device=device),
            channels=torch.tensor([[s.commands for s in steps]],device=device),wheel=torch.tensor([[s.wheel_y for s in steps]],device=device),
            text=torch.tensor([[int(s.text is not None) for s in steps]],device=device))
        if self.action_format=='action-v2':
            if 'channel_label_mask' not in sample:raise ValueError('v2 training requires observed channel_label_mask')
            targets['channel_label_mask']=torch.as_tensor(sample['channel_label_mask'],device=device,dtype=torch.bool).unsqueeze(0)
            targets['training_capabilities']=torch.tensor(caps,device=device,dtype=torch.bool).view(1,1,112).expand(1,len(steps),112)
        result=self.action.compute_action_losses(hidden,[state],targets,valid_steps=mask)
        result['central_hidden']=hidden
        if self.architecture=='unified_haru':
            result['action_loss']=result['loss']
            if 'talk_target_ids' in sample:
                targets=torch.as_tensor(sample['talk_target_ids'],device=device,dtype=torch.long).reshape(1,-1)
                # Empty pending opportunities must not teach immediate stop.
                # Genuine bytes/other explicit labels retain their normal loss
                # (and invalid IDs still reach the existing target validator).
                labeled=(targets!=-100)&(targets!=256)&(targets!=257)
                if not sample.get('speech_fill_pending',False) or bool(labeled.any()):
                    prompt=torch.as_tensor(sample['talk_prompt_ids'],device=device,dtype=torch.long).reshape(1,-1) if 'talk_prompt_ids' in sample else torch.cat((targets.new_full((1,1),256),targets[:,:-1]),dim=1)
                    talk=self.lm.readout_shared_text(hidden,prompt,target_ids=targets,text_adapter=self.vision_adapter.adapt_text,use_cuda_graph=False)
                    result['talk_loss']=talk['loss'];result['loss']=result['loss']+talk['loss']
        return result

    @torch.no_grad()
    def predict_chunk(self,sample,*,commit_prefix=None,generate_talk=None,talk_prompt_ids=None,max_talk_bytes=None):
        enabled=self.generate_talk if generate_talk is None else generate_talk
        if type(enabled) is not bool or (enabled and self.architecture!='unified_haru'):raise ValueError('shared talk requires unified_haru and bool toggle')
        k=self.action.cfg.horizon if commit_prefix is None else commit_prefix
        if type(k) is not int or not 1<=k<=self.action.cfg.horizon:raise ValueError('commit_prefix must be within the action horizon')
        hidden,state=self.features(sample)
        mark=self._clock()
        chunk=self.action.generate_action_chunk(hidden,[state],commit_prefix=k,
            first_step_only=k==1 and self.session.accel_active,use_cuda_graph=None if self.session.accel_active else False,
            **({'bindings':[{'motion':self.motion}]} if self.action_format=='action-v2' else {}))['chunks'][0]
        # Native decoding can return the full horizon even for a shorter prefix.
        chunk=replace(chunk,steps=chunk.steps[:k],profile=sample['state'].profile)
        elapsed=(self._clock()-mark)*1000;self.last_timings['action']=elapsed;self.last_timings['total']+=elapsed
        self.last_talk=None
        if enabled:
            mark=self._clock()
            self.last_talk=self.readout_talk(sample,talk_prompt_ids=talk_prompt_ids,max_talk_bytes=max_talk_bytes)
            self.last_timings['talk']=(self._clock()-mark)*1000;self.last_timings['total']+=self.last_timings['talk']
        return chunk

    def readout_talk(self,sample,*,talk_prompt_ids=None,max_talk_bytes=None):
        """AR readout of the latest owned tick; never recompute/advance the center."""
        if self.architecture!='unified_haru' or self._last_shared_hidden is None:raise ValueError('shared talk requires a completed unified tick')
        prompt=talk_prompt_ids if talk_prompt_ids is not None else sample.get('talk_prompt_ids',[256]+list(sample.get('goal_text','').encode('utf8')))
        prompt=torch.as_tensor(prompt,device=self._last_shared_hidden.device,dtype=torch.long)
        if prompt.ndim==1:prompt=prompt.unsqueeze(0)
        return self.lm.readout_shared_text(self._last_shared_hidden,prompt,max_new_tokens=self.max_talk_bytes if max_talk_bytes is None else max_talk_bytes,text_adapter=self.vision_adapter.adapt_text,use_cuda_graph=None if self.session.accel_active else False)

    def predict_parallel(self,sample,**kwargs):
        chunk=self.predict_chunk(sample,**kwargs)
        return dict(action=chunk,talk=self.last_talk)

    @torch.no_grad()
    def predict(self,sample):
        return self.predict_chunk(sample,commit_prefix=1).steps[0]

    def _policy_state_dict(self):
        return {key:value for key,value in self.state_dict().items() if not key.startswith(self._frozen_lm_prefix)}

    def learned_state_dict(self):
        return {key:value.detach().cpu() for key,value in self._policy_state_dict().items()}

    def bind_deployment_contract(self,value):
        from ..core.deployment import DeploymentContract
        recipe=value if isinstance(value,DeploymentContract) else DeploymentContract.from_dict(value)
        if self.action_format!=recipe.action_format or self.input_profile!=recipe.action_profile or asdict(self.motion)!=asdict(recipe.motion) or tuple(self.frame_size or ())!=recipe.frame_size or self.frame_stack!=4:raise ValueError('policy/deployment format/profile/motion/spatial mismatch')
        if self.deployment_contract!=recipe:self.artifact_verified=False
        self.deployment_contract=recipe

    def checkpoint_metadata(self,training_capabilities):
        from ..core.action_registry import CHANNEL_TABLE_ID,CHANNEL_TABLE_HASH
        if not isinstance(training_capabilities,(tuple,list)) or len(training_capabilities)!=112 or any(type(v) is not bool for v in training_capabilities):raise ValueError('v2 checkpoint requires declared training capabilities')
        if self.deployment_contract is not None and tuple(training_capabilities)!=self.deployment_contract.capability_limits:raise ValueError('training capabilities must equal deployment capability limits')
        return json.loads(json.dumps(dict(action_format='action-v2',action_profile=self.input_profile,motion=asdict(self.motion),
            channel_table_id=CHANNEL_TABLE_ID,channel_table_hash=CHANNEL_TABLE_HASH,architecture=self.architecture,state_recipe=self.state_recipe,
            action_config=asdict(self.action.cfg),vision_config=asdict(self.vision.cfg),frame_stack=self.frame_stack,
            deployment_contract=self.deployment_contract.to_dict() if self.deployment_contract else None,successful_updates=self.successful_updates,
            training_capabilities=list(training_capabilities),ownership_assumption='unknown-conservative-false')))

    def checkpoint_payload(self,learned=None):
        learned=self.learned_state_dict() if learned is None else learned
        if self.action_format=='action-v1':return learned
        return dict(format='legamer-policy-v2',metadata=self.checkpoint_metadata(self.training_capabilities),learned=learned)

    def unpack_policy_checkpoint(self,payload):
        if self.action_format=='action-v1':
            if not isinstance(payload,dict) or payload.get('format')=='legamer-policy-v2':raise ValueError('v1 policy requires a v1 raw learned mapping')
            return payload
        if not isinstance(payload,dict) or set(payload)!= {'format','metadata','learned'} or payload['format']!='legamer-policy-v2':raise ValueError('v2 policy checkpoint envelope required')
        metadata=payload['metadata']
        if not isinstance(metadata,dict):raise ValueError('v2 checkpoint metadata required')
        expected=self.checkpoint_metadata(metadata.get('training_capabilities'))
        if 'frozen_lm_sha256' in metadata:
            actual=getattr(self,'frozen_lm_sha256',None)
            if actual is None or metadata['frozen_lm_sha256']!=actual:
                raise ValueError('Platon frozen LM SHA-256 mismatch')
            expected['frozen_lm_sha256']=actual
        else:
            # Old learned weights can be opened offline without claiming
            # that their missing training provenance was verified.
            expected.pop('frozen_lm_sha256',None)
        if getattr(self,'model_variant',None)=='action-v3':
            # Old v3 snapshots predate range metadata; accept only the old exact
            # layout/range. New snapshots must pin both fields.
            saved_cfg=metadata.get('action_config',{})
            if 'motion_axis_range' not in saved_cfg and 'anchor_layout' not in saved_cfg and self.action.cfg.motion_axis_range==(256.,256.) and self.action.cfg.anchor_layout=='uniform9':
                expected['action_config'].pop('motion_axis_range')
                expected['action_config'].pop('anchor_layout')
        if 'state_recipe' not in metadata:expected.pop('state_recipe')
        elif metadata['state_recipe'] in ('legacy-zero-v0','confirmed-prior-step-v1'):expected['state_recipe']=metadata['state_recipe']
        elif metadata['state_recipe']!=expected['state_recipe']:raise ValueError('unknown state conditioning recipe')
        legacy='deployment_contract' not in metadata
        if legacy:
            if self.deployment_contract is not None:raise ValueError('legacy v2 recipe unverified; explicit migration/retraining required')
            expected.pop('deployment_contract');expected.pop('successful_updates')
        else:
            updates=metadata.get('successful_updates')
            if type(updates) is not int or updates<0:raise ValueError('invalid successful update count')
            expected['successful_updates']=updates
        if metadata!=expected:raise ValueError('v2 checkpoint profile/MotionSpec/registry/config/deployment mismatch')
        if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):raise ValueError('load v2 policy outside autocast before prewarm')
        return payload['learned']

    def _load_policy_tensors(self, learned, *, mismatch='policy checkpoint key/shape/dtype/nonfinite mismatch'):
        expected = self._policy_state_dict()
        if not isinstance(learned, dict) or learned.keys() != expected.keys():
            raise ValueError(mismatch)
        strict_dtype = self.action_format == 'action-v2'
        for key, value in learned.items():
            target = expected[key]
            if (not torch.is_tensor(value) or value.shape != target.shape
                    or (strict_dtype and value.dtype != target.dtype) or not torch.isfinite(value).all()):
                raise ValueError(mismatch)
        # Validate the complete policy before loading it. The frozen LM lives in a separate checkpoint.
        self.load_state_dict(learned, strict=False)

    def load_policy_checkpoint(self,payload):
        self._load_policy_tensors(self.unpack_policy_checkpoint(payload))
        if self.action_format=='action-v2':
            meta=payload['metadata']
            self.training_capabilities=tuple(meta['training_capabilities'])
            self.state_recipe=meta.get('state_recipe','legacy-zero-v0')
            self.successful_updates=meta.get('successful_updates',0)
            self.artifact_verified=self.deployment_contract is not None and self.successful_updates>0 and self.state_recipe=='confirmed-prior-step-v1'
        self.invalidate_policy_runtime()

    def invalidate_policy_runtime(self):
        for module in (self.vision,self.action,self.lm,self.session):
            clear=getattr(module,'clear_cuda_graphs',None)
            if clear is not None:clear()
        self.reset_memory('discontinuity')

# Public descriptive alias; HNetBCPolicy remains the existing import contract.
HNetPolicyAdapter=HNetBCPolicy

class UniversalVisionPriors(nn.Module):
    """Generic learnable RGB/CoordConv/Sobel/contrast/temporal residual basis.

    Contains no object labels, palette, layout constants or game rules.
    Initial RGB identity plus a small, bounded analytic residual.
    """
    def __init__(self):
        super().__init__()
        self._coordinate_cache = None
        self.sobel=nn.Conv2d(1,2,3,padding=0,bias=False)
        self.project=nn.Conv2d(13,3,1,bias=False)
        with torch.no_grad():
            edge=torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8
            self.sobel.weight.copy_(torch.stack([edge,edge.T])[:,None])
            self.project.weight.zero_()
            self.project.weight[:,:3,0,0].copy_(torch.eye(3))
            self.project.weight[:,3:5,0,0].fill_(.025)
            self.project.weight[:,5:7,0,0].fill_(.025)
            self.project.weight[:,7:10,0,0].copy_(torch.eye(3)*.05)
            self.project.weight[:,10:13,0,0].copy_(torch.eye(3)*.05)

    def _apply(self, fn, recurse=True):
        self._coordinate_cache = None
        return super()._apply(fn, recurse=recurse)

    def _coordinates(self, current):
        height, width = current.shape[-2:]
        key = (height, width, current.device, current.dtype)
        # Captured operations own their grid independently of the eager cache.
        capturing = current.is_cuda and torch.cuda.is_current_stream_capturing()
        cached = self._coordinate_cache
        if not capturing and cached is not None and cached[0] == key:
            return cached[1]

        # Build an ordinary tensor even when the first call is inference-only.
        with torch.inference_mode(False):
            y = torch.linspace(-1, 1, height, device=current.device, dtype=current.dtype)
            x = torch.linspace(-1, 1, width, device=current.device, dtype=current.dtype)
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            coords = torch.stack((xx, yy))[None]
        if not capturing:
            self._coordinate_cache = (key, coords)
        return coords

    def forward(self,current,previous):
        if current.shape!=previous.shape or current.ndim!=4 or current.shape[1]!=3:
            raise ValueError('expected matching [B,3,H,W] frames')
        coords = self._coordinates(current).expand(current.shape[0], -1, -1, -1)
        edge=self.sobel(F.pad(current.mean(1,keepdim=True),(1,1,1,1),mode='replicate'))
        contrast=current-F.avg_pool2d(F.pad(current,(1,1,1,1),mode='replicate'),3,stride=1)
        return self.project(torch.cat([current,coords,edge,contrast,current-previous],dim=1))


class VisionBacklogProbe(nn.Module):
    """Opt-in benchmark wrapper; the production BC policy is not changed.

    Each frame shares one VisionHiT encoder. Global and source-native ROI tokens
    carry source-pixel coordinates and time. Query includes only public task,
    reference appearance (localization only), and available attention point.
    """
    def __init__(self,*,patch=32,slots=2,priors=False,roi=False,dims=(64,96,1024)):
        super().__init__()
        self.roi=roi;self.priors=UniversalVisionPriors() if priors else None
        self.encoder=VisionHiTEncoder(VisionHiTConfig(patch_size=patch,num_slots=slots,
            d_lv1=dims[0],d_lv2=dims[1],d_lv3=dims[2],heads_lv1=4,heads_lv2=4,
            heads_lv3=16 if dims[2]>=64 else 4,window_size=2,ffn_mult=2.))
        d=dims[2]
        self.query=nn.Linear(15,d)
        self.position=nn.Linear(4,d)
        self.read=nn.MultiheadAttention(d,4,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.GELU(),nn.Linear(128,21))

    def features(self,global_frames,roi_frames,boxes):
        b,t,c,h,w=global_frames.shape
        if t!=2:raise ValueError('probe requires previous and current frames')
        views=[(global_frames,None)]
        if self.roi:views.append((roi_frames,boxes))
        outputs=[]
        for frames,crop in views:
            if self.priors is not None:
                frames=torch.stack([self.priors(frames[:,0],frames[:,0]),
                                    self.priors(frames[:,1],frames[:,0])],dim=1)
            packet=self.encoder(frames.flatten(0,1))
            n=packet.tokens.shape[1]
            coords=packet.slot_coords.reshape(b,2,n,2).float()
            if crop is None:
                # Native coordinates are edge fractions, whereas labels use
                # endpoint UV on the 512 source pixels: center=u*512-.5.
                coords=(coords*512-.5)/511
            else:
                coords=(crop[:,:2,None].transpose(1,2)[:,None]+
                        coords*crop[:,2:,None].transpose(1,2)[:,None]-.5)/511
            time_id=torch.arange(2,device=frames.device,dtype=torch.float32).view(1,2,1,1).expand(b,2,n,1)
            scale=torch.full_like(time_id,float(1 if crop is None else .5))
            metadata=torch.cat([coords,time_id,scale],dim=-1).to(packet.tokens.dtype)
            outputs.append(packet.tokens.reshape(b,2*n,-1)+self.position(metadata.flatten(1,2)))
        return torch.cat(outputs,dim=1)

    def forward(self,global_frames,roi_frames,boxes,query):
        tokens=self.features(global_frames,roi_frames,boxes)
        q=self.query(query).unsqueeze(1)
        read,_=self.read(q,tokens,tokens,need_weights=False)
        return self.head((read+q).squeeze(1))

class SpatialVisionReadout(nn.Module):
    """Content-preserving global/local grid readout, public query only.

    Centered keys expose spatial contrast; pooled values retain absolute content
    (brightness remains visible). Shared attention avoids fixed-location weights.
    Hidden normalization + LeakyReLU avoids the measured all-negative GELU trap.
    No fixed query-token residual or task/category-specific geometric logic.
    """
    def __init__(self,channels,width=64):
        super().__init__()
        self.pair=nn.Conv2d(channels*3,width,1)
        self.query=nn.Sequential(nn.Linear(15,64),nn.LeakyReLU(.1))
        self.key=nn.Conv2d(width,width,1)
        self.appearance=nn.Linear(64,width)
        self.focus=nn.Linear(64,1)
        nn.init.zeros_(self.focus.weight);nn.init.constant_(self.focus.bias,2.)
        self.head=nn.Sequential(nn.Linear(4*width+64,1024),nn.LayerNorm(1024),nn.LeakyReLU(.1),
                                nn.Linear(1024,512),nn.LayerNorm(512),nn.LeakyReLU(.1),nn.Linear(512,19))

    def compress(self,features,query,coords,cursor):
        b,t,c,h,w=features.shape
        paired=self.pair(torch.cat([features[:,1],features[:,0],features[:,1]-features[:,0]],dim=1))
        paired=F.leaky_relu(paired,.1)
        mean=paired.mean((-2,-1),keepdim=True)
        centered=paired-mean
        centered=centered/centered.float().square().mean((1,2,3),keepdim=True).add(.01).sqrt().to(centered.dtype)
        keys=self.key(centered).flatten(2).transpose(1,2)
        scores=(keys.float()*self.appearance(query).float()[:,None]).sum(-1)/(keys.shape[-1]**.5)
        distance=(coords-cursor[:,None]).square().sum(-1)
        scores=scores-F.softplus(self.focus(query).float())*distance*8
        attention=scores.softmax(-1)
        values=paired.flatten(2).transpose(1,2)
        pooled=(attention[:,:,None].to(values.dtype)*values).sum(1)
        maxima=values.amax(1)
        return torch.cat([pooled,maxima],dim=1),centered.flatten(2).transpose(1,2),scores,attention

    def forward(self,global_features,local_features,query,global_coords,local_coords):
        q=self.query(query)
        a,slots,scores,attn=self.compress(global_features,q,global_coords,query[:,-2:])
        b,_,_,_=self.compress(local_features,q,local_coords,query[:,-2:])
        xy=(attn[:,:,None]*global_coords).sum(1).clamp(1e-5,1-1e-5)
        return torch.cat([torch.logit(xy),self.head(torch.cat([a,b,q],dim=1))],dim=-1),slots,scores,global_coords


class OverlappingVisionPatchEmbed(nn.Module):
    """Overlapping RGB stem returning the native HiT patch-token contract."""
    def __init__(self):
        super().__init__()
        self.proj=nn.Conv2d(3,32,3,stride=2,padding=1)
        self.rest=nn.Sequential(nn.GroupNorm(8,32),nn.LeakyReLU(.1),
            nn.Conv2d(32,64,3,stride=2,padding=1),nn.GroupNorm(8,64),nn.LeakyReLU(.1),
            nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.LeakyReLU(.1))

    def forward(self,images):
        x=self.rest(self.proj(images));h,w=x.shape[-2:]
        return x.flatten(2).transpose(1,2),(1,h,w)


class AwakeSpatialHiT(nn.Module):
    """Native HiT patch/window hierarchy, retained spatial cells before slots.

    Adapter-only architecture variant, not a claim of weight/checkpoint parity
    with the 19.5M Step7 probe. Overlapping stride4 stem retains small glyphs.
    """
    def __init__(self):
        super().__init__()
        from hnets.vision_hit import WindowVisionStage
        self.patch_embed=OverlappingVisionPatchEmbed()
        self.lv1_stage=WindowVisionStage(64,4,window_size=2,ffn_mult=2.)
        self.down=nn.Linear(64,96,bias=False)
        self.lv2_stage=WindowVisionStage(96,4,window_size=2,ffn_mult=2.)
        self.channels=160
        # Stem centers 0+4*j; fixed2x2 pooling centers 2+8*j.
        self.pixel_stride=8;self.pixel_offset=2

    def forward(self,images):
        x,(_,h,w)=self.patch_embed(images);b=x.shape[0]
        # Content hierarchy stays translation-shared; exact coordinates enter
        # once, at the spatial readout, rather than dominating visual values.
        x=self.lv1_stage(x,(h,w))
        pooled=x.reshape(b,h//2,2,w//2,2,64).mean((2,4)).reshape(b,(h//2)*(w//2),64)
        y=self.down(pooled)
        y=self.lv2_stage(y,(h//2,w//2))
        return torch.cat([pooled,y],dim=-1).transpose(1,2).reshape(b,160,h//2,w//2)


class AwakeVisionProbe(nn.Module):
    """Universal Conv control or spatial HiT with the same public observations.

    A 128px local crop is sampled from the SAME global256 frame, not source512.
    All tasks use the same crop/readout path. No labels, masks or hidden target
    coordinates enter forward. Output21 keeps the Step7 supervised contract.
    """
    def __init__(self,kind='conv',*,priors=False):
        super().__init__()
        if kind not in ('conv','hit'):raise ValueError('kind must be conv or hit')
        self.kind=kind;self.priors=UniversalVisionPriors() if priors else None
        if kind=='conv':
            blocks=[];inc=3
            for width,stride in ((32,2),(64,2),(96,2),(128,1)):
                blocks.extend([nn.Conv2d(inc,width,3,stride=stride,padding=1),nn.GroupNorm(8,width),nn.LeakyReLU(.1)])
                inc=width
            self.encoder=nn.Sequential(*blocks);channels=128
            self.encoder.pixel_stride=8;self.encoder.pixel_offset=0
        else:
            self.encoder=AwakeSpatialHiT();channels=self.encoder.channels
        self.readout=SpatialVisionReadout(channels)

    @staticmethod
    def local_crop(frames,cursor,size=128):
        b,t,c,h,w=frames.shape
        yy,xx=torch.meshgrid(torch.linspace(-(size-1)/(h-1),(size-1)/(h-1),size,device=frames.device),
                             torch.linspace(-(size-1)/(w-1),(size-1)/(w-1),size,device=frames.device),indexing='ij')
        grid=torch.stack([xx,yy],-1)[None]+(cursor.float()*2-1)[:,None,None,:]
        grid=grid[:,None].expand(-1,t,-1,-1,-1).reshape(b*t,size,size,2)
        return F.grid_sample(frames.flatten(0,1),grid.to(frames.dtype),mode='bilinear',padding_mode='border',align_corners=True).reshape(b,t,c,size,size)

    def encode_images(self,images,query):
        return self.encoder(images)

    def forward_details(self,frames,roi,boxes,query):
        if frames.ndim!=5 or frames.shape[1:3]!=(2,3) or frames.shape[-2:]!=(256,256):
            raise ValueError('expected previous/current global256 RGB, [B,2,3,256,256]')
        if self.priors is not None:
            frames=torch.stack([self.priors(frames[:,0],frames[:,0]),self.priors(frames[:,1],frames[:,0])],1)
        local=self.local_crop(frames,query[:,-2:]);b,t=frames.shape[:2]
        q_frames=query.repeat_interleave(t,dim=0)
        a=self.encode_images(frames.flatten(0,1),q_frames);c=self.encode_images(local.flatten(0,1),q_frames)
        def coordinates(feature,is_local):
            h,w=feature.shape[-2:];stride=self.encoder.pixel_stride;offset=self.encoder.pixel_offset
            yy,xx=torch.meshgrid(torch.arange(h,device=frames.device)*stride+offset,
                                 torch.arange(w,device=frames.device)*stride+offset,indexing='ij')
            pixels=torch.stack([xx,yy],-1).float().reshape(1,h*w,2)
            if is_local:return (query[:,-2:,None].transpose(1,2)+(pixels-63.5)*2/511).clamp(0,1)
            return ((pixels*2+.5)/511).expand(b,-1,-1)
        return self.readout(a.reshape(b,t,*a.shape[1:]),c.reshape(b,t,*c.shape[1:]),query,coordinates(a,False),coordinates(c,True))

    def forward_with_slots(self,*args):return self.forward_details(*args)[:2]

    def forward(self,*args):return self.forward_with_slots(*args)[0]


def spatial_flip_batch(frames, query, labels, horizontal, vertical):
    """Train-only symmetry; no OCR flips, no in-place changes to cohort data.

    UV denotes source endpoint coordinates, so reflection is exactly 1-UV.
    Both temporal frames share the transform. Class semantics are unchanged.
    Only global frames are consumed by PrecisionVisionProbe; no source ROI.
    """
    allowed=labels['task']!=1
    horizontal=horizontal.to(device=frames.device,dtype=torch.bool)&allowed
    vertical=vertical.to(device=frames.device,dtype=torch.bool)&allowed
    frames=torch.where(horizontal[:,None,None,None,None],frames.flip(-1),frames)
    frames=torch.where(vertical[:,None,None,None,None],frames.flip(-2),frames)
    query=query.clone();result={k:v.clone() for k,v in labels.items()}
    for axis,mask in enumerate((horizontal,vertical)):
        query[:,-2+axis]=torch.where(mask,1-query[:,-2+axis],query[:,-2+axis])
        result['xy'][:,axis]=torch.where(mask,1-result['xy'][:,axis],result['xy'][:,axis])
    return frames,query,result


class QueryFiLM(nn.Module):
    """Small bounded modulation, public task/reference/cursor query only."""
    def __init__(self,channels):
        super().__init__();self.affine=nn.Linear(15,channels*2)
        nn.init.normal_(self.affine.weight,std=.01);nn.init.zeros_(self.affine.bias)

    def forward(self,features,query):
        gamma,beta=self.affine(query).chunk(2,-1)
        return features*(1+.1*gamma.tanh()[:,:,None,None])+.1*beta.tanh()[:,:,None,None]


class PeakSpatialReadout(SpatialVisionReadout):
    """One winning spatial cell plus bounded sub-cell regression.

    Discrete peak selection cannot average disconnected objects. Training uses
    heatmap KL for cell selection and supervised nearest-cell offset regression.
    The offset head is shared over the grid, never given a target in forward.
    """
    def __init__(self,channels,width=64):
        super().__init__(channels,width)
        self.offset=nn.Conv2d(width,2,3,padding=1)
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)

    @staticmethod
    def peak_coordinates(scores,coords,offsets,cell_step):
        index=scores.argmax(-1)
        batch=torch.arange(scores.shape[0],device=scores.device)
        return (coords[batch,index]+offsets[batch,index]*cell_step).clamp(1e-5,1-1e-5)

    def forward(self,global_features,local_features,query,global_coords,local_coords):
        q=self.query(query)
        a,slots,scores,_=self.compress(global_features,q,global_coords,query[:,-2:])
        b,_,_,_=self.compress(local_features,q,local_coords,query[:,-2:])
        h,w=global_features.shape[-2:]
        offsets=self.offset(slots.transpose(1,2).reshape(-1,slots.shape[-1],h,w)).float().tanh().flatten(2).transpose(1,2)
        # Regular physical grid in source UV; derive spacing, not image size.
        step=torch.stack([global_coords[:,1,0]-global_coords[:,0,0],global_coords[:,w,1]-global_coords[:,0,1]],-1)
        xy=self.peak_coordinates(scores,global_coords,offsets,step)
        out=torch.cat([torch.logit(xy),self.head(torch.cat([a,b,q],-1))],-1)
        return out,slots,scores,global_coords,offsets,step


class PrecisionVisionProbe(AwakeVisionProbe):
    """From-scratch opt-in precision recipe; original Step7B stays selectable.

    Query FiLM acts inside the first spatial stage. Labels are loss-only. Uses
    the same global256 + sampled128 inputs as Step7B, not the source512 ROI.
    forward_details exposes offsets only for the training loss; forward keeps21.
    """
    def __init__(self,kind='conv',*,priors=False):
        super().__init__(kind,priors=priors)
        self.film=QueryFiLM(32 if kind=='conv' else 64)
        self.readout=PeakSpatialReadout(128 if kind=='conv' else 160)

    def encode_images(self,images,query):
        if self.kind=='conv':
            x=self.film(self.encoder[:3](images),query)
            return self.encoder[3:](x)
        enc=self.encoder
        x,(_,h,w)=enc.patch_embed(images);b=x.shape[0]
        x=self.film(x.transpose(1,2).reshape(b,64,h,w),query).flatten(2).transpose(1,2)
        x=enc.lv1_stage(x,(h,w))
        pooled=x.reshape(b,h//2,2,w//2,2,64).mean((2,4)).reshape(b,-1,64)
        y=enc.lv2_stage(enc.down(pooled),(h//2,w//2))
        return torch.cat([pooled,y],-1).transpose(1,2).reshape(b,160,h//2,w//2)

    @staticmethod
    def local_crop(frames,cursor,size=128):
        b,t,c,h,w=frames.shape
        yy,xx=torch.meshgrid(torch.arange(size,device=frames.device),torch.arange(size,device=frames.device),indexing='ij')
        delta=torch.stack([xx,yy],-1).float()-(size-1)/2
        # Source512 center x maps to decoded256 (x-.5)/2. align_corners=True.
        center=(cursor.float()*511-.5)/2
        grid=(center[:,None,None,:]+delta[None])*2/(w-1)-1
        grid=grid[:,None].expand(-1,t,-1,-1,-1).reshape(b*t,size,size,2)
        return F.grid_sample(frames.flatten(0,1),grid.to(frames.dtype),mode='bilinear',padding_mode='border',align_corners=True).reshape(b,t,c,size,size)


class ConvVisionBridge(nn.Module):
    """Own L1 Conv, goal-FiLM, four bounded central tokens per frame.

    Inputs are public RGB/goal embedding/cursor and previous central context.
    No color-name parser, bounding boxes, target IDs or task labels. The sampled
    peak is complemented by a differentiable attention token, preserving action
    gradients into heatmap selection. Projection is a genuine VisionPacket;
    existing CentralPrefixAdapter and session clocks own central dispatch.
    """
    tokens_per_frame=4
    _spatial_grid = None
    def __init__(self,dim):
        super().__init__()
        self.encoder=AwakeVisionProbe('conv').encoder
        self.query=nn.Linear(64,15);self.context_query=nn.Linear(dim,15,bias=False)
        self.film=QueryFiLM(32)
        self.key=nn.Conv2d(128,64,1);self.appearance=nn.Linear(15,64)
        self.offset=nn.Conv2d(128,2,3,padding=1)
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
        self.project=nn.Sequential(nn.Linear(133,dim),nn.LayerNorm(dim))
        self.role=nn.Parameter(torch.randn(4,dim)*.01)

    def _apply(self, fn, recurse=True):
        self._spatial_grid = None
        return super()._apply(fn, recurse=recurse)

    def _geometry(self, image_hw, feature_hw, device):
        height, width = image_hw
        h, w = feature_hw
        stride = getattr(self, 'spatial_stride', 8)
        offset = getattr(self, 'spatial_offset', 0)
        key = (image_hw, feature_hw, device, torch.get_default_dtype(), stride, offset)
        cacheable = h*w <= 32_768 and not torch.compiler.is_compiling()
        if cacheable and device.type == 'cuda':
            with torch.cuda.device(device):
                # Keep graph warmup/capture and eager work on other streams independent.
                cacheable = (torch.cuda.current_stream() == torch.cuda.default_stream()
                             and not torch.cuda.is_current_stream_capturing())
        cached = self._spatial_grid
        if cacheable and cached is not None and cached[0] == key:
            coords, spacing = cached[1]
            return coords.clone(), spacing.clone()

        # Geometry is used by autograd even when its first caller is inference-only.
        with torch.inference_mode(False):
            y = (torch.arange(h, device=device)*stride + offset)/(height-1)
            x = (torch.arange(w, device=device)*stride + offset)/(width-1)
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            coords = torch.stack((xx, yy), -1).float().clamp(0, 1).reshape(1, h*w, 2)
            spacing = torch.tensor([stride/(width-1), stride/(height-1)], device=device)
        if cacheable:
            self._spatial_grid = key, (coords, spacing)
            # forward_details also exposes geometry to training/diagnostic callers.
            return coords.clone(), spacing.clone()
        return coords, spacing

    def encode_images(self,images,query):
        return self.encoder[3:](self.film(self.encoder[:3](images),query))

    def forward(self,images,goal,cursor,context,cursor_visible=True):
        return self.forward_details(images,goal,cursor,context,cursor_visible)[0]

    def forward_details(self,images,goal,cursor,context,cursor_visible=True):
        """Same inference packet plus logits/geometry for explicit training."""
        n=images.shape[0]
        q=self.query(F.layer_norm(goal.float(),(64,)))+.1*self.context_query(F.layer_norm(context.float(),(context.shape[-1],)))
        q=q.expand(n,-1)
        x=self.encode_images(images,q)
        _,c,h,w=x.shape;values=x.flatten(2).transpose(1,2)
        scores=(self.key(x).flatten(2).transpose(1,2).float()*self.appearance(q).float()[:,None]).sum(-1)/8
        weights=scores.softmax(-1)
        coords, spacing = self._geometry(images.shape[-2:], (h,w), x.device)
        coords = coords.expand(n,-1,-1)
        offsets=self.offset(x).float().tanh().flatten(2).transpose(1,2)
        peak=PeakSpatialReadout.peak_coordinates(scores,coords,offsets,spacing)
        index=scores.argmax(-1);batch=torch.arange(n,device=x.device)
        features=torch.stack([values.mean(1),(weights[:,:,None].to(values.dtype)*values).sum(1),values[batch,index],values.amax(1)],1)
        middle=torch.full_like(peak,.5);location=torch.stack([middle,(weights[:,:,None]*coords).sum(1),peak,middle],1)
        cursor=torch.as_tensor(cursor,device=x.device,dtype=torch.float32).view(1,1,2)
        visible=torch.full((n,4,1),float(cursor_visible),device=x.device)
        geometry=torch.cat([location,location-cursor,visible],-1)
        tokens=self.project(torch.cat([features,geometry.to(features.dtype)],-1))+self.role[None]
        uniform=torch.full_like(weights,1/weights.shape[-1]);onehot=F.one_hot(index,h*w).to(weights.dtype)
        attention=torch.stack([uniform,weights,onehot,uniform],1)
        return VisionPacket(tokens,torch.ones(n,4,device=x.device,dtype=torch.bool),location,attention),scores,coords,offsets,spacing


class HiTPrecisionBridge(ConvVisionBridge):
    """Own HiT eye; pool BEFORE window attention to16x16, four output tokens.

    The overlapping stride4 stem is averaged4x4; physical centers become6+16j.
    Native64/96-channel HiT window blocks keep compatible own-eye weights. All
    temporal-prior inputs are preceding eligible observations, never future
    frames or pre-boundary pictures. No external pretrained weights are loaded.
    """
    def __init__(self,dim):
        nn.Module.__init__(self)
        self.priors=UniversalVisionPriors();self.encoder=AwakeSpatialHiT()
        self.query=nn.Linear(64,15);self.context_query=nn.Linear(dim,15,bias=False)
        self.film=QueryFiLM(64);self.key=nn.Conv2d(160,64,1);self.appearance=nn.Linear(15,64)
        self.offset=nn.Conv2d(160,2,3,padding=1)
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
        self.project=nn.Sequential(nn.Linear(165,dim),nn.LayerNorm(dim));self.role=nn.Parameter(torch.randn(4,dim)*.01)
        self.spatial_stride=16;self.spatial_offset=6;self.use_checkpoint=True

    def encode_images(self,images,query):
        tokens,(_,h,w)=self.encoder.patch_embed(images);n=tokens.size(0)
        features=tokens.transpose(1,2).reshape(n,64,h,w)
        features=F.avg_pool2d(features,4,4);h,w=features.shape[-2:]
        features=self.film(features,query);tokens=features.flatten(2).transpose(1,2)
        if self.use_checkpoint and tokens.is_cuda and torch.is_grad_enabled() and tokens.requires_grad:
            first=checkpoint(lambda x:self.encoder.lv1_stage(x,(h,w)),tokens,use_reentrant=False)
            second=checkpoint(lambda x:self.encoder.lv2_stage(x,(h,w)),self.encoder.down(first),use_reentrant=False)
        else:
            first=self.encoder.lv1_stage(tokens,(h,w));second=self.encoder.lv2_stage(self.encoder.down(first),(h,w))
        return torch.cat([first,second],-1).transpose(1,2).reshape(n,160,h,w)

    def forward(self,images,goal,cursor,context,cursor_visible=True,*,previous_images=None):
        return self.forward_details(images,goal,cursor,context,cursor_visible,previous_images=previous_images)[0]

    def forward_details(self,images,goal,cursor,context,cursor_visible=True,*,previous_images=None):
        previous=images if previous_images is None else previous_images
        return super().forward_details(self.priors(images,previous),goal,cursor,context,cursor_visible)


class LearnedReduction(nn.Module):
    """Two learned depthwise+pointwise stride-two stages; no fixed pooling.

    Average/identity initialization permits migration of our trained eye. Both
    spatial filters and channel mixing remain trainable. FP32 reductions avoid
    two intermediate fp16 rounding steps when migrating the old 4x4 average.
    """
    def __init__(self,channels=64):
        super().__init__()
        self.stages=nn.ModuleList()
        for _ in range(2):
            depth=nn.Conv2d(channels,channels,2,stride=2,groups=channels,bias=False)
            mix=nn.Conv2d(channels,channels,1,bias=False)
            nn.init.constant_(depth.weight,.25)
            nn.init.eye_(mix.weight[:,:,0,0])
            self.stages.append(nn.Sequential(depth,mix))

    def forward(self,x,*,return_intermediate=False):
        dtype=x.dtype;middle=None
        with torch.autocast(x.device.type,enabled=False):
            x=x.float()
            for i,stage in enumerate(self.stages):
                x=stage(x)
                if return_intermediate and i==0:middle=x.to(dtype)
        return (x.to(dtype),middle) if return_intermediate else x.to(dtype)


def padded_window(stage,x,grid_hw):
    """Use native HiT weights/valid mask; cropped padding never reaches readout."""
    b,n,d=x.shape;h,w=grid_hw;ws=stage.window_size
    ph=(-h)%ws;pw=(-w)%ws
    if not (ph or pw):return stage(x,grid_hw)
    grid=F.pad(x.reshape(b,h,w,d),(0,0,0,pw,0,ph))
    hp,wp=h+ph,w+pw
    valid=F.pad(torch.ones(b,h,w,device=x.device,dtype=torch.bool),(0,pw,0,ph))
    windows=grid.reshape(b,hp//ws,ws,wp//ws,ws,d).permute(0,1,3,2,4,5).reshape(-1,ws*ws,d)
    mask=valid.reshape(b,hp//ws,ws,wp//ws,ws).permute(0,1,3,2,4).reshape(-1,ws*ws)
    out=stage.block(windows,mask)
    out=out.reshape(b,hp//ws,wp//ws,ws,ws,d).permute(0,1,3,2,4,5).reshape(b,hp,wp,d)
    return out[:,:h,:w].reshape(b,n,d)


class HiTRGBDecoder(nn.Module):
    """Training-only symmetric U-Net; skips are learned stride4/8 features.

    No raw RGB shortcut or inference forward hook. The existing deep decoder
    layers keep their keys; new skip fusers initialize as deep+.1*learned skip.
    """
    def __init__(self):
        super().__init__()
        layers=[];channels=160
        for width in (48,24,12,8):
            layers.extend([nn.Conv2d(channels,width*4,3,padding=1),nn.PixelShuffle(2),nn.LeakyReLU(.1)])
            channels=width
        self.layers=nn.Sequential(*layers,nn.Conv2d(channels,3,3,padding=1))

        self.skip8=nn.Conv2d(64,48,1);self.skip4=nn.Conv2d(64,24,1)
        self.fuse8=nn.Conv2d(96,48,3,padding=1);self.fuse4=nn.Conv2d(48,24,3,padding=1)
        for fuse,width in ((self.fuse8,48),(self.fuse4,24)):
            nn.init.zeros_(fuse.weight);nn.init.zeros_(fuse.bias)
            with torch.no_grad():
                for i in range(width):fuse.weight[i,i,1,1]=1;fuse.weight[i,width+i,1,1]=.1

    def forward(self,x,skips):
        stem,middle=skips
        x=self.layers[:3](x)
        x=F.leaky_relu(self.fuse8(torch.cat([x,self.skip8(middle)],1)),.1)
        x=self.layers[3:6](x)
        if self.training and x.is_cuda and torch.is_grad_enabled():
            # The high-resolution tail is deterministic and retains large activations.
            return checkpoint(self._finish_rgb,x,stem,use_reentrant=False,preserve_rng_state=False)
        return self._finish_rgb(x,stem)

    def _finish_rgb(self,x,stem):
        x=F.leaky_relu(self.fuse4(torch.cat([x,self.skip4(stem)],1)),.1)
        return self.layers[6:](x).sigmoid()


class LearnedHiTPrecisionBridge(HiTPrecisionBridge):
    """Own HiT, learned stride8 multiscale readout; training U-Net skips.

    Our existing own-HiT checkpoint can initialize all shared keys. New reducer
    and RGB decoder are initialized locally. Regular forward/predict never
    calls the decoder. reconstruction_loss is an explicit auxiliary task.
    Window padding is masked inside attention and cropped before readout.
    """
    def __init__(self,dim):
        super().__init__(dim)
        self.reduction=LearnedReduction()
        self.reconstruction_decoder=HiTRGBDecoder()
        self.readout_fusion=nn.Conv2d(224,160,1,bias=False)
        with torch.no_grad():
            self.readout_fusion.weight.zero_()
            self.readout_fusion.weight[:,:160,0,0].copy_(torch.eye(160))
            self.readout_fusion.weight[:,160:].normal_(0,.01)
        self.spatial_stride=8;self.spatial_offset=2

    def encode_images(self,images,query):
        deep,(_,middle)=self.encode_with_skips(images,query,collect_skips=True)
        coarse=F.interpolate(deep,size=middle.shape[-2:],mode='bilinear',align_corners=False)
        fine=self.readout_fusion(torch.cat([coarse,middle],1))
        return fine[...,:((images.shape[-2]+7)//8),:((images.shape[-1]+7)//8)]

    def encode_with_skips(self,images,query,*,collect_skips=False):
        height,width=images.shape[-2:]
        if min(height,width)<16:raise ValueError('HiT frames must be at least16x16')
        # Replicate only the incomplete border cell, never stretch the frame.
        images=F.pad(images,(0,(-width)%16,0,(-height)%16),mode='replicate')
        tokens,(_,h,w)=self.encoder.patch_embed(images);n=tokens.size(0)
        stem=tokens.transpose(1,2).reshape(n,64,h,w)
        if collect_skips:features,middle=self.reduction(stem,return_intermediate=True)
        else:features=self.reduction(stem);middle=None
        h,w=features.shape[-2:]
        tokens=self.film(features,query).flatten(2).transpose(1,2)
        if self.use_checkpoint and tokens.is_cuda and torch.is_grad_enabled() and tokens.requires_grad:
            first=checkpoint(lambda x:padded_window(self.encoder.lv1_stage,x,(h,w)),tokens,use_reentrant=False)
            second=checkpoint(lambda x:padded_window(self.encoder.lv2_stage,x,(h,w)),self.encoder.down(first),use_reentrant=False)
        else:
            first=padded_window(self.encoder.lv1_stage,tokens,(h,w))
            second=padded_window(self.encoder.lv2_stage,self.encoder.down(first),(h,w))
        deep=torch.cat([first,second],-1).transpose(1,2).reshape(n,160,h,w)
        return deep,(stem,middle) if collect_skips else None

    def reconstruction_objective(self, images, query=None, *, weight=.1):
        """Compute the training objective without evaluation diagnostics."""
        return self._reconstruction_result(images, query, weight, diagnostics=False)['loss']

    def reconstruction_loss(self,images,query=None,*,weight=.1):
        """Return the reconstruction objective and evaluation diagnostics.

        RGB input is NCHW in[0,1]. Reconstruction uses learned stride4/8/16
        feature maps, never raw RGB skips. Explicit calls may evaluate held-out reconstruction;
        ordinary eval/predict does not execute this task or its decoder.
        """
        return self._reconstruction_result(images, query, weight, diagnostics=True)

    def _reconstruction_result(self, images, query, weight, *, diagnostics):
        if query is None:query=images.new_zeros(images.size(0),15)
        features,skips=self.encode_with_skips(self.priors(images,images),query,collect_skips=True)
        rgb=self.reconstruction_decoder(features,skips)[...,:images.shape[-2],:images.shape[-1]]
        target=images.float();rgbf=rgb.float()
        if diagnostics:
            weights,detail=self.detail_regions(target)
        else:
            weights,_,_=self._detail_weights(target)
        error=(rgbf-target).abs().mean(1,keepdim=True)
        weighted_l1=(error*weights).sum()/weights.sum()
        weighted_mse=((rgbf-target).square().mean(1,keepdim=True)*weights).sum()/weights.sum()
        edge=F.l1_loss(rgbf[...,1:,:]-rgbf[...,:-1,:],target[...,1:,:]-target[...,:-1,:])
        edge=edge+F.l1_loss(rgbf[...,:,1:]-rgbf[...,:,:-1],target[...,:,1:]-target[...,:,:-1])
        loss=weight*(weighted_l1+.5*weighted_mse+.5*edge)
        if not diagnostics:
            return {'loss': loss}
        l1=F.l1_loss(rgbf,target);mse=F.mse_loss(rgbf,target)
        detail_l1=(error*detail).sum()/detail.sum().clamp_min(1)
        return dict(loss=loss,l1=l1,mse=mse,weighted_l1=weighted_l1,
                    detail_l1=detail_l1,edge=edge,rgb=rgb,features=features)

    @staticmethod
    def detail_regions(target):
        """Training/evaluation RGB contrast weights, no task/color/box knowledge.

        Local contrast is normalized per image, bounded, then mean-normalized.
        Flat images retain unit weights; detail masks use the same fixed rule
        for the reconstruction and per-frame mean-color evaluation baseline.
        """
        weights,local,scale=LearnedHiTPrecisionBridge._detail_weights(target)
        detail=(local>1.5*scale)&(local>1e-4)
        return weights,detail.to(target.dtype)

    @staticmethod
    def _detail_weights(target):
        contrast=(target-F.avg_pool2d(F.pad(target,(1,1,1,1),mode='replicate'),3,stride=1)).abs().mean(1,keepdim=True)
        local=F.max_pool2d(contrast,5,stride=1,padding=2)
        scale=local.mean((-2,-1),keepdim=True)
        weights=1+8*(local/(scale+1e-4)).clamp_max(8)
        weights=weights/weights.mean((-2,-1),keepdim=True)
        return weights,local,scale

    def localization_loss(self,details,target_uv,input_hw):
        """Explicit label-only training task; logits keep gradients when sharp.

        Target UV enters only the objective. Reuse exact inference geometry and
        stable log_softmax rather than log(clamp(probability)), which can stop
        useful gradients on initially missed cells.
        """
        packet,scores,coords,offsets,spacing=details
        target=torch.as_tensor(target_uv,device=packet.tokens.device,dtype=torch.float32).reshape(-1,2)
        distance=((coords-target[:,None])/spacing).square().sum(-1)
        desired=(-distance/(2*.55**2)).softmax(-1)
        heat=-(desired*scores.float().log_softmax(-1)).sum(-1).mean()
        entropy=-(desired*desired.clamp_min(1e-10).log()).sum(-1).mean()
        kl=heat-entropy
        nearest=distance.argmin(-1);batch=torch.arange(target.size(0),device=target.device)
        want=((target-coords[batch,nearest])/spacing).clamp(-1,1)
        offset=F.smooth_l1_loss(offsets[batch,nearest],want)
        return dict(loss=heat+2*offset,heat=heat,offset=offset,entropy=entropy,kl=kl,sanity_loss=kl+2*offset)


# Unified architecture shares the one explicit torch import boundary.
import hashlib,codecs
from hnets.action_v2 import ActionStateV2 as HState,ActionStepV2 as HStep,MotionSpec as HMotion
from ..core.action_v2 import (MotionSpec, ActionStateV2, ActionStepV2, ActionChunkV2,
                             create_executor, client_pixel_position, client_pixel_target, quantize_motion)
from ..core.codec import ActionConflict
from ..core.action_timing import first_due_index
from ..core.deployment import DeploymentContract,format_goal

class UnifiedPlatonPolicy(HNetBCPolicy):
    _frozen_lm_prefix = 'core.lm.'

    def __init__(self,lm,*,horizon=4,vision_cfg=None,architecture='unified_platon',with_audio=False,central_every_n_ticks=2,pen_enabled=False,
                 action_format='action-v2',action_profile='ui_client_px',motion=None,deployment_contract=None,
                 realtime_accel='auto',generate_talk=False,max_talk_bytes=8,max_center_tokens=256,vision_backend=None,
                 num_mem_tokens=0,mem_placement='pre_center',mem_write_mode='broadcast',anchor_layout=None):
        from hnets.platon_unified import UnifiedPlatonModel
        from hnets.action_hnet_v3 import ActionHNetV3Config
        from ..core.vision_geometry import CANVAS_HW
        if vision_cfg is None:
            from hnets.vision_hit import PartialWindowVisionHiTConfig
            vision_cfg=PartialWindowVisionHiTConfig(img_size=CANVAS_HW,t_patch=4,grouping_mode='fixed').to_dict()
        nn.Module.__init__(self)
        if architecture!='unified_platon' or action_format!='action-v2' or type(horizon) is not int or not 1<=horizon<=4 or num_mem_tokens or vision_backend not in (None,'hit'):raise ValueError('unified_platon requires action-v2 wire, horizon1..4, direct HiT, no extra MEM')
        if realtime_accel not in ('auto','off'):raise ValueError('invalid acceleration mode')
        self.architecture=architecture;self.action_format=action_format;self.model_variant='action-v3';self.pen_enabled=pen_enabled
        from ..core.deployment import DeploymentContract
        recipe=deployment_contract
        if recipe is not None and not isinstance(recipe,DeploymentContract):recipe=DeploymentContract.from_dict(recipe)
        if motion is None and recipe is not None:motion=recipe.motion
        self.input_profile=action_profile;self.motion=HMotion(**vars(motion)) if motion is not None else HMotion()
        if self.motion.profile!=action_profile:raise ValueError('action-v3 requires matching explicit MotionSpec profile')
        if anchor_layout is None:anchor_layout='multiscale13' if max(self.motion.axis_range)>256 else 'uniform9'
        self.realtime_accel=realtime_accel;self.horizon=horizon;self.frame_stack=4
        self.first_action_index = 0
        if type(generate_talk) is not bool or type(max_talk_bytes) is not int or not 0<=max_talk_bytes<=256:raise ValueError('explicit talk toggle and byte budget required')
        self.generate_talk=generate_talk;self.max_talk_bytes=max_talk_bytes
        dims=(lm.cfg.stages[0].dim,lm.cfg.stages[1].dim,lm.cfg.center.dim)
        ac=ActionHNetV3Config(d_lv1=dims[0],d_lv2=dims[1],d_lv3=dims[2],head_dim=lm.cfg.stages[0].head_dim,motion_axis_range=tuple(self.motion.axis_range),anchor_layout=anchor_layout)
        self.core=UnifiedPlatonModel(lm.requires_grad_(False).eval(),vision_cfg=vision_cfg,action_cfg=ac,with_audio=with_audio,
            central_every_n_ticks=central_every_n_ticks,action_chunk_horizon=4,max_center_tokens=max_center_tokens,use_cuda_graph=False,pen_enabled=pen_enabled)
        self.frame_size=self.vision.cfg.img_hw;self.deployment_contract=None
        self.state_recipe='confirmed-prior-step-v1'
        self.frozen_lm_sha256=None
        self._record_frozen_lm_binding=True
        self.successful_updates=0;self.artifact_verified=False;self.training_capabilities=None;self._in_chunk=False
        if recipe is not None:self.bind_deployment_contract(recipe)
        self._accel_active=False
        self.reset_count=0;self.reset_memory()
    @property
    def lm(self):return self.core.lm
    @property
    def vision(self):return self.core.vision
    @property
    def action(self):return self.core.action
    @property
    def session(self):return self.core.session
    def _apply(self,fn):
        result=nn.Module._apply(self,fn)
        if hasattr(self,'core'):self.core.clear_cuda_graphs();self.reset_memory('device_change')
        return result
    def train(self,mode=True):
        changed=self.training!=mode;nn.Module.train(self,mode);self.lm.eval()
        if changed:self.core.clear_cuda_graphs();self.reset_memory('execution_mode')
        return self
    def reset_memory(self,reason='episode_start'):
        self.core.session.reset();self._state_bundle=None;self._binding=None;self._decision=None;self._goal=None;self._goal_bytes=[]
        self._talk_decoder=codecs.getincrementaldecoder('utf8')(errors='replace');self._talk_text=''
        self.last_talk=None;self.last_timings={};self._last_out=None;self._last_shared_hidden=None;self.reset_count+=1
        # Capture graphs take state as inputs and remain valid across episode resets.
    def detach_memory(self):
        self._state_bundle=detached(self._state_bundle)
        self.session.center_state=detached(self.session.center_state)
    def bind_deployment_contract(self,value):
        c=value if isinstance(value,DeploymentContract) else DeploymentContract.from_dict(value)
        if c.action_profile!=self.input_profile or vars(c.motion)!=vars(self.motion) or c.frame_size!=self.frame_size:raise ValueError('Platon deployment mismatch')
        from ..core.vision_geometry import CANVAS_HW,RECIPE
        if c.frame_size!=CANVAS_HW or c.spatial_recipe!=RECIPE:raise ValueError('Platon native recipe requires448x768 letterbox')
        self.deployment_contract=c;self.artifact_verified=False
    @property
    def memory_stream_fields(self):
        fields = ('episode_id', 'target_version')
        # The observed-state model runs on live observations. Recording
        # provenance is available to the labeler, not the live model process.
        if self.state_recipe == 'observed-state-v2':
            return fields
        return (*fields, 'control_source', 'input_epoch')

    def features(self,sample,*,defer_talk=False):
        if self.deployment_contract is not None:self.deployment_contract.match(sample.get('deployment_contract'))
        goal,source=format_goal(sample.get('goal_text',''),sample.get('goal_source'))
        binding=tuple(sample.get(key) for key in self.memory_stream_fields)
        decision=sample['decision_ns']
        if self._binding!=binding or self._decision is not None and decision<=self._decision or sample.get('discontinuity'):self.reset_memory('boundary')
        if self._state_bundle is not None and not self._in_chunk:self.detach_memory()
        self._binding=binding;self._decision=decision
        if max(sample['frame_available_ns'])>decision:raise ValueError('future observation')
        if sample.get('state_sampled_ns',decision)>sample.get('model_started_ns',decision):raise ValueError('future actuator state')
        if goal!=self._goal:self._goal_bytes=list(goal.encode('utf8'));self._goal=goal
        dev=self.lm.embed.weight.device;has_text=bool(self._goal_bytes)
        token=self._goal_bytes.pop(0) if has_text else self.lm.cfg.bos_id
        state=HState(**vars(sample['state']))
        if self.state_recipe=='observed-state-v2':
            # Human demonstrations carry physical input history, not executor
            # receipts. Use the current observation in both train and live.
            state=replace(state,last_executed=(0.,0.,0.))
            past=None
        else:
            past=sample.get('committed_step')
            if past is None:state=replace(state,kind='SOURCE_MISSING')
        past=HStep(**vars(past)) if past is not None else HStep('no-confirmed-action',0,kind='PAD')
        images=torch.as_tensor(sample['images'],device=dev).permute(1,0,2,3).unsqueeze(0)
        enabled=self.realtime_accel=='auto' and dev.type=='cuda' and not self.training and not torch.is_grad_enabled()
        if enabled!=self._accel_active:
            self.core.clear_cuda_graphs();self.session.graph_runner=None
            self._accel_active=enabled
        self.session._auto_cuda_graph=enabled
        self.core.use_cuda_graph=None if enabled else False
        if self.core.with_audio and set(sample.get('audio_inputs',{}))!={'mel','acoustic','audio_valid','audio_noise'}:raise ValueError('with_audio requires synchronized typed audio_inputs')
        action_state=state
        if self.pen_enabled:
            from hnets.action_pen import PenActionState
            from hnets.action_devices import PenValues,NO_PEN
            action_state=PenActionState(state,PenValues.from_dict(sample['pen_state']) if sample.get('pen_state') else PenValues(),tuple(sample.get('pen_observation_mask',NO_PEN)))
        elif any(sample.get('pen_observation_mask',())):raise ValueError('active pen input requires pen_enabled policy')
        out=self.core.step(images,torch.tensor([[token]],device=dev),action_state,past,self._state_bundle,text_valid=has_text,
            action_valid=True,emit_text=self.generate_talk and self.max_talk_bytes>0 and not defer_talk,
            _static_clip_content_id=sample.get('_static_clip_content_id') if enabled else None,
            **sample.get('audio_inputs',{}))
        self._state_bundle=out['state'];self._last_out=out;self._last_shared_hidden=out['memory']
        self._record_talk(out['text_ids'])
        return out['memory'],state

    def _record_talk(self,text_ids):
        ids=text_ids.detach().cpu().flatten().tolist() if text_ids.numel() else []
        if ids:self._talk_text=(self._talk_text+self._talk_decoder.decode(bytes(ids),final=False))[-512:]
        self.last_talk=dict(ids=ids,text=self._talk_text) if ids else None

    def finish_live_talk(self):
        # Finish this tick's text on the model owner after action publication.
        out=self._last_out
        if not self.generate_talk or not self.max_talk_bytes or out is None or out['text_emitted']:return
        state=out['state']
        previous=state['previous_text']
        valid=torch.ones_like(previous[:,0],dtype=torch.bool)
        logits,ids,text_state=self.core.text.readout_chunk(out['readout_memory'],previous,state['text_out'],valid,
            count=self.core.text_chunk_bytes,use_cuda_graph=self.core.use_cuda_graph)
        state.update(text_out=text_state,previous_text=ids[:,-1:])
        out.update(text_logits=logits,text_ids=ids,text_emitted=True)
        self._record_talk(ids)
    def _forecast(self,state,count,*,start_index=None,motion_carry=(0.,0.),stop_at_boundary=False):
        if stop_at_boundary:
            self.boundary_releases = None
        first = self.first_action_index if start_index is None else start_index
        if first >= count:
            return [], [], ()
        # Readouts branch from actual input state; speculative output never commits itself.
        out=self._last_out;hand=out['state']['action'];prediction=out['action'];rows=[];states=[];steps=[]
        if self.state_recipe=='observed-state-v2':
            state=replace(state,last_executed=(0.,0.,0.))
        local=ActionStateV2(**vars(state));motion=MotionSpec(**vars(self.motion))
        pending=local.pending_tap;sample_supported=local.supported
        cursor = (client_pixel_position(local.cursor_uv, local.width, local.height)
                  if local.profile == 'ui_client_px' and local.cursor_position_valid else None)
        executor=create_executor(motion=motion,state=replace(local,pending_tap=(False,)*112),allowed=tuple(a and not b for a,b in zip(local.supported,pending)),lease_until_ms=1000)
        # The first readout branches from the actual state at the first
        # executable deadline. A guaranteed-expired prefix never advances it.
        for i in range(first, count):
            step=self.action.materialize(prediction,[state],motion=self.motion)[0].steps[0]
            raw_step = replace(ActionStepV2(**vars(step)), step_id=str(i), offset_ms=i*50)
            preview_step = replace(raw_step, offset_ms=0)
            executed = preview_step
            if cursor is not None and (step.dx or step.dy):
                delta, next_carry = quantize_motion((step.dx, step.dy), motion_carry)
                try:
                    cursor = client_pixel_target(cursor, delta, local.width, local.height)
                except ActionConflict:
                    if stop_at_boundary:
                        self.boundary_releases = tuple(i for i, command in enumerate(raw_step.commands)
                                                       if command == 2 and state.owned[i])
                        break
                    # Training keeps every readout, with no synthetic effects
                    # from a rejected step.
                    preview_step = executed = ActionStepV2(preview_step.step_id, 0, kind='PAD')
                else:
                    motion_carry = next_carry
                    executed = replace(preview_step, dx=delta[0], dy=delta[1])
            rows.append(prediction);states.append(state);steps.append(raw_step)
            if i+1==count:break
            now=executor.now_ms
            chunk=ActionChunkV2('preview', (preview_step,),1,profile=local.profile,motion=motion,capabilities=local.supported,start_ms=now,available_at_ms=now)
            executor.submit(chunk);executor.advance(now+50)
            uv = local.cursor_uv if cursor is None else (cursor[0] / max(1, local.width-1), cursor[1] / max(1, local.height-1))
            local=executor.snapshot(cursor_uv=uv,cursor_visible=local.cursor_visible,cursor_position_valid=local.cursor_position_valid,width=local.width,height=local.height,cursor_kind='predicted',last_executed=(executed.dx,executed.dy,executed.wheel_y))
            local=replace(local,pending_tap=tuple(a or b for a,b in zip(local.pending_tap,pending)),supported=sample_supported)
            state=HState(**vars(local))
            forecast_state=state
            if self.pen_enabled:
                from hnets.action_pen import PenActionState
                from hnets.action_devices import PenValues
                v=prediction['pen_values'][0].detach().cpu().tolist()
                pen=PenValues(*v[:4],*(bool(x) for x in v[4:]))
                forecast_state=PenActionState(state,pen,self.action.pen_capabilities)
            prediction=self.action(out['readout_memory'],[forecast_state],[HStep(**vars(executed))],hand,use_cuda_graph=self.core.use_cuda_graph)
            hand=prediction['state']
        return rows,states,tuple(steps)
    def loss(self,sample):
        if not self.pen_enabled and any(any(m) for m in sample.get('pen_label_mask',())):raise ValueError('pen labels require pen_enabled policy')
        caps=sample.get('training_capabilities')
        if not isinstance(caps,tuple) or len(caps)!=112 or any(type(v) is not bool for v in caps):raise ValueError('explicit training capabilities required')
        if self.deployment_contract is not None and caps!=self.deployment_contract.capability_limits:
            raise ValueError('training capabilities must equal deployment capability limits')
        if sample.get('motion') is None or vars(sample['motion'])!=vars(self.motion):raise ValueError('training MotionSpec mismatch')
        # Dataset state carries no execution authority. Simulate the declared
        # device inside this loss, preserving observed held/unknown ownership.
        rollout_state=replace(sample['state'],supported=caps)
        self.features(dict(sample,state=rollout_state))
        targets=sample['target_steps']
        count = min(self.horizon, len(targets))
        first = min(count, max(self.first_action_index, sample.get('first_executable_action', 0)))
        rows, states, _ = self._forecast(HState(**vars(rollout_state)), count, start_index=first)
        active = [(i, row, targets[i], state)
                  for i, (row, state) in enumerate(zip(rows, states, strict=True), first)
                  if sample['action_loss_mask'][i]]
        losses=[]
        if active:
            dev = active[0][1]['motion'].device
            for _, _, target, _ in active:
                if target.text is not None or abs(target.dx)>self.motion.axis_range[0] or abs(target.dy)>self.motion.axis_range[1]:raise ValueError('action-v3 target outside supported motion/text contract')
            points = [(target.dx, target.dy) for _, _, target, _ in active]
            integer_points = [type(x) is int and type(y) is int for x, y in points]
            # Preserve the old per-step dtype when integer and float points are mixed.
            packed_xy = (torch.tensor(points, device=dev)
                         if all(integer_points) or not any(integer_points) else None)
            actions = np.asarray([(*target.commands, target.wheel_y + 1)
                                  for _, _, target, _ in active], dtype=np.int64)
            packed_actions = torch.as_tensor(actions, device=dev)
            button_targets, wheel_targets = packed_actions[:, :112], packed_actions[:, 112]
            observed = np.asarray([sample['channel_label_mask'][i] for i, _, _, _ in active])
            held = np.asarray([state.held for _, _, _, state in active])
            owned = np.asarray([state.owned for _, _, _, state in active])
            # UP on a foreign hold fails executor preflight. Keep all other
            # supervision, including a release of a hold acquired by this plan.
            foreign_release = (actions[:, :112] == 2) & held & ~owned
            packed_masks = torch.as_tensor(observed & caps & ~foreign_release, device=dev)
            if len(active) == 1:
                row = active[0][1]
                button_logits = row['raw_channel_logits'].reshape(-1, 4)
                wheel_logits = row['wheel_logits'][:, 0]
            else:
                button_logits = torch.cat([row['raw_channel_logits'].reshape(-1, 4)
                                           for _, row, _, _ in active], dim=0)
                wheel_logits = torch.cat([row['wheel_logits'][:, 0] for _, row, _, _ in active], dim=0)
            button_ce = F.cross_entropy(button_logits, button_targets.reshape(-1),
                                        reduction='none').view_as(button_targets)
            wheel_ce = F.cross_entropy(wheel_logits, wheel_targets, reduction='none')
        for j, (i, row, _, _) in enumerate(active):
            xy = packed_xy[j:j + 1] if packed_xy is not None else torch.tensor([points[j]], device=dev)
            anchor=(xy[:,None]-self.action.anchors[None]).square().sum(-1).argmin(-1)
            hidden=row['hidden'][:,0];residual=self.action.residual_head(torch.cat((hidden,self.action.anchor_embedding(anchor)),-1))
            half=self.action.anchor_half[anchor]
            loss=F.cross_entropy(row['coarse_logits'][:,0],anchor)+F.smooth_l1_loss(residual/half,(xy-self.action.anchors[anchor])/half)
            mask = packed_masks[j]
            loss=loss+(button_ce[j]*mask).sum()/mask.sum().clamp_min(1)+wheel_ce[j]
            if self.pen_enabled and 'pen_target_steps' in sample:
                from hnets.action_pen import pen_loss
                from hnets.action_devices import PenValues
                values=PenValues.from_dict(sample['pen_target_steps'][i]).normalized((True,)*8)
                loss=loss+pen_loss(row,torch.tensor([values],device=dev,dtype=row['pen_logits'].dtype),torch.tensor([sample['pen_label_mask'][i]],device=dev,dtype=torch.bool))
            losses.append(loss)
        loss=torch.stack(losses).mean() if losses else self._last_out['action']['raw_channel_logits'].sum()*0
        return dict(loss=loss,action_loss=loss,central_hidden=self._last_out['memory'])
    @torch.no_grad()
    def predict_chunk(self,sample,*,commit_prefix=None,generate_talk=None,defer_talk=False,**kwargs):
        count=self.horizon if commit_prefix is None else commit_prefix
        if type(count) is not int or not 1<=count<=self.horizon:raise ValueError('invalid prefix')
        self.features(sample, defer_talk=defer_talk)
        state = HState(**vars(sample['state']))
        first = min(self.first_action_index, count)
        self.forecast_start_index = None
        self.forecast_checked_ns = None
        self.boundary_releases = None
        forecast_options = {'motion_carry': sample['motion_carry']} if 'motion_carry' in sample else {}
        lead_ns = sample.get('suffix_plan_lead_ns') if self.first_action_index else None
        if lead_ns is None:
            rows, _, steps = self._forecast(state, count, **forecast_options)
        else:
            anchor = sample['capture_decision_ns']
            first = min(count, max(first, first_due_index(anchor, time.monotonic_ns(), lead_ns)))
            while True:
                rows, _, steps = self._forecast(state, count, start_index=first, stop_at_boundary=True,
                                                 **forecast_options)
                checked_ns = time.monotonic_ns()
                next_first = min(count, first_due_index(anchor, checked_ns, lead_ns))
                if next_first <= first:
                    self.forecast_checked_ns = checked_ns
                    break
                # Features are unchanged. Restart the hand from the observed state.
                first = next_first
            self.forecast_start_index = first
            if first < count:
                if not steps:
                    return None
                count = first + len(steps)
        steps = tuple(ActionStepV2(str(i), i * 50) for i in range(first)) + steps
        chunk=ActionChunkV2('platon-'+str(sample['decision_ns']),steps,count,profile=self.input_profile,motion=MotionSpec(**vars(self.motion)),capabilities=sample['state'].supported)
        if not self.pen_enabled:return chunk
        from ..device_actions import PenActionChunk
        from ..core.action_devices import PenValues
        values=[r['pen_values'][0].detach().cpu().tolist() for r in rows]
        pen_steps = (PenValues(),) * first + tuple(PenValues(*v[:4], *(bool(x) for x in v[4:])) for v in values)
        return PenActionChunk(**dict(vars(chunk),schema='kbm-pen-v1',pen_steps=pen_steps,pen_capabilities=self.action.pen_capabilities))
    @torch.no_grad()
    def prewarm(self,sample,*,steps=2):
        if self.training:raise ValueError('eval prewarm required')
        from hnets.multimodal_session import MultimodalSession
        if type(steps) is not int or steps<1:raise ValueError('positive warmup budget required')
        names=('_state_bundle','_binding','_decision','_goal','_goal_bytes','_last_out','_last_shared_hidden','last_talk','last_timings','_talk_text')
        saved={name:getattr(self,name) for name in names};decoder=self._talk_decoder.getstate();original=self.core.session
        self.core.session=MultimodalSession(self.lm,vision_adapter=nn.Identity(),action_model=self.action,enable_platon=False,rolling_window=True,max_center_tokens=original.max_center_tokens,use_cuda_graph=False)
        self._state_bundle=None;self._binding=None;self._decision=None;self._goal=None;self._goal_bytes=[]
        try:
            for i in range(steps):
                self.predict_chunk(dict(sample, decision_ns=sample['decision_ns']+i*50_000_000,
                                        _static_clip_content_id=None))
            if self._accel_active:
                # Capture the projection-free graph before the realtime ready signal.
                frame = self._state_bundle['vision'].prev_frame
                self.vision.encode_stream_step(frame, _static_clip_content_id=-1)
        finally:
            if self._accel_active:
                original.graph_runner=self.core.session.graph_runner;original._auto_cuda_graph=True
            self.core.session=original
            for name,value in saved.items():setattr(self,name,value)
            self._talk_decoder.setstate(decoder)
    def checkpoint_metadata(self,training_capabilities):
        value=super().checkpoint_metadata(training_capabilities)
        if self._record_frozen_lm_binding and self.frozen_lm_sha256 is not None:
            value['frozen_lm_sha256']=self.frozen_lm_sha256
        recipe=dict(version='platon-runtime-v1',geometry=list(self.frame_size),spatial='aspect-letterbox-448x768-v1',goal='source-tags-v1',instruction='ttl-version-v1',state=self.state_recipe,phase='observation-future-suffix-v1',submission_lead_ns=35_000_000)
        if self.first_action_index:
            recipe.update(phase='observation-executable-suffix-v2')
            recipe.pop('submission_lead_ns')
        value.update(model_variant='action-v3',horizon=self.horizon,central_every_n_ticks=self.core.central_every_n_ticks,with_audio=self.core.with_audio,recipe=recipe,
                     recipe_hash=hashlib.sha256(json.dumps(recipe,sort_keys=True,separators=(',',':')).encode()).hexdigest())
        if self.pen_enabled:
            from ..core.action_devices import SPECS
            value['device_adapter']=dict(schema_id=SPECS['desktop'].schema_id,schema_hash=SPECS['desktop'].schema_hash,pen_enabled=True,pen_capabilities=list(self.action.pen_capabilities))
        return value
    def load_policy_checkpoint(self,payload):
        meta=payload.get('metadata') if isinstance(payload,dict) else None
        state_recipe=meta.get('state_recipe') if isinstance(meta,dict) else None
        if state_recipe not in ('confirmed-prior-step-v1','observed-state-v2'):raise ValueError('supported Platon state recipe required')
        recipe = meta.get('recipe')
        first = int(isinstance(recipe, dict) and recipe.get('phase') == 'observation-executable-suffix-v2')
        if state_recipe=='observed-state-v2' and not first:
            raise ValueError('Platon observed-state recipe requires executable suffix')
        if first and (self.deployment_contract is None or self.deployment_contract.capture_target != 'window_client'
                      or self.pen_enabled or self.horizon < 2):
            raise ValueError('Platon executable suffix requires a native keyboard/mouse recipe and two or more slots')
        original = self.first_action_index,self.state_recipe
        self.first_action_index,self.state_recipe = first,state_recipe
        try:
            self._load_policy_tensors(self.unpack_policy_checkpoint(payload),mismatch='Platon checkpoint tensor mismatch')
        except Exception:
            self.first_action_index,self.state_recipe = original
            raise
        self.training_capabilities=tuple(meta['training_capabilities'])
        self.successful_updates=meta['successful_updates']
        self._record_frozen_lm_binding='frozen_lm_sha256' in meta
        self.artifact_verified=self._record_frozen_lm_binding and self.deployment_contract is not None and self.successful_updates>0
        self.invalidate_policy_runtime()
    def invalidate_policy_runtime(self):self.core.clear_cuda_graphs();self.reset_memory('artifact_change')
