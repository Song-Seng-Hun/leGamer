"""Own-HiT offline pretraining/IDM. Importing this module never imports torch.

IDM may see the next frame to infer OFFLINE targets, never policy observations.
Softmax confidence is uncalibrated; pseudo labels are not expert demonstrations.
TEXT_COMMIT is intentionally unsupported: pixels cannot recover arbitrary text.
"""
from pathlib import Path
from zipfile import is_zipfile
from dataclasses import asdict
from collections import OrderedDict, deque
from contextlib import ExitStack, closing, contextmanager
from importlib.util import find_spec
from itertools import islice
from inspect import getfile, getsource
from functools import lru_cache, partial
import json,os,shutil,sys,math,hashlib
import numpy as np
from ..core.action import ActionStep, encode_label
from ..core.action_registry import ACTION_WIRE_FORMAT, PHYSICAL_CHANNELS
from ..core.action import MotionSpec, motion_config_kwargs
from ..core.window_labels import action_label_config
from .checkpoint_io import save_checkpoint_atomic
from .optimizer_step import optimizer_step
from ..dataset.decoded_frame_disk_cache import DecodedFrameDiskCache, DEFAULT_FRAME_DISK_BYTES, FRAME_BLOCK_SIZE
from ..dataset.aligned_label_cache import load_or_compile
from .idm_prediction_cache import (
    cached_predictions, prediction_cache_path, read_verified_labels, remember_verified_labels,
)
from .idm_feature_cache import FrozenIDMFeatures
from ..dataset.mixed import _discover_games,filter_idle_ticks
from ..dataset.replay import ReplayEnv,_ArrowRows,_VerifiedSignalAsset,_episode_markers
from ..dataset.video_digests import video_tool_digest
from ..tools.stt_model_hash import file_sha256_read_session
from ..dataset.staging import _lock


def _frame_tensor(pixels, device):
    """Convert RGB bytes without copying an already usable NumPy stack."""
    import torch

    if pixels.dtype != np.uint8 or not (pixels.flags.c_contiguous and pixels.flags.writeable):
        pixels = pixels.copy()
    return torch.as_tensor(pixels, device=device, dtype=torch.float32)


def save_vision_checkpoint(vision,path,*,dim,metadata=None):
    from .hnets import LearnedHiTPrecisionBridge
    if not isinstance(vision,LearnedHiTPrecisionBridge):raise ValueError('only own hit_learned vision can be exported')
    if int(dim)!=vision.context_query.in_features:raise ValueError('vision dim mismatch')
    return save_checkpoint_atomic(dict(format='legamer-vision-v1',vision_backend='hit_learned',dim=int(dim),
                                   vision_state_dict={k:v.detach().cpu() for k,v in vision.state_dict().items()},metadata=dict(metadata or {})),path)


def load_vision_checkpoint(target_vision,path,*,strict=True):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('format')!='legamer-vision-v1' or payload.get('vision_backend')!='hit_learned':raise ValueError('invalid vision checkpoint format/backend')
    if payload.get('dim')!=target_vision.context_query.in_features:raise ValueError('vision checkpoint dim mismatch')
    saved=payload['vision_state_dict'];current=target_vision.state_dict()
    if strict and set(saved)!=set(current):raise ValueError('vision checkpoint keys mismatch')
    if any(not torch.is_tensor(v) or (k in current and v.shape!=current[k].shape) for k,v in saved.items()):raise ValueError('vision checkpoint shape mismatch')
    target_vision.load_state_dict(saved,strict=strict)
    return dict(dim=payload['dim'],metadata=payload.get('metadata',{}))


def load_policy_vision(target_vision,path):
    """Explicit bridge from existing flat leGamer learned-policy weights, no LM instance."""
    import torch
    mapped = isinstance(path, (str, os.PathLike)) and is_zipfile(path)
    payload = torch.load(path, map_location='cpu', weights_only=True, mmap=mapped)
    state={k[len('vision.'):]:v for k,v in payload.items() if k.startswith('vision.')}
    current=target_vision.state_dict()
    if set(state)!=set(current) or any(not torch.is_tensor(v) or v.shape!=current[k].shape for k,v in state.items()):
        raise ValueError('policy vision keys/dimension mismatch; use its actual center dim')
    target_vision.load_state_dict(state,strict=True)
    return target_vision


def export_policy_vision_checkpoint(policy_checkpoint,path,*,dim):
    from .hnets import LearnedHiTPrecisionBridge
    vision=load_policy_vision(LearnedHiTPrecisionBridge(int(dim)),policy_checkpoint)
    return save_vision_checkpoint(vision,path,dim=dim,metadata={'source':'own leGamer policy','source_checkpoint':str(policy_checkpoint)})


class _Frames:
    """Sequential episode stream, bounded memory; close terminates active ffmpeg."""
    def __init__(self,data_root,*,split='train',ffmpeg=None,seed=0,frame_disk_cache=None,frame_disk_cache_bytes=DEFAULT_FRAME_DISK_BYTES):
        if isinstance(data_root, (str, Path)):
            roots = ((root, markers) for _, root, markers in _discover_games(data_root))
        else:
            roots = ((Path(root), _episode_markers(root)) for root in dict(data_root).values())
        self.episodes=[];self.ffmpeg=ffmpeg;self.rng=np.random.default_rng(seed)
        for root, markers in roots:
            for eid, marker in markers:
                if json.loads(marker['meta_json'])['split']==split:self.episodes.append((root,eid))
        if not self.episodes:raise ValueError('no video episodes in requested split')
        self.disk = (DecodedFrameDiskCache(frame_disk_cache, frame_disk_cache_bytes)
                     if frame_disk_cache is not None else None)
        self.iterator=self._iterate()
    def _iterate(self):
        while True:
            with file_sha256_read_session() as cached:
                for j in self.rng.permutation(len(self.episodes)):
                    root, eid = self.episodes[int(j)]
                    replay = ReplayEnv(root, eid, ffmpeg=self.ffmpeg,
                                       _reuse_video_digest=True, _video_digest_read_only=True, _cached_file_digest=cached)
                    if self.disk is not None:
                        yield from self._cached_images(replay)
                    else:
                        with closing(replay.observations()) as stream:
                            for obs in stream:
                                yield obs.image

    def _cached_images(self, replay):
        count = len(replay.frames)
        key = self.disk.sequence_key(replay)
        first_missing = 0
        with self.disk.read_session() as lookup:
            if self.disk.sequence_verified(key, lookup=lookup):
                if replay.indexed_video and find_spec('av') is not None:
                    yield from self.disk.iter_indexed_images(replay, 0, count, lookup=lookup)
                    return
                for start in range(0, count, FRAME_BLOCK_SIZE):
                    stop = min(start + FRAME_BLOCK_SIZE, count)
                    images = self.disk.read(replay, start, stop, lookup=lookup)
                    if images is None:
                        first_missing = start
                        break
                    yield from images
                else:
                    return

        # Close the cache reader before the decoder can repair missing blocks.
        with self.disk.buffered_writes() as enqueue, closing(replay.observations()) as stream:
            for _ in islice(stream, first_missing):
                pass
            for start in range(first_missing, count, FRAME_BLOCK_SIZE):
                stop = min(start + FRAME_BLOCK_SIZE, count)
                images = [obs.image for obs in islice(stream, stop - start)]
                if len(images) != stop - start:
                    raise ValueError('missing video frames')
                if stop == count:
                    if next(stream, None) is not None:
                        raise ValueError('extra video frames')
                self.disk.write(replay, start, images, enqueue=enqueue)
                if stop == count and self.disk.sequence_key(replay) == key:
                    self.disk.mark_sequence_verified(key, enqueue=enqueue)
                yield from images
    def batch(self,n):return [next(self.iterator) for _ in range(n)]
    def close(self):self.iterator.close()


class VisionPretrainer:
    def __init__(self,data_root,*,dim=768,device='cpu',batch_size=4,lr=3e-4,resume_vision=None,resume_policy_vision=None,split='train',seed=0,ffmpeg=None,frame_disk_cache=None,frame_disk_cache_bytes=DEFAULT_FRAME_DISK_BYTES):
        import torch
        from .hnets import LearnedHiTPrecisionBridge
        if type(batch_size) is not int or batch_size<1:raise ValueError('positive batch size required')
        self.dim=int(dim);self.device=torch.device(device);self.batch_size=batch_size
        self.vision=LearnedHiTPrecisionBridge(self.dim).to(self.device)
        if resume_vision is not None and resume_policy_vision is not None:raise ValueError('choose one vision initialization')
        if resume_vision is not None:load_vision_checkpoint(self.vision,resume_vision)
        if resume_policy_vision is not None:load_policy_vision(self.vision,resume_policy_vision)
        self.frames = _Frames(data_root, split=split, ffmpeg=ffmpeg, seed=seed,
                              frame_disk_cache=frame_disk_cache, frame_disk_cache_bytes=frame_disk_cache_bytes)
        self.optimizer=torch.optim.AdamW(self.vision.parameters(),lr=lr)
        self.scaler=torch.amp.GradScaler('cuda',init_scale=32) if self.device.type=='cuda' else None
    def train_step(self):
        import torch
        self.vision.train();self.optimizer.zero_grad(set_to_none=True);frames=self.frames.batch(self.batch_size)
        # Preserve native shapes. Concatenate only a homogeneous batch.
        batches=[np.stack(frames)] if len({x.shape for x in frames})==1 else [x[None] for x in frames]
        losses=[]
        with torch.autocast(self.device.type,dtype=torch.float16,enabled=self.device.type=='cuda'):
            for batch in batches:
                x=_frame_tensor(batch, self.device)/255
                losses.append(self.vision.reconstruction_objective(x,weight=1.)*len(batch)/len(frames))
            loss=torch.stack(losses).sum()
        return optimizer_step(self.vision,self.optimizer,self.scaler,loss,5.)
    def save_checkpoint(self,path,*,metadata=None):return save_vision_checkpoint(self.vision,path,dim=self.dim,metadata=metadata)
    def close(self):self.frames.close()


def __getattr__(name):
    if name!='HiTInverseDynamicsModel':raise AttributeError(name)
    import torch
    from torch import nn
    from .hnets import LearnedHiTPrecisionBridge
    class HiTInverseDynamicsModel(nn.Module):
        """Offline adjacent-frame IDM, never installed in the causal policy path."""
        def __init__(self,dim=768,*,vision_checkpoint=None,freeze_vision=True,action_profile='ui_client_px'):
            super().__init__();self.dim=int(dim);self.freeze_vision=bool(freeze_vision)
            from ..core.profiles import ActionProfile
            self.action_profile=ActionProfile(action_profile).value
            self.vision=LearnedHiTPrecisionBridge(self.dim)
            if vision_checkpoint is not None:load_vision_checkpoint(self.vision,vision_checkpoint)
            self.vision.requires_grad_(not self.freeze_vision)
            if self.freeze_vision:self.vision.eval()
            self.head=nn.Sequential(nn.Linear(1602,256),nn.GELU(),nn.Linear(256,4+3+len(PHYSICAL_CHANNELS)*4))
            self.register_buffer('command_support',torch.ones(len(PHYSICAL_CHANNELS),dtype=torch.bool))
        def train(self,mode=True):
            super().train(mode)
            if self.freeze_vision:self.vision.eval()
            return self
        def forward(self,frames,dt_seconds=None):
            return self.action_logits(self.encode_triplet(frames), dt_seconds, input_dtype=frames.dtype)

        def encode_triplet(self, frames):
            if frames.ndim!=5 or frames.shape[1:3]!=(3,3):raise ValueError('expected B,T=3,C=3,H,W')
            b=frames.size(0);flat=frames.reshape(-1,*frames.shape[2:]);prev=torch.stack([frames[:,0],frames[:,0],frames[:,1]],1).reshape_as(flat)
            query=frames.new_zeros(b*3,15)
            features,_=self.vision.encode_with_skips(self.vision.priors(flat,prev),query)
            return torch.cat([features.mean((-2,-1)),features.amax((-2,-1))],-1).reshape(b,3,320)

        def action_logits(self, pooled, dt_seconds, *, input_dtype):
            options = dict(device=pooled.device, dtype=input_dtype)
            b = pooled.shape[0]
            dt = torch.full((b,2), .05, **options) if dt_seconds is None else torch.as_tensor(dt_seconds, **options).reshape(b,2)
            if not torch.isfinite(dt).all() or (dt<=0).any():raise ValueError('positive finite frame deltas required')
            x=torch.cat([pooled.flatten(1),pooled[:,1]-pooled[:,0],pooled[:,2]-pooled[:,1],dt],-1)
            out=self.head(x);return dict(motion=out[:,:2].tanh(),log_scale=out[:,2:4].clamp(-6,1),wheel=out[:,4:7],commands=out[:,7:].reshape(b,len(PHYSICAL_CHANNELS),4))
        def prediction_cache_identity(self):
            if self.training or type(self) is not HiTInverseDynamicsModel:
                return None
            from ..dataset.recorder import digest

            methods = ('__init__', 'train', 'forward', 'encode_triplet', 'action_logits', 'predict_step')
            bound = [getattr(self, name) for name in methods]
            if any(getattr(method, '__func__', None) is not getattr(type(self), name)
                   for name, method in zip(methods, bound, strict=True)):
                return None

            device = next(self.parameters()).device
            if device.type == 'cuda' and torch.backends.cudnn.benchmark:
                return None
            gpu = (torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device),
                   torch.version.cuda, torch.backends.cuda.matmul.allow_tf32,
                   torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                   torch.backends.cudnn.version(), torch.backends.cudnn.allow_tf32,
                   torch.backends.cudnn.enabled, torch.backends.cudnn.deterministic) if device.type == 'cuda' else None
            try:
                inference = [getsource(function) for function in (*bound, _frame_tensor)]
                vision = [digest(getfile(kind)) for kind in (type(self.vision), type(self.vision.encoder))]
            except (OSError, TypeError):
                return None
            revision = hashlib.sha256(repr((
                self.action_profile, self.dim, self.freeze_vision, str(device), gpu,
                torch.__version__, np.__version__, torch.get_float32_matmul_precision(),
                torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(), inference, vision,
            )).encode())
            for name, tensor in self.state_dict().items():
                revision.update(repr((name, str(tensor.dtype), tuple(tensor.shape))).encode())
                raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                revision.update(memoryview(raw))
            return revision.hexdigest()

        def predict_step(self, frames_prev_curr_next, *, dt_seconds=None, _feature_lookup=None):
            if _feature_lookup is not None and callable(frames_prev_curr_next):
                read_frames = frames_prev_curr_next
            else:
                array = np.asarray(frames_prev_curr_next)
                if array.ndim != 4 or array.shape[:2] != (3, 3):
                    raise ValueError('expected three uint8 CHW frames')
                read_frames = lambda: array
            device=next(self.parameters()).device;was=self.training;self.eval()
            try:
                with torch.no_grad(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    if _feature_lookup is None:
                        out = self(_frame_tensor(read_frames(), device)[None]/255, dt_seconds)
                    else:
                        pooled = _feature_lookup(
                            device, read_frames,
                        )
                        out = self.action_logits(pooled, dt_seconds, input_dtype=torch.float32)
                    wheel = out['wheel'][0].float().softmax(-1).max(-1)
                    buttons = out['commands'][0].float().softmax(-1).max(-1)
                    commands = buttons.indices.masked_fill(~self.command_support, 0)
                    button_confidence = buttons.values.masked_fill(~self.command_support, float('inf')).amin()
                    # Probability mass within eight physical units of the predicted mean.
                    motion_confidence = torch.erf(8 / (256 * (2 ** .5) * out['log_scale'][0].float().exp())).amin()
                    confidence = torch.stack((wheel.values, button_confidence, motion_confidence)).amin()
                    packed = torch.cat((out['motion'][0].float() * 256, wheel.indices.float().reshape(1),
                                        commands.float(), confidence.reshape(1))).cpu().tolist()
                    action = ActionStep('idm', 0, dx=packed[0], dy=packed[1], wheel_y=int(packed[2])-1,
                                        commands=tuple(map(int, packed[3:-1])))
                    confidence = packed[-1]
                    return action,confidence
            finally:self.train(was)
    globals()[name]=HiTInverseDynamicsModel
    return HiTInverseDynamicsModel


_IDM_TRIPLET_CACHE_MIN_FRAMES = 32


@lru_cache(maxsize=1)
def _idm_triplet_recipe():
    return hashlib.sha256(Path(__file__).read_bytes()).digest()


def _compile_idm_triplets(episode):
    times = episode['frame_index'].times
    signals = episode['signals']
    label_times = np.empty(len(signals), dtype=np.int64)
    binding_runs = np.empty(len(signals), dtype=np.intp)
    previous_binding = None
    run = 0
    for tick, signal in enumerate(signals):
        binding = (signal.get('input_epoch'), signal.get('control_source'))
        if binding != previous_binding:
            run += 1
            previous_binding = binding
        label_times[tick] = signal['decision_ns']
        binding_runs[tick] = run
    eligible = np.zeros(len(times), dtype=bool)
    if len(signals) and len(times) > 2:
        # Intersect each interior triplet with the original inclusive label range.
        ends = np.searchsorted(label_times, times, side='right')
        start = np.maximum(0, ends[:-2] - 1)
        stop = ends[2:]
        eligible[1:-1] = (stop > 0) & (binding_runs[start] == binding_runs[np.maximum(0, stop - 1)])
    return eligible


def _idm_triplet_mask(episode):
    replay = episode['replay']
    if len(replay.frames) < _IDM_TRIPLET_CACHE_MIN_FRAMES:
        return _compile_idm_triplets(episode)
    import pyarrow as pa

    eid = replay.episode_id
    assets = replay._asset_checksums
    key = hashlib.sha256(b'legamer-idm-triplets-v1' + _idm_triplet_recipe()
                        + bytes.fromhex(assets[f'frames/screen/{eid}.parquet'])
                        + bytes.fromhex(assets[f'signals/{eid}.parquet'])).digest()
    table = load_or_compile(replay.root / '.idm-triplet-cache', eid, key,
                            lambda: pa.table({'eligible': _compile_idm_triplets(episode)}))
    if (table.schema == pa.schema([('eligible', pa.bool_())]) and len(table) == len(replay.frames)
        and not table['eligible'].null_count):
        return table['eligible'].to_numpy(zero_copy_only=False)
    return _compile_idm_triplets(episode)


class IDMTrainer:
    """Offline inverse dynamics with one decoded-frame budget across games."""

    def __init__(self,data_root,*,dim=768,device='cpu',vision_checkpoint=None,freeze_vision=True,lr=3e-4,keep_idle_ratio=.05,seed=0,split='train',ffmpeg=None,cache_bytes=128*1024*1024,feature_cache=None,
                 frame_disk_cache=None,frame_disk_cache_bytes=DEFAULT_FRAME_DISK_BYTES):
        import torch
        from ..dataset.window import DecodedFrameCache, LeGamerWindowDataset
        if feature_cache is not None and (not freeze_vision or torch.device(device).type not in ('cpu','cuda')):
            raise ValueError('IDM feature cache requires frozen vision on CPU or CUDA')
        self.feature_cache = FrozenIDMFeatures(feature_cache) if feature_cache is not None else None
        self.frame_disk_cache = (DecodedFrameDiskCache(frame_disk_cache, frame_disk_cache_bytes)
                                 if frame_disk_cache is not None else None)
        if (self.feature_cache is not None and self.frame_disk_cache is not None
                and self.feature_cache.path.resolve() == self.frame_disk_cache.path):
            raise ValueError('IDM feature and RGB frame caches require distinct paths')
        cls=__getattr__('HiTInverseDynamicsModel') if 'HiTInverseDynamicsModel' not in globals() else globals()['HiTInverseDynamicsModel']
        self.model=cls(dim,vision_checkpoint=vision_checkpoint,freeze_vision=freeze_vision).to(device)
        self.device=torch.device(device);self.rng=np.random.default_rng(seed);self.refs=[];self.datasets={};profiles=set();support=np.zeros(len(PHYSICAL_CHANNELS),bool)
        games = (list(_discover_games(data_root)) if isinstance(data_root, (str, Path)) else
                 ((game, root, None) for game, root in dict(data_root).items()))
        cache=DecodedFrameCache(cache_bytes)
        for game, root, markers in games:
            episode_inputs = None if markers is None else (
                (eid, marker, json.loads(marker['meta_json']), None) for eid, marker in markers
            )
            ds=LeGamerWindowDataset(root,split=split,ffmpeg=ffmpeg,cache_bytes=cache_bytes,
                                    _episode_inputs=episode_inputs)
            ds.cache=cache
            ds.frame_disk_cache = self.frame_disk_cache
            self.datasets[game]=ds
            for eid,ep in ds.episodes.items():
                triplet_mask = _idm_triplet_mask(ep)
                frame_at_tick = ep['cursor_indices']

                def add_reference(tick, row, action, _active):
                    # Do not self-train IDM on its pseudo labels.
                    if row['labeler_version'] not in ('synthetic-action', action_label_config(ds.motion)['version']):
                        return
                    if action.text is not None or action.kind!='STATE':
                        return
                    i = int(frame_at_tick[tick])
                    if i > 0 and triplet_mask[i]:
                        mask = tuple(row.get('supported',(True,)+(False,)*(len(PHYSICAL_CHANNELS)-1)))
                        support[:] |= np.array(mask)
                        profiles.add(ep['replay'].meta.profile)
                        self.refs.append((game,eid,i,action,mask))

                filter_idle_ticks(ep['signals'], keep_idle_ratio=keep_idle_ratio,
                                  rng=self.rng, _on_keep=add_reference)
        if not self.refs:raise ValueError('no labeled interior triplets; record more frames or retain idle ticks')
        if len(profiles)!=1:raise ValueError('IDM must not mix UI pixels with raw device counts')
        self.model.action_profile=profiles.pop();self.model.command_support.copy_(torch.tensor(support,device=self.device))
        self.optimizer=torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],lr=lr)
        self.scaler=torch.amp.GradScaler('cuda',init_scale=32) if self.device.type=='cuda' else None

    @contextmanager
    def training_session(self):
        with ExitStack() as stack:
            features = (stack.enter_context(self.feature_cache.read_session())
                        if self.feature_cache is not None else None)
            frames = (stack.enter_context(self.frame_disk_cache.read_session())
                      if self.frame_disk_cache is not None else None)
            yield partial(self.train_step, _feature_reader=features, _frame_reader=frames)

    def train_step(self, *, _feature_reader=None, _frame_reader=None):
        import torch
        from torch.nn import functional as F
        game,eid,i,target,support=self.refs[int(self.rng.integers(len(self.refs)))];ds=self.datasets[game];frames=ds.episodes[eid]['replay'].frames
        triplet = frames[i-1:i+2]
        a, b, c = (row['available_ns'] for row in triplet)
        dt = [(b-a)/1e9, (c-b)/1e9]

        def read_frames():
            return np.stack([ds.frame_image(eid, row['frame_id'], disk_lookup=_frame_reader)
                             for row in triplet])

        self.model.train();self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type,dtype=torch.float16,enabled=self.device.type=='cuda'):
            if self.feature_cache is None:
                out = self.model(_frame_tensor(read_frames(), self.device)[None]/255, dt)
            else:
                pooled = self.feature_cache.pooled(
                    self.model, self.device, ds.episodes[eid]['replay'], triplet,
                    read_frames, _frame_tensor, reader=_feature_reader,
                )
                out = self.model.action_logits(pooled, dt, input_dtype=torch.float32)
            desired=torch.tensor([[target.dx / 256, target.dy / 256]],device=self.device,dtype=torch.float32)
            log_scale=out['log_scale'].float()
            residual=(out['motion'].float()-desired)*(-log_scale).exp()
            loss=(.5*residual.square()+log_scale).mean()
            loss+=F.cross_entropy(out['wheel'].float(),torch.tensor([target.wheel_y+1],device=self.device))
            channel_loss=F.cross_entropy(out['commands'].float().reshape(-1,4),torch.tensor(target.commands,device=self.device),reduction='none')
            mask=torch.tensor(support,device=self.device);loss+=(channel_loss*mask).sum()/mask.sum().clamp_min(1)
        return optimizer_step(self.model,self.optimizer,self.scaler,loss,5.)
    def save_checkpoint(self,path):
        return save_checkpoint_atomic(dict(format='legamer-idm-action',vision_backend='hit_learned',dim=self.model.dim,
                                       freeze_vision=self.model.freeze_vision,action_profile=self.model.action_profile,state_dict={k:v.detach().cpu() for k,v in self.model.state_dict().items()}),path)


def load_idm_checkpoint(path,*,device='cpu'):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('format')!='legamer-idm-action' or payload.get('vision_backend')!='hit_learned':raise ValueError('invalid IDM checkpoint')
    cls=getattr(sys.modules[__name__],'HiTInverseDynamicsModel');model=cls(payload['dim'],freeze_vision=payload['freeze_vision'],action_profile=payload['action_profile'])
    model.load_state_dict(payload['state_dict'],strict=True);return model.to(device).eval()


_IDM_LABEL_BATCH_ROWS = 128


def _idm_predictions(idm, replay, decisions, feature_cache=None):
    """Yield the last prediction per aligned tick from verified video or features."""
    triple = deque(maxlen=3)
    previous_prediction = None
    frames = replay.frames
    predict = idm.predict_step
    stock_type = globals().get('HiTInverseDynamicsModel')
    lazy = (feature_cache is not None and type(idm) is stock_type
            and getattr(predict, '__func__', None) is stock_type.predict_step)
    with ExitStack() as stack:
        if feature_cache is not None:
            enqueue = stack.enter_context(feature_cache.buffered_writes())
            reader = stack.enter_context(feature_cache.read_session())
        stream = None
        decoded = 0

        def read_triplet(stop):
            nonlocal stream, decoded
            if stream is None:
                stream = stack.enter_context(closing(replay.observations()))
            while decoded < stop:
                triple.append(next(stream).image)
                decoded += 1
            return np.stack(tuple(triple))

        def aligned_triplets():
            for i in range(2, len(frames)):
                at = frames[i-1]['available_ns']
                tick = round(at / 50_000_000)
                if tick < len(decisions) and decisions[tick].as_py() == at:
                    yield i, tick, at

        def prediction_inputs():
            aligned = aligned_triplets()
            if not lazy:
                for i, tick, at in aligned:
                    yield i, tick, at, None
                return

            import torch

            device = next(idm.parameters()).device
            while batch := list(islice(aligned, 32)):
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    prefetched = feature_cache.prefetch(
                        idm, device, replay, (frames[i-2:i+1] for i, _, _ in batch),
                        _frame_tensor, reader=reader,
                    )
                for i, tick, at in batch:
                    yield i, tick, at, prefetched

        for i, tick, at, prefetched in prediction_inputs():
            witness = frames[i]['available_ns']
            dt = ((at-frames[i-2]['available_ns'])/1e9, (witness-at)/1e9)
            if lazy:
                def lookup(device, read_frames):
                    return feature_cache.pooled(idm, device, replay, frames[i-2:i+1], read_frames,
                                                _frame_tensor, reader=reader, enqueue=enqueue,
                                                prefetched=prefetched)

                action, confidence = predict(lambda: read_triplet(i+1), dt_seconds=dt, _feature_lookup=lookup)
            else:
                action, confidence = predict(read_triplet(i+1), dt_seconds=dt)
            if not isinstance(action, ActionStep) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError('invalid IDM prediction')
            if previous_prediction is not None and tick != previous_prediction[0]:
                yield previous_prediction
            previous_prediction = tick, action, float(confidence), witness

        # On a miss, exhaust the same verified stream, including unused tail
        # frames. A source with no eligible predictions still gets checked.
        if stream is None and previous_prediction is None:
            stream = stack.enter_context(closing(replay.observations()))
        if stream is not None:
            for _ in stream:
                pass
    if previous_prediction is not None:
        yield previous_prediction


def _idm_prediction_recipe(feature_cache):
    from ..dataset.recorder import digest
    from ..dataset.video import decode_frames, decode_vfr_range

    try:
        sources = [getsource(function) for function in (_idm_predictions, ReplayEnv.observations, ReplayEnv._check_image)]
        dependencies = [decode_frames, ActionStep]
        if feature_cache is not None:
            dependencies.extend((FrozenIDMFeatures, decode_vfr_range))
        return hashlib.sha256(repr((np.__version__, sources, [digest(getfile(item)) for item in dependencies],
                                    feature_cache is not None)).encode()).hexdigest()
    except (OSError, TypeError):
        return None


def _idm_decision_key(decisions, signal_checksum):
    import pyarrow as pa

    if decisions.type != pa.int64() or decisions.null_count:
        return 'signals', signal_checksum
    checksum = hashlib.sha256()
    for chunk in decisions.chunks:
        checksum.update(chunk.to_numpy(zero_copy_only=True).astype('<i8', copy=False))
    return 'decision_ns', checksum.hexdigest()


def _idm_label_rows(idm, replay, signals, min_confidence, *, cache_folder=None, cache_key=None, feature_cache=None):
    held = [False]*len(PHYSICAL_CHANNELS)
    pending = deque()
    info = json.loads((replay.root/'meta/info.json').read_text(encoding='utf-8'))
    motion = MotionSpec(**motion_config_kwargs(info['compiler_config']['motion'], require_axis_range=True))
    support = idm.command_support.detach().cpu().tolist() if hasattr(idm, 'command_support') else [True]*len(PHYSICAL_CHANNELS)
    def predict():
        return _idm_predictions(idm, replay, signals['decision_ns'], feature_cache)

    stream = predict() if cache_key is None else cached_predictions(
        cache_folder, replay.root, replay.episode_id, cache_key, predict,
    )
    with closing(stream) as predictions:
        prediction = next(predictions, None)
        rows = (row for batch in signals.to_batches(max_chunksize=_IDM_LABEL_BATCH_ROWS)
                for row in batch.to_pylist())
        for row in rows:
            # A previous prediction can change held state only after its witness is available.
            while pending and pending[0][0] <= row['decision_ns']:
                _, prior = pending.popleft()
                for c, code in enumerate(prior.commands):
                    if code == 1:
                        held[c] = True
                    elif code in (2, 3):
                        held[c] = False
            tick = row['tick_index']
            row.update(labeler_version='idm-action', action_format=ACTION_WIRE_FORMAT, loss_mask=False, action_json=None,
                       confidence=None, label_available_ns=None, supported=support,
                       held_before=held.copy(), input_state_known=False)
            if prediction is not None and prediction[0] == tick:
                _, action, confidence, future_ns = prediction
                row['confidence'] = confidence
                row['label_available_ns'] = future_ns
                if confidence >= min_confidence:
                    action = ActionStep(str(tick), tick*50, action.dx, action.dy, action.commands,
                                        action.wheel_y, action.text, action.kind)
                    row['action_json'] = encode_label(action, motion=motion, observed_label_mask=tuple(support))
                    row['loss_mask'] = True
                    pending.append((future_ns, action))
                prediction = next(predictions, None)
            row['unsupported_reason'] = None if row['loss_mask'] else 'idm_missing_or_low_confidence'
            yield row


def _update_label_digest(digest, rows):
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True, separators=(',', ':')).encode())
        digest.update(b'\n')


def _write_idm_labels(path, idm, replay, signals, min_confidence, *, cache_folder=None, cache_key=None, feature_cache=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    roles = {field.name: field.type for field in signals.schema}
    roles.update(action_json=pa.string(), unsupported_reason=pa.string(),
                 confidence=pa.float64(), label_available_ns=pa.int64())
    schema = pa.schema(list(roles.items()))
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = hashlib.sha256()
    kept = 0
    rows = _idm_label_rows(
        idm, replay, signals, min_confidence, cache_folder=cache_folder, cache_key=cache_key,
        feature_cache=feature_cache,
    )
    with closing(rows), pq.ParquetWriter(path, schema, compression='zstd') as writer:
        while batch := list(islice(rows, _IDM_LABEL_BATCH_ROWS)):
            kept += sum(row['loss_mask'] for row in batch)
            _update_label_digest(expected, batch)
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
            del batch
    with path.open('r+b') as stored:
        os.fsync(stored.fileno())
    return kept, expected.digest()


def _validate_idm_signals(signals):
    validation = _ArrowRows(signals.select(('tick_index', 'labeler_version', 'loss_mask')))
    for i, row in enumerate(validation):
        if row['labeler_version'] != 'video-unlabeled-v1' or row['loss_mask']:
            raise ValueError('source episode is not unlabeled video')
        if row['tick_index'] != i:
            raise ValueError('source episode has noncanonical tick order')


def _idm_label_recipe():
    import pyarrow as pa

    try:
        return repr((pa.__version__, _IDM_LABEL_BATCH_ROWS,
                     tuple(getsource(fn) for fn in (_VerifiedSignalAsset.read, _validate_idm_signals,
                                                    _idm_label_rows, _update_label_digest, _write_idm_labels))))
    except (OSError, TypeError):
        return None


def pseudo_label_dataset(idm,input_root,output_root,*,min_confidence=.75,ffmpeg=None,feature_cache=None):
    """Copy committed media, replace only derived signals/manifest in a disjoint root.

    Future pixels influence only offline targets. Endpoint/missing/low-confidence
    labels remain masked, never treated as expert KEEP. No TEXT_COMMIT inference.
    The IDM scores triplets independently, and only centers with a label tick
    need predictions. feature_cache can point to the same local SQLite file as IDMTrainer.
    """
    if feature_cache is not None:
        model_type = getattr(sys.modules[__name__], 'HiTInverseDynamicsModel')
        if (not isinstance(idm, model_type) or not idm.freeze_vision
            or next(idm.parameters()).device.type not in ('cpu', 'cuda')):
            raise ValueError('IDM feature cache requires frozen vision on CPU or CUDA')
        feature_cache = FrozenIDMFeatures(feature_cache)
    from ..dataset.recorder import digest,write_table,write_json
    if not math.isfinite(min_confidence) or not 0<=min_confidence<=1:raise ValueError('confidence threshold must be in[0,1]')
    source=Path(input_root).resolve();dest=Path(output_root).resolve()
    if source.is_relative_to(dest) or dest.is_relative_to(source):raise ValueError('pseudo output must be separate from input')
    games=list(_discover_games(source));result=[]
    identity = getattr(idm, 'prediction_cache_identity', None)
    model_key = identity() if identity is not None and games else None
    recipe = _idm_prediction_recipe(feature_cache) if model_key is not None else None
    label_recipe = _idm_label_recipe() if recipe is not None else None
    cache_folder = dest.parent/'.idm-predictions'
    for game,root,markers in games:
        from ..dataset.mixed import resolve_game_folder
        target=resolve_game_folder(dest,game)
        if target.exists() and any(target.iterdir()):raise ValueError('pseudo output game root must be empty')
        target.mkdir(parents=True,exist_ok=True)
        with _lock(target), file_sha256_read_session() as cached:
            info=json.loads((root/'meta/info.json').read_text(encoding='utf8'));info['labeler_version']='idm-action';write_json(target/'meta/info.json',info)
            if (root/'meta/tasks.parquet').exists():shutil.copy2(root/'meta/tasks.parquet',target/'meta/tasks.parquet')
            for eid,marker in markers:
                verified_source = _VerifiedSignalAsset(root, eid, marker)
                checksum = verified_source.checksum
                replay=ReplayEnv(root,eid,ffmpeg=ffmpeg,_marker=marker,_signal_checksum=checksum,
                                 _reuse_video_digest=True,_video_digest_read_only=True,_cached_file_digest=cached)
                if replay.source_kind!='video_import':raise ValueError('pseudo labeling expects video-unlabeled-v1 imports')
                if getattr(idm,'action_profile',replay.meta.profile)!=replay.meta.profile:raise ValueError('IDM and video action profiles differ')
                assets = json.loads(replay.marker['assets_json'])
                signal_asset = f'signals/{eid}.parquet'
                media = (assets[f'videos/screen/{eid}.mp4'], assets[f'frames/screen/{eid}.parquet'])
                if recipe is not None:
                    decoder = Path(replay.ffmpeg).resolve()
                    pin = (str(decoder), video_tool_digest(decoder))
                    prediction_recipe = (recipe, model_key, pin, replay.indexed_video)
                label_hit = label_key = None
                if label_recipe is not None:
                    label_cache_path = prediction_cache_path(cache_folder, replay.root, eid)
                    # The verified file SHA pins every decision and source row.
                    label_key = hashlib.sha256(repr((
                        'idm-labels-source-v2', prediction_recipe, media, checksum,
                        float(min_confidence), label_recipe,
                    )).encode()).hexdigest()
                    label_hit = read_verified_labels(label_cache_path, label_key)
                label_hit_used = label_hit is not None
                if not label_hit_used:
                    signals = verified_source.read()
                    _validate_idm_signals(signals)
                    total = signals.num_rows
                    cache_key = None
                    if recipe is not None:
                        cache_key = hashlib.sha256(repr((
                            'idm-predictions-v3', *prediction_recipe,
                            _idm_decision_key(signals['decision_ns'], checksum), *media,
                        )).encode()).hexdigest()
                del verified_source
                stage = target/'.pending'/eid
                stage.mkdir(parents=True, exist_ok=False)
                label_path = stage/signal_asset
                if not label_hit_used:
                    kept, expected_rows = _write_idm_labels(
                        label_path, idm, replay, signals, min_confidence,
                        cache_folder=cache_folder, cache_key=cache_key, feature_cache=feature_cache,
                    )
                    del signals
                else:
                    total, kept, payload, label_digest = label_hit
                    label_path.parent.mkdir(parents=True, exist_ok=True)
                    with label_path.open('xb') as output:
                        output.write(payload)
                        output.flush()
                        os.fsync(output.fileno())
                    del payload, label_hit
                    if digest(label_path) != label_digest:
                        raise ValueError('derived signals checksum mismatch')
                for rel, expected in assets.items():
                    if rel == signal_asset:
                        continue
                    out = stage/rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(root/rel, out)
                    # Replay already verified the committed asset bytes and frame index.
                    if digest(out) != expected:
                        raise ValueError('copied asset checksum mismatch: '+rel)
                assets[signal_asset] = label_digest if label_hit_used else digest(label_path)
                marker = dict(replay.marker)
                marker['assets_json'] = json.dumps(assets)
                provenance = dict(labeler_version='idm-action', min_confidence=min_confidence,
                                  accepted=kept, total=total)
                if isinstance(model_key, str) and len(model_key) == 64 and all(c in '0123456789abcdef' for c in model_key):
                    provenance['model_sha256'] = model_key
                marker['pseudo_json'] = json.dumps(provenance)
                if not label_hit_used:
                    verified = _VerifiedSignalAsset(stage, eid, marker)
                    saved_signals = verified.read()
                    saved_rows = hashlib.sha256()
                    for batch in saved_signals.to_batches(max_chunksize=_IDM_LABEL_BATCH_ROWS):
                        _update_label_digest(saved_rows, batch.to_pylist())
                    if saved_signals.num_rows != total or saved_rows.digest() != expected_rows:
                        raise ValueError('derived signals round-trip mismatch')
                    if label_key is not None:
                        remember_verified_labels(label_cache_path, cache_key, label_key, total, kept,
                                                 verified.content, verified.checksum)
                    del saved_signals, verified
                p = stage/'episode.parquet'
                write_table(p, [marker])
                for rel in assets:
                    out=target/rel;out.parent.mkdir(parents=True,exist_ok=True);os.replace(stage/rel,out)
                final=target/'meta/episodes'/f'{eid}.parquet';final.parent.mkdir(parents=True,exist_ok=True);os.replace(p,final)
                result.append(dict(game=game,episode_id=eid,accepted=kept,total=total))
                for directory in sorted((p for p in stage.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
                    if not any(directory.iterdir()):directory.rmdir()
                if not any(stage.iterdir()):stage.rmdir()
    return result
