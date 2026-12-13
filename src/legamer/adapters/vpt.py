"""Own-HiT offline pretraining/IDM. Importing this module never imports torch.

IDM may see the next frame to infer OFFLINE targets, never policy observations.
Softmax confidence is uncalibrated; pseudo labels are not expert demonstrations.
TEXT_COMMIT is intentionally unsupported: pixels cannot recover arbitrary text.
"""
from pathlib import Path
from dataclasses import asdict
from collections import OrderedDict, deque
import json,os,shutil,sys,math
import numpy as np
from ..core.codec import ActionStep,MOTION
from .checkpoint_io import save_checkpoint_atomic
from .optimizer_step import optimizer_step
from ..dataset.mixed import _discover_games,discover_game_roots,filter_idle_ticks
from ..dataset.replay import ReplayEnv,_ArrowRows,_episode_markers,_read_verified_signals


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
    payload=torch.load(path,map_location='cpu',weights_only=True)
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
    def __init__(self,data_root,*,split='train',ffmpeg=None,seed=0):
        if isinstance(data_root, (str, Path)):
            roots = ((root, markers) for _, root, markers in _discover_games(data_root))
        else:
            roots = ((Path(root), _episode_markers(root)) for root in dict(data_root).values())
        self.episodes=[];self.ffmpeg=ffmpeg;self.rng=np.random.default_rng(seed)
        for root, markers in roots:
            for eid, marker in markers:
                if json.loads(marker['meta_json'])['split']==split:self.episodes.append((root,eid))
        if not self.episodes:raise ValueError('no video episodes in requested split')
        self.iterator=self._iterate()
    def _iterate(self):
        while True:
            for j in self.rng.permutation(len(self.episodes)):
                root,eid=self.episodes[int(j)];stream=ReplayEnv(root,eid,ffmpeg=self.ffmpeg).observations()
                try:
                    for obs in stream:yield obs.image
                finally:stream.close()
    def batch(self,n):return [next(self.iterator) for _ in range(n)]
    def close(self):self.iterator.close()


class VisionPretrainer:
    def __init__(self,data_root,*,dim=768,device='cpu',batch_size=4,lr=3e-4,resume_vision=None,resume_policy_vision=None,split='train',seed=0,ffmpeg=None):
        import torch
        from .hnets import LearnedHiTPrecisionBridge
        if type(batch_size) is not int or batch_size<1:raise ValueError('positive batch size required')
        self.dim=int(dim);self.device=torch.device(device);self.batch_size=batch_size
        self.vision=LearnedHiTPrecisionBridge(self.dim).to(self.device)
        if resume_vision is not None and resume_policy_vision is not None:raise ValueError('choose one vision initialization')
        if resume_vision is not None:load_vision_checkpoint(self.vision,resume_vision)
        if resume_policy_vision is not None:load_policy_vision(self.vision,resume_policy_vision)
        self.frames=_Frames(data_root,split=split,ffmpeg=ffmpeg,seed=seed)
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
                x=torch.as_tensor(batch.copy(),device=self.device,dtype=torch.float32)/255
                losses.append(self.vision.reconstruction_loss(x,weight=1.)['loss']*len(batch)/len(frames))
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
            self.head=nn.Sequential(nn.Linear(1602,256),nn.GELU(),nn.Linear(256,33+33+3+63*4))
            self.register_buffer('command_support',torch.ones(63,dtype=torch.bool))
        def train(self,mode=True):
            super().train(mode)
            if self.freeze_vision:self.vision.eval()
            return self
        def forward(self,frames,dt_seconds=None):
            if frames.ndim!=5 or frames.shape[1:3]!=(3,3):raise ValueError('expected B,T=3,C=3,H,W')
            b=frames.size(0);flat=frames.reshape(-1,*frames.shape[2:]);prev=torch.stack([frames[:,0],frames[:,0],frames[:,1]],1).reshape_as(flat)
            query=frames.new_zeros(b*3,15)
            features,_=self.vision.encode_with_skips(self.vision.priors(flat,prev),query)
            pooled=torch.cat([features.mean((-2,-1)),features.amax((-2,-1))],-1).reshape(b,3,320)
            dt=frames.new_full((b,2),.05) if dt_seconds is None else torch.as_tensor(dt_seconds,device=frames.device,dtype=frames.dtype).reshape(b,2)
            if not torch.isfinite(dt).all() or (dt<=0).any():raise ValueError('positive finite frame deltas required')
            x=torch.cat([pooled.flatten(1),pooled[:,1]-pooled[:,0],pooled[:,2]-pooled[:,1],dt],-1)
            out=self.head(x);return dict(dx=out[:,:33],dy=out[:,33:66],wheel=out[:,66:69],commands=out[:,69:].reshape(b,63,4))
        def predict_step(self,frames_prev_curr_next,*,dt_seconds=None):
            array=np.asarray(frames_prev_curr_next)
            if array.ndim!=4 or array.shape[:2]!=(3,3):raise ValueError('expected three uint8 CHW frames')
            device=next(self.parameters()).device;was=self.training;self.eval()
            try:
                with torch.no_grad(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    x=torch.as_tensor(array.copy(),device=device,dtype=torch.float32)[None]/255
                    out=self(x,dt_seconds)
                    probs={k:v.float().softmax(-1) for k,v in out.items()};codes={k:v.argmax(-1) for k,v in probs.items()}
                    confidence=min(float(probs[k].amax(-1).amin()) for k in ('dx','dy','wheel'))
                    if self.command_support.any():confidence=min(confidence,float(probs['commands'][:,self.command_support].amax(-1).amin()))
                    commands=codes['commands'][0].masked_fill(~self.command_support,0)
                    action=ActionStep('idm',0,dx=int(codes['dx'][0]),dy=int(codes['dy'][0]),wheel_y=int(codes['wheel'][0])-1,commands=tuple(commands.tolist()))
                    return action,confidence
            finally:self.train(was)
    globals()[name]=HiTInverseDynamicsModel
    return HiTInverseDynamicsModel


class IDMTrainer:
    def __init__(self,data_root,*,dim=768,device='cpu',vision_checkpoint=None,freeze_vision=True,lr=3e-4,keep_idle_ratio=.05,seed=0,split='train',ffmpeg=None,cache_bytes=128*1024*1024):
        import torch
        from ..dataset.window import LeGamerWindowDataset
        cls=__getattr__('HiTInverseDynamicsModel') if 'HiTInverseDynamicsModel' not in globals() else globals()['HiTInverseDynamicsModel']
        self.model=cls(dim,vision_checkpoint=vision_checkpoint,freeze_vision=freeze_vision).to(device)
        self.device=torch.device(device);self.rng=np.random.default_rng(seed);self.refs=[];self.datasets={};profiles=set();support=np.zeros(63,bool)
        roots=discover_game_roots(data_root) if isinstance(data_root,(str,Path)) else dict(data_root)
        for game,root in roots.items():
            ds=LeGamerWindowDataset(root,split=split,ffmpeg=ffmpeg,cache_bytes=cache_bytes);self.datasets[game]=ds
            for eid,ep in ds.episodes.items():
                frames=ep['replay'].frames
                times=np.array([f['available_ns'] for f in frames])
                label_times = np.empty(len(ep['signals']), dtype=np.int64)
                binding_runs = np.empty(len(label_times), dtype=np.intp)
                previous_binding = None
                run = 0
                for tick, signal in enumerate(ep['signals']):
                    binding = (signal.get('input_epoch'), signal.get('control_source'))
                    if binding != previous_binding:
                        run += 1
                        previous_binding = binding
                    label_times[tick] = signal['decision_ns']
                    binding_runs[tick] = run
                def add_reference(row, action, _active):
                    # Do not self-train IDM on its pseudo labels.
                    if row['labeler_version'] not in ('raw-v1','window-labeled-v1'):
                        return
                    if action.text is not None or action.kind!='STATE':
                        return
                    i=int(np.searchsorted(times,row['decision_ns'],side='right')-1)
                    if 0<i<len(frames)-1:
                        lo=max(0,int(np.searchsorted(label_times,frames[i-1]['available_ns'],side='right')-1))
                        hi=int(np.searchsorted(label_times,frames[i+1]['available_ns'],side='right'))
                        # The target tick is inside [lo, hi), so one run must cover both ends.
                        if binding_runs[lo] != binding_runs[hi - 1]:
                            return
                        mask = tuple(row.get('supported',(True,)+(False,)*62))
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
    def train_step(self):
        import torch
        from torch.nn import functional as F
        game,eid,i,target,support=self.refs[int(self.rng.integers(len(self.refs)))];ds=self.datasets[game];frames=ds.episodes[eid]['replay'].frames
        images=np.stack([ds.frame_image(eid,frames[j]['frame_id']) for j in (i-1,i,i+1)])
        dt=[(frames[i]['available_ns']-frames[i-1]['available_ns'])/1e9,(frames[i+1]['available_ns']-frames[i]['available_ns'])/1e9]
        self.model.train();self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type,dtype=torch.float16,enabled=self.device.type=='cuda'):
            x=torch.as_tensor(images.copy(),device=self.device,dtype=torch.float32)[None]/255;out=self.model(x,dt)
            loss=F.cross_entropy(out['dx'].float(),torch.tensor([target.dx],device=self.device))+F.cross_entropy(out['dy'].float(),torch.tensor([target.dy],device=self.device))
            loss+=F.cross_entropy(out['wheel'].float(),torch.tensor([target.wheel_y+1],device=self.device))
            channel_loss=F.cross_entropy(out['commands'].float().reshape(-1,4),torch.tensor(target.commands,device=self.device),reduction='none')
            mask=torch.tensor(support,device=self.device);loss+=(channel_loss*mask).sum()/mask.sum().clamp_min(1)
        return optimizer_step(self.model,self.optimizer,self.scaler,loss,5.)
    def save_checkpoint(self,path):
        return save_checkpoint_atomic(dict(format='legamer-idm-v1',vision_backend='hit_learned',dim=self.model.dim,
                                       freeze_vision=self.model.freeze_vision,action_profile=self.model.action_profile,state_dict={k:v.detach().cpu() for k,v in self.model.state_dict().items()}),path)


def load_idm_checkpoint(path,*,device='cpu'):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('format')!='legamer-idm-v1' or payload.get('vision_backend')!='hit_learned':raise ValueError('invalid IDM checkpoint')
    cls=getattr(sys.modules[__name__],'HiTInverseDynamicsModel');model=cls(payload['dim'],freeze_vision=payload['freeze_vision'],action_profile=payload['action_profile'])
    model.load_state_dict(payload['state_dict'],strict=True);return model.to(device).eval()


def pseudo_label_dataset(idm,input_root,output_root,*,min_confidence=.75,ffmpeg=None):
    """Copy committed media, replace only derived signals/manifest in a disjoint root.

    Future pixels influence only offline targets. Endpoint/missing/low-confidence
    labels remain masked, never treated as expert KEEP. No TEXT_COMMIT inference.
    """
    from ..dataset.recorder import digest,write_table,write_json
    if not math.isfinite(min_confidence) or not 0<=min_confidence<=1:raise ValueError('confidence threshold must be in[0,1]')
    source=Path(input_root).resolve();dest=Path(output_root).resolve()
    if source.is_relative_to(dest) or dest.is_relative_to(source):raise ValueError('pseudo output must be separate from input')
    games=list(_discover_games(source));result=[]
    for game,root,markers in games:
        from ..dataset.mixed import resolve_game_folder
        target=resolve_game_folder(dest,game)
        if target.exists() and any(target.iterdir()):raise ValueError('pseudo output game root must be empty')
        target.mkdir(parents=True,exist_ok=True)
        lock=target/'.writer.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        try:
            info=json.loads((root/'meta/info.json').read_text(encoding='utf8'));info['labeler_version']='idm-pseudo-v1';write_json(target/'meta/info.json',info)
            if (root/'meta/tasks.parquet').exists():shutil.copy2(root/'meta/tasks.parquet',target/'meta/tasks.parquet')
            for eid,marker in markers:
                signals,checksum=_read_verified_signals(root,eid,marker)
                replay=ReplayEnv(root,eid,ffmpeg=ffmpeg,_marker=marker,_signal_checksum=checksum)
                if replay.source_kind!='video_import':raise ValueError('pseudo labeling expects video-unlabeled-v1 imports')
                if getattr(idm,'action_profile',replay.meta.profile)!=replay.meta.profile:raise ValueError('IDM and video action profiles differ')
                signals=signals.to_pylist()
                if any(r['labeler_version']!='video-unlabeled-v1' or r['loss_mask'] for r in signals):raise ValueError('source episode is not unlabeled video')
                stage=target/'.pending'/eid;stage.mkdir(parents=True,exist_ok=False);accepted={};stream=replay.observations();triple=[]
                try:
                    for i,obs in enumerate(stream):
                        triple.append(obs.image)
                        if len(triple)<3:continue
                        center=i-1;f=replay.frames
                        dt=((f[center]['available_ns']-f[center-1]['available_ns'])/1e9,(f[center+1]['available_ns']-f[center]['available_ns'])/1e9)
                        action,confidence=idm.predict_step(np.stack(triple),dt_seconds=dt)
                        if not isinstance(action,ActionStep) or not math.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('invalid IDM prediction')
                        at=f[center]['available_ns'];tick=round(at/50_000_000)
                        # Only a frame exactly aligned with a canonical tick gets a label.
                        if tick<len(signals) and signals[tick]['decision_ns']==at:accepted[tick]=(action,confidence,f[center+1]['available_ns'])
                        triple.pop(0)
                finally:stream.close()
                held=[False]*63;kept=0;pending=deque()
                channel_support=idm.command_support.detach().cpu().tolist() if hasattr(idm,'command_support') else [True]*63
                for row in signals:
                    # Inferred held state is usable only once the future witness
                    # frame of the PREVIOUS prediction is causally available.
                    # Canonical ticks enqueue witnesses in frame availability order.
                    while pending and pending[0][0] <= row['decision_ns']:
                        _, prior = pending.popleft()
                        for c,code in enumerate(prior.commands):
                            if code==1:held[c]=True
                            elif code in (2,3):held[c]=False
                    predicted=accepted.get(row['tick_index']);row.update(labeler_version='idm-pseudo-v1',loss_mask=False,action_json=None,
                                                                        confidence=None,label_available_ns=None,supported=channel_support,held_before=held.copy(),input_state_known=False)
                    if predicted:
                        action,confidence,future_ns=predicted;row['confidence']=confidence;row['label_available_ns']=future_ns
                        if confidence>=min_confidence:
                            action=ActionStep(str(row['tick_index']),row['tick_index']*50,action.dx,action.dy,action.commands,action.wheel_y,action.text,action.kind)
                            row['action_json']=json.dumps(asdict(action));row['loss_mask']=True;row['unsupported_reason']=None;kept+=1
                            pending.append((future_ns,action))
                    if not row['loss_mask']:row['unsupported_reason']='idm_missing_or_low_confidence'
                assets = json.loads(replay.marker['assets_json'])
                signal_asset = f'signals/{eid}.parquet'
                for rel, expected in assets.items():
                    if rel == signal_asset:
                        continue
                    out = stage/rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(root/rel, out)
                    # Replay already verified the source frame pixels and index.
                    if digest(out) != expected:
                        raise ValueError('copied asset checksum mismatch: '+rel)
                write_table(stage/signal_asset, signals)
                assets[signal_asset] = digest(stage/signal_asset)
                marker = dict(replay.marker)
                marker['assets_json'] = json.dumps(assets)
                marker['pseudo_json'] = json.dumps(dict(labeler_version='idm-pseudo-v1',min_confidence=min_confidence,accepted=kept,total=len(signals)))
                saved_signals, _ = _read_verified_signals(stage, eid, marker)
                if saved_signals.num_rows != len(signals) or any(
                    saved != expected for saved, expected in zip(_ArrowRows(saved_signals), signals)
                ):
                    raise ValueError('derived signals round-trip mismatch')
                del saved_signals
                p = stage/'episode.parquet'
                write_table(p, [marker])
                for rel in assets:
                    out=target/rel;out.parent.mkdir(parents=True,exist_ok=True);os.replace(stage/rel,out)
                final=target/'meta/episodes'/f'{eid}.parquet';final.parent.mkdir(parents=True,exist_ok=True);os.replace(p,final)
                result.append(dict(game=game,episode_id=eid,accepted=kept,total=len(signals)))
                for directory in sorted((p for p in stage.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
                    if not any(directory.iterdir()):directory.rmdir()
                if not any(stage.iterdir()):stage.rmdir()
        finally:os.close(fd);lock.unlink()
    return result
