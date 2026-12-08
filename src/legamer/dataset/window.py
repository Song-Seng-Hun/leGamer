"""Torch-free causal assembler and episode-local video/action windows."""
import json
from collections import OrderedDict
from dataclasses import fields
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from ..core.codec import ActionState,ActionStep,CHANNELS
from ..core.schema import FrameRecord,ns
from ..core.action_v2 import ActionStateV2,ActionStepV2,MotionSpec,decode_label
from ..core.action_registry import CHANNEL_TABLE_HASH
from ..core.window_labels import v2_label_config
from .replay import ReplayEnv,list_episodes,DISTILL_SOURCES
from ..core.frame_stack import select_frame_stack,FRAME_PERIOD_NS,resize_frame


class ObservationAssembler:
    def __init__(self,offsets_ns=(-150_000_000,-100_000_000,-50_000_000,0),*,frame_stack=1,frame_size=None):
        if not offsets_ns or any(type(x) is not int or x>0 for x in offsets_ns) or tuple(sorted(set(offsets_ns)))!=tuple(offsets_ns):
            raise ValueError('ordered unique causal offsets required')
        self.offsets_ns=tuple(offsets_ns)
        if frame_stack not in (1,4):raise ValueError('frame_stack must be1 or4')
        self.frame_stack=frame_stack
        self.frame_size=frame_size

    def assemble(self,episode_id,decision_ns,frames,get_image,*,goal_text='',state=None):
        ns(decision_ns)
        frames=tuple(frames)
        if any(r.episode_id!=episode_id for r in frames): raise ValueError('cross-episode frame candidates')
        if self.frame_stack==4:
            eligible=sorted((r for r in frames if r.available_ns<=decision_ns),key=lambda r:(r.available_ns,r.frame_seq))
            if not eligible:raise ValueError('no causally available frame')
            # A target/window transition starts a fresh temporal episode.
            start=len(eligible)-1
            while start and eligible[start-1].target_version==eligible[-1].target_version:start-=1
            rows,requested,targets,pad=select_frame_stack(eligible[start:],decision_ns)
            images=[resize_frame(get_image(r.frame_id),self.frame_size) for r in rows]
            if any(x.dtype!=np.uint8 or x.ndim!=3 or x.shape[0]!=3 or x.shape!=images[0].shape for x in images):raise ValueError('matching uint8 CHW frames required')
            return dict(episode_id=episode_id,decision_ns=decision_ns,images=np.stack(images),frame_ids=tuple(r.frame_id for r in rows),
                        frame_pad_mask=np.array(pad,dtype=bool),frame_age_ns=np.array([t-r.capture_ns for t,r in zip(targets,rows)],dtype=np.int64),
                        frame_available_ns=tuple(r.available_ns for r in rows),frame_capture_ns=tuple(r.capture_ns for r in rows),
                        frame_target_versions=tuple(r.target_version for r in rows),target_version=rows[-1].target_version,
                        frame_requested_ns=requested,frame_sample_ns=targets,frame_period_ns=FRAME_PERIOD_NS,frame_stack=4,
                        goal_text=goal_text,state=state or ActionState(supported=(True,)+(False,)*62))
        ordered=sorted(frames,key=lambda r:(r.available_ns,r.frame_seq))
        images=[]; ids=[]; pad=[]; age=[]; available=[]; versions=[]; previous=None;image_shape=None
        for delta in self.offsets_ns:
            target=decision_ns+delta
            eligible=[r for r in ordered if r.available_ns<=target and r.available_ns<=decision_ns]
            if not eligible:
                images.append(None); ids.append(None); pad.append(True); age.append(-1);available.append(-1);versions.append(None)
            else:
                r=eligible[-1]
                image=get_image(r.frame_id)
                if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[0]!=3: raise ValueError('uint8 CHW screen required')
                if image_shape is not None and image.shape!=image_shape:raise ValueError('mixed frame shapes require a new observation window')
                image_shape=image.shape
                images.append(image); ids.append(r.frame_id); pad.append(r.frame_id==previous)
                age.append(target-r.capture_ns);available.append(r.available_ns);versions.append(r.target_version); previous=r.frame_id
        images=[np.zeros(image_shape or (3,256,256),np.uint8) if image is None else image for image in images]
        return dict(episode_id=episode_id,decision_ns=decision_ns,images=np.stack(images),frame_ids=tuple(ids),
                    frame_pad_mask=np.array(pad,dtype=bool),frame_age_ns=np.array(age,dtype=np.int64),
                    goal_text=goal_text,state=state or ActionState(supported=(True,)+(False,)*62),
                    target_version=eligible[-1].target_version if eligible else '',frame_available_ns=tuple(available),frame_target_versions=tuple(versions))


class DecodedFrameCache:
    def __init__(self,budget=128*1024*1024):
        if type(budget) is not int or budget<1: raise ValueError('positive cache byte budget required')
        self.budget=budget; self.items=OrderedDict(); self.bytes_used=0; self.decoder_opens=0

    def get(self,key):
        image=self.items.get(key)
        if image is not None: self.items.move_to_end(key)
        return image

    def put(self,key,image):
        if key in self.items: self.bytes_used-=self.items.pop(key).nbytes
        if image.nbytes>self.budget: return
        while self.bytes_used+image.nbytes>self.budget:
            _,old=self.items.popitem(last=False); self.bytes_used-=old.nbytes
        image.setflags(write=False)
        self.items[key]=image; self.bytes_used+=image.nbytes


class LeGamerWindowDataset:
    """One sample per recorded canonical tick; optional media is not auto-enabled.

    Episode-local decode is sequential on a cache miss, then reused under an LRU
    byte bound. This Step2 does not claim indexed random seek for very long media.
    """
    def __init__(self,root,*,split,horizon=4,cache_bytes=128*1024*1024,ffmpeg=None,frame_stack=1,tick_stride_range=(1,1),seed=0,frame_size=(256,256),action_format='action-v1'):
        if split not in ('train','eval') or horizon not in (4,8): raise ValueError('invalid split/horizon')
        if action_format not in ('action-v1','action-v2'):raise ValueError('unknown dataset action format')
        self.action_format=action_format;self.is_v2=action_format=='action-v2'
        info=json.loads((Path(root)/'meta/info.json').read_text(encoding='utf8'))
        if info.get('action_format','action-v1')!=action_format:raise ValueError('dataset action format mismatch; v1 policy requires v1 data until Step B')
        from ..core.deployment import DeploymentContract
        self.deployment_contract=DeploymentContract.from_dict(info['deployment_contract']) if info.get('deployment_contract') is not None else None
        if self.deployment_contract is not None and (not self.is_v2 or tuple(frame_size)!=self.deployment_contract.frame_size or frame_stack!=4):raise ValueError('dataset deployment spatial/format mismatch')
        self.motion=None;self.label_config_id=None
        if self.is_v2:
            values=dict(info['compiler_config']['motion']);values['axis_range']=tuple(values['axis_range']);self.motion=MotionSpec(**values)
            config=v2_label_config(self.motion);self.label_config_id=__import__('hashlib').sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            if info.get('schema_version')!='0.5' or info.get('compiler_config_id')!=self.label_config_id:raise ValueError('unknown v2 dataset compiler')
        if self.deployment_contract is not None:
            c=self.deployment_contract
            if self.motion!=c.motion or info.get('profile')!=c.action_profile or info.get('video_profile')!=c.recording_encoding or info.get('crf')!=c.recording_crf:raise ValueError('dataset deployment motion/profile/transport mismatch')
        self.root=Path(root); self.split=split; self.horizon=horizon
        self.assembler=ObservationAssembler(frame_stack=frame_stack,frame_size=frame_size if frame_stack==4 else None); self.cache=DecodedFrameCache(cache_bytes)
        if len(tick_stride_range)!=2 or any(type(x) is not int or x<1 for x in tick_stride_range) or tick_stride_range[1]<tick_stride_range[0]:raise ValueError('ordered positive tick stride range required')
        self.tick_stride_range=tuple(tick_stride_range);rng=np.random.default_rng(seed);self.tick_dt={}
        self.episodes={}; self.index=[]
        names={f.name for f in fields(FrameRecord)}
        for eid in list_episodes(self.root):
            marker=pq.read_table(self.root/'meta'/'episodes'/f'{eid}.parquet').to_pylist()[0]
            if json.loads(marker['meta_json'])['split']!=split: continue
            replay=ReplayEnv(self.root,eid,ffmpeg=ffmpeg)
            if self.deployment_contract is not None:
                capture=json.loads(marker['capture_json'])
                self.deployment_contract.match(capture.get('deployment_contract'))
                target=capture.get('capture_target','window_client')
                if target!=self.deployment_contract.capture_target:raise ValueError('dataset capture target mismatch')
            signals=pq.read_table(self.root/'signals'/f'{eid}.parquet').to_pylist()
            if any(r['episode_id']!=eid or r['tick_index']!=i or r['decision_ns']!=replay.meta.start_ns+i*50_000_000 for i,r in enumerate(signals)):
                raise ValueError('invalid signal episode/tick order')
            if replay.source_kind=='window_capture':
                from ..core.window_labels import LABELER_VERSION,CONFIG_ID
                for row in signals:
                    if self.is_v2:
                        if row['labeler_version']!='window-labeled-v2' or row.get('action_format')!='action-v2' or row.get('channel_table_hash')!=CHANNEL_TABLE_HASH or row.get('compiler_config_id')!=self.label_config_id:raise ValueError('v2 window label contract mismatch')
                        if len(row.get('supported',()))!=112 or any(type(x) is not bool for x in row['supported']):raise ValueError('v2 supported mask mismatch')
                        if len(row.get('held_before',()))!=112 or any(type(x) is not bool for x in row['held_before']):raise ValueError('v2 held state mismatch')
                        if row['loss_mask'] and not row.get('input_state_known'):raise ValueError('v2 label without observed state')
                    elif row['labeler_version']==LABELER_VERSION:
                        if row.get('compiler_config_id')!=CONFIG_ID:raise ValueError('unknown window label compiler')
                        if len(row.get('supported',()))!=63 or any(type(x) is not bool for x in row['supported']):raise ValueError('invalid supported mask')
                        if row['loss_mask'] and not row.get('input_state_known'):raise ValueError('label without causal held state')
                    elif row['labeler_version']!='window-unlabeled-v1':raise ValueError('unknown window label version')
            if replay.source_kind=='video_import':
                for row in signals:
                    if row['labeler_version'] not in ('video-unlabeled-v1','idm-pseudo-v1'):raise ValueError('unknown video label version')
                    if len(row.get('supported',()))!=63 or any(type(v) is not bool for v in row['supported']):raise ValueError('invalid video support mask')
                    if row['loss_mask'] and (row['labeler_version']!='idm-pseudo-v1' or not row.get('action_json')):raise ValueError('unlabeled video cannot supervise actions')
            if replay.source_kind=='lumine2_import':
                for row in signals:
                    if row['labeler_version']!='lumine2-raw-v1' or len(row.get('supported',()))!=63:
                        raise ValueError('invalid Lumine2 label contract')
                    if row['loss_mask'] and (not row.get('input_state_known') or not row.get('action_json')):
                        raise ValueError('Lumine2 action missing causal state')
            if replay.source_kind in DISTILL_SOURCES:
                for row in signals:
                    if row['labeler_version']!='lumine2-distill-v1' or len(row.get('supported',()))!=63:
                        raise ValueError('invalid distillation label contract')
                    if row['loss_mask'] and (not row.get('input_state_known') or not row.get('action_json')):
                        raise ValueError('distillation label missing state/action')
            if replay.source_kind=='teacher_adapter':
                for row in signals:
                    if row['labeler_version']!='teacher-adapter-v1' or len(row.get('supported',()))!=63:raise ValueError('invalid teacher label contract')
                    if row['loss_mask'] and not row.get('action_json'):raise ValueError('teacher action missing')
            terminal=replay.meta.end_ns
            for frame,outcome in zip(replay.frames,replay.outcomes):
                if outcome['task_done']:
                    terminal=replay.raw[frame['event_stop']-1].occurred_ns if frame['event_stop'] else frame['available_ns']
                    break
            self.episodes[eid]=dict(replay=replay,signals=signals,terminal_ns=terminal,
                frame_records=tuple(FrameRecord(**{k:r[k] for k in names}) for r in replay.frames),
                image_index={r['frame_id']:i for i,r in enumerate(replay.frames)})
            tick=0;previous=None
            while tick<len(signals):
                if frame_stack==1 or any(r['available_ns']<=signals[tick]['decision_ns'] for r in replay.frames):
                    self.index.append((eid,tick));self.tick_dt[eid,tick]=FRAME_PERIOD_NS if previous is None else signals[tick]['decision_ns']-signals[previous]['decision_ns'];previous=tick
                tick+=int(rng.integers(tick_stride_range[0],tick_stride_range[1]+1))
        self.episode_ids=list(self.episodes)
        if not self.index: raise ValueError('no episodes in requested split')

    def __len__(self): return len(self.index)

    def frame_image(self,eid,frame_id):
        episode=self.episodes[eid]; index=episode['image_index'][frame_id]
        key=(eid,index); image=self.cache.get(key)
        if image is not None: return image
        self.cache.decoder_opens+=1; selected=None
        for i,obs in enumerate(episode['replay'].observations()):
            self.cache.put((eid,i),obs.image)
            if i==index: selected=obs.image
        if selected is None: raise ValueError('missing decoded frame')
        return selected

    def __getitem__(self,index):
        eid,tick=self.index[index]; episode=self.episodes[eid]; row=episode['signals'][tick]
        frames=episode['frame_records']; decision=row['decision_ns']
        eligible=[r for r in episode['replay'].frames if r['available_ns']<=decision]
        latest=eligible[-1] if eligible else None
        cursor_valid=bool(latest and latest.get('cursor_valid',True))
        cursor=(latest['cursor_u'],latest['cursor_v']) if cursor_valid else (0.,0.)
        held=tuple(row['held_before'])
        window=episode['replay'].source_kind=='window_capture'
        replay_video=episode['replay'].source_kind in ('video_import','teacher_adapter','lumine2_import')+DISTILL_SOURCES
        known=window and row.get('labeler_version')==('window-labeled-v2' if self.is_v2 else 'window-labeled-v1') and row.get('input_state_known') is True
        state_type=ActionStateV2 if self.is_v2 else ActionState
        state=state_type(profile=episode['replay'].meta.profile,cursor_uv=cursor,cursor_position_valid=cursor_valid,cursor_visible=bool(latest and latest.get('cursor_visible',True)),
                          width=latest.get('client_width',256) if latest else 256,height=latest.get('client_height',256) if latest else 256,held=held,owned=(False,)*112 if self.is_v2 else held,
                          supported=(False,)*112 if self.is_v2 else tuple(row['supported']) if replay_video else tuple(row['supported']) if known else (False,)*(112 if self.is_v2 else 63) if window else (True,)+(False,)*62,
                          kind='SOURCE_MISSING' if window and not known else 'STATE',last_executed=(0.,0.,0.),dt=self.tick_dt[eid,tick]/1e9)
        committed=None
        if self.is_v2 and tick>0:
            prior=episode['signals'][tick-1]
            if prior['loss_mask'] and prior['decision_ns']+FRAME_PERIOD_NS<=decision and prior.get('input_epoch')==row.get('input_epoch') and prior.get('control_source')==row.get('control_source'):
                committed,_=decode_label(prior['action_json'])
                from dataclasses import replace
                state=replace(state,last_executed=(committed.dx,committed.dy,committed.wheel_y))
        sample=self.assembler.assemble(eid,decision,frames,lambda fid:self.frame_image(eid,fid),
            goal_text=episode['replay'].frames[0]['goal_text'],state=state)
        if self.deployment_contract is not None:
            from ..core.deployment import format_goal
            sample['goal_text'],sample['goal_source']=format_goal(sample['goal_text'])
            sample['deployment_contract']=self.deployment_contract.to_dict()
        steps=[]; mask=[];channel_masks=[];actuator_caps=[]
        for future in range(self.horizon):
            j=tick+future; valid=j<len(episode['signals']) and episode['signals'][j]['decision_ns']<=episode['terminal_ns']
            label=episode['signals'][j] if j<len(episode['signals']) else None
            valid=bool(valid and label['loss_mask'])
            if episode['replay'].source_kind in DISTILL_SOURCES:
                valid=bool(valid and row.get('input_state_known') and label.get('input_epoch')==row.get('input_epoch'))
            if window:valid=bool(valid and known and label.get('input_epoch')==row.get('input_epoch') and label.get('control_source')==row.get('control_source'))
            if valid:
                if self.is_v2:
                    step,carrier=decode_label(label['action_json'])
                    if carrier.motion!=self.motion or carrier.observed_label_mask!=tuple(label['supported']):raise ValueError('v2 label metadata mismatch')
                else:
                    obj=json.loads(label['action_json']); obj['commands']=tuple(obj['commands']); step=ActionStep(**obj)
            else: step=(ActionStepV2 if self.is_v2 else ActionStep)(f'pad-{future}',future*50,kind='PAD')
            if self.is_v2:
                channel_masks.append(carrier.observed_label_mask if valid else (False,)*112)
                actuator_caps.append(carrier.actuator_capabilities if valid else None)
            steps.append(step); mask.append(valid)
        if self.is_v2:sample.update(action_format='action-v2',motion=self.motion,channel_table_hash=CHANNEL_TABLE_HASH,channel_label_mask=tuple(channel_masks),actuator_capabilities=tuple(actuator_caps),observation_supported=tuple(row['supported']),ownership_observed=False)
        if self.is_v2 and 'pen_state_json' in row:
            from ..core.action_devices import PenValues,bits,NO_PEN
            if type(row.get('pen_state_available_ns')) is not int or not 0<=row['pen_state_available_ns']<=decision:raise ValueError('noncausal pen observation')
            sample['pen_state']=PenValues.from_dict(json.loads(row['pen_state_json'])).to_dict()
            sample['pen_observation_mask']=bits(tuple(row['pen_observation_mask']),8)
            sample['pen_target_steps']=tuple(PenValues.from_dict(json.loads(episode['signals'][tick+i]['pen_target_json'])).to_dict() if ok else PenValues().to_dict() for i,ok in enumerate(mask))
            sample['pen_label_mask']=tuple(bits(tuple(episode['signals'][tick+i]['pen_label_mask']),8) if ok else NO_PEN for i,ok in enumerate(mask))
        sample['committed_step']=committed
        sample['observation_capture_ns']=sample['frame_capture_ns'][-1] if 'frame_capture_ns' in sample else decision
        sample.update(control_source=row.get('control_source','demo'),input_epoch=row.get('input_epoch',0),target_steps=tuple(steps),action_loss_mask=np.array(mask,dtype=bool),split=self.split)
        return sample

    def compute_stats(self,destination=None):
        if self.split!='train': raise ValueError('normalization statistics require train split')
        sums=np.zeros(3,np.float64); squared=sums.copy(); pixels=0; count=0
        for eid in self.episode_ids:
            replay=self.episodes[eid]['replay']
            for obs in replay.observations():
                x=obs.image.astype(np.float64)/255.
                sums+=x.sum((1,2)); squared+=(x*x).sum((1,2)); pixels+=x.shape[1]*x.shape[2]; count+=1
        mean=sums/pixels; std=np.sqrt(np.maximum(0,squared/pixels-mean*mean))
        result=dict(split='train',episode_ids=self.episode_ids,frame_count=count,mean=mean.tolist(),std=std.tolist(),scale=255)
        if destination is not None:
            p=Path(destination); p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
        return result
