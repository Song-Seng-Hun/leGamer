"""Torch-free causal assembler and episode-local video/action windows."""
import json
from collections import OrderedDict
from dataclasses import fields
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from ..core.codec import ActionState,ActionStep,CHANNELS
from ..core.schema import FrameRecord,ns
from .replay import ReplayEnv,list_episodes,DISTILL_SOURCES


class ObservationAssembler:
    def __init__(self,offsets_ns=(-150_000_000,-100_000_000,-50_000_000,0)):
        if not offsets_ns or any(type(x) is not int or x>0 for x in offsets_ns) or tuple(sorted(set(offsets_ns)))!=tuple(offsets_ns):
            raise ValueError('ordered unique causal offsets required')
        self.offsets_ns=tuple(offsets_ns)

    def assemble(self,episode_id,decision_ns,frames,get_image,*,goal_text='',state=None):
        ns(decision_ns)
        frames=tuple(frames)
        if any(r.episode_id!=episode_id for r in frames): raise ValueError('cross-episode frame candidates')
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
    def __init__(self,root,*,split,horizon=4,cache_bytes=128*1024*1024,ffmpeg=None):
        if split not in ('train','eval') or horizon not in (4,8): raise ValueError('invalid split/horizon')
        self.root=Path(root); self.split=split; self.horizon=horizon
        self.assembler=ObservationAssembler(); self.cache=DecodedFrameCache(cache_bytes)
        self.episodes={}; self.index=[]
        names={f.name for f in fields(FrameRecord)}
        for eid in list_episodes(self.root):
            marker=pq.read_table(self.root/'meta'/'episodes'/f'{eid}.parquet').to_pylist()[0]
            if json.loads(marker['meta_json'])['split']!=split: continue
            replay=ReplayEnv(self.root,eid,ffmpeg=ffmpeg)
            signals=pq.read_table(self.root/'signals'/f'{eid}.parquet').to_pylist()
            if any(r['episode_id']!=eid or r['tick_index']!=i or r['decision_ns']!=replay.meta.start_ns+i*50_000_000 for i,r in enumerate(signals)):
                raise ValueError('invalid signal episode/tick order')
            if replay.source_kind=='window_capture':
                from ..core.window_labels import LABELER_VERSION,CONFIG_ID
                for row in signals:
                    if row['labeler_version']==LABELER_VERSION:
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
            self.index.extend((eid,i) for i in range(len(signals)))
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
        known=window and row.get('labeler_version')=='window-labeled-v1' and row.get('input_state_known') is True
        state=ActionState(profile=episode['replay'].meta.profile,cursor_uv=cursor,cursor_position_valid=cursor_valid,cursor_visible=bool(latest and latest.get('cursor_visible',True)),
                          width=latest.get('client_width',256) if latest else 256,height=latest.get('client_height',256) if latest else 256,held=held,owned=held,
                          supported=tuple(row['supported']) if replay_video else tuple(row['supported']) if known else (False,)*63 if window else (True,)+(False,)*62,
                          kind='SOURCE_MISSING' if window and not known else 'STATE',last_executed=(0.,0.,0.))
        sample=self.assembler.assemble(eid,decision,frames,lambda fid:self.frame_image(eid,fid),
            goal_text=episode['replay'].frames[0]['goal_text'],state=state)
        steps=[]; mask=[]
        for future in range(self.horizon):
            j=tick+future; valid=j<len(episode['signals']) and episode['signals'][j]['decision_ns']<=episode['terminal_ns']
            label=episode['signals'][j] if j<len(episode['signals']) else None
            valid=bool(valid and label['loss_mask'])
            if episode['replay'].source_kind in DISTILL_SOURCES:
                valid=bool(valid and row.get('input_state_known') and label.get('input_epoch')==row.get('input_epoch'))
            if window:valid=bool(valid and known and label.get('input_epoch')==row.get('input_epoch') and label.get('control_source')==row.get('control_source'))
            if valid:
                obj=json.loads(label['action_json']); obj['commands']=tuple(obj['commands']); step=ActionStep(**obj)
            else: step=ActionStep(f'pad-{future}',future*50,kind='PAD')
            steps.append(step); mask.append(valid)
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
