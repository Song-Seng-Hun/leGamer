"""Torch-free causal assembler and episode-local video/action windows."""
import json
from array import array
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from operator import index as integer_index
from pathlib import Path
import numpy as np
from ..core.codec import ActionState,ActionStep,CHANNELS
from ..core.schema import ns
from ..core.action_v2 import ActionStateV2,ActionStepV2,MotionSpec,motion_config_kwargs
from .action_labels import decode_training_label
from ..core.action_registry import CHANNEL_TABLE_HASH
from ..core.window_labels import label_config_id, v2_label_config
from .replay import ReplayEnv,DISTILL_SOURCES,_ArrowRows,_episode_markers,_read_verified_signals
from ..core.frame_stack import FrameTimeIndex,select_frame_stack,FRAME_PERIOD_NS,resize_frame


class ObservationAssembler:
    def __init__(self,offsets_ns=(-150_000_000,-100_000_000,-50_000_000,0),*,frame_stack=1,frame_size=None):
        if not offsets_ns or any(type(x) is not int or x>0 for x in offsets_ns) or tuple(sorted(set(offsets_ns)))!=tuple(offsets_ns):
            raise ValueError('ordered unique causal offsets required')
        self.offsets_ns=tuple(offsets_ns)
        if frame_stack not in (1,4):raise ValueError('frame_stack must be1 or4')
        self.frame_stack=frame_stack
        self.frame_size=frame_size

    def assemble(self,episode_id,decision_ns,frames,get_image,*,goal_text='',state=None,_stack_images=np.stack):
        ns(decision_ns)
        index = frames if isinstance(frames, FrameTimeIndex) else FrameTimeIndex(episode_id, frames)
        if index.episode_id!=episode_id:raise ValueError('cross-episode frame candidates')
        if self.frame_stack==4:
            rows,requested,targets,pad=select_frame_stack(index,decision_ns)
            images=[resize_frame(get_image(r.frame_id),self.frame_size) for r in rows]
            if any(x.dtype!=np.uint8 or x.ndim!=3 or x.shape[0]!=3 or x.shape!=images[0].shape for x in images):raise ValueError('matching uint8 CHW frames required')
            return dict(episode_id=episode_id,decision_ns=decision_ns,images=_stack_images(images),frame_ids=tuple(r.frame_id for r in rows),
                        frame_pad_mask=np.array(pad,dtype=bool),frame_age_ns=np.array([t-r.capture_ns for t,r in zip(targets,rows)],dtype=np.int64),
                        frame_available_ns=tuple(r.available_ns for r in rows),frame_capture_ns=tuple(r.capture_ns for r in rows),
                        frame_target_versions=tuple(r.target_version for r in rows),target_version=rows[-1].target_version,
                        frame_requested_ns=requested,frame_sample_ns=targets,frame_period_ns=FRAME_PERIOD_NS,frame_stack=4,
                        goal_text=goal_text,state=state or ActionState(supported=(True,)+(False,)*62))
        targets = tuple(decision_ns+delta for delta in self.offsets_ns)
        positions = index.asof(tuple(max(-1, target) for target in targets))
        images=[]; ids=[]; pad=[]; age=[]; available=[]; versions=[]; previous=None;image_shape=None
        for target, position in zip(targets, positions):
            if position<0:
                images.append(None); ids.append(None); pad.append(True); age.append(-1);available.append(-1);versions.append(None)
            else:
                r=index.rows[position]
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
                    target_version=versions[-1] if ids[-1] is not None else '',frame_available_ns=tuple(available),frame_target_versions=tuple(versions))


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


def _unpack_mask(packed):
    return tuple(np.unpackbits(packed).view(np.bool_).tolist())


class _TickIndex(Sequence):
    """Selected ticks per episode, ordered exactly as in the source split."""

    def __init__(self, episode_ticks):
        self.episodes = tuple(episode_ticks)
        self.ticks = tuple(episode_ticks.values())
        self.episode_number = {eid: i for i, eid in enumerate(self.episodes)}
        starts = [0]
        for ticks in self.ticks:
            starts.append(starts[-1] + len(ticks))
        self.starts = tuple(starts)

    def __len__(self):
        return self.starts[-1]

    def __iter__(self):
        return ((eid, tick) for eid, ticks in zip(self.episodes, self.ticks) for tick in ticks)

    def __getitem__(self, position):
        if isinstance(position, slice):
            return [self[i] for i in range(*position.indices(len(self)))]
        position = integer_index(position)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError('tick index out of range')
        episode = bisect_right(self.starts, position) - 1
        return self.episodes[episode], self.ticks[episode][position - self.starts[episode]]

    def __eq__(self, other):
        if isinstance(other, _TickIndex):
            return self.episodes == other.episodes and self.ticks == other.ticks
        if isinstance(other, list):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return NotImplemented


class _TickMap(Mapping):
    """Reverse positions or sample durations, backed by a shared tick index."""

    def __init__(self, index, *, durations=False):
        self.index = index
        self.durations = durations

    def __len__(self):
        return len(self.index)

    def __iter__(self):
        return iter(self.index)

    def __getitem__(self, key):
        eid, tick = key
        episode = self.index.episode_number[eid]
        ticks = self.index.ticks[episode]
        offset = bisect_left(ticks, tick)
        if offset == len(ticks) or ticks[offset] != tick:
            raise KeyError(key)
        if self.durations:
            # Signal decision times are validated at a fixed cadence on load.
            return (tick - ticks[offset - 1] if offset else 1) * FRAME_PERIOD_NS
        return self.index.starts[episode] + offset


def _share_frame_clips(samples):
    """Store adjacent overlapping clips as contiguous views of one pixel slab."""
    frames = []
    offsets = []
    previous_episode = None
    previous_ids = ()
    for sample in samples:
        episode, ids = sample['episode_id'], sample['frame_ids']
        overlap = 0
        if episode == previous_episode:
            for size in range(len(ids), 0, -1):
                if previous_ids[-size:] == ids[:size]:
                    overlap = size
                    break
        offsets.append(len(frames) - overlap)
        frames.extend(sample['images'][overlap:])
        previous_episode, previous_ids = episode, ids
    if frames:
        pixels = np.stack(frames)
        for sample, offset in zip(samples, offsets):
            sample['images'] = pixels[offset:offset+len(sample['frame_ids'])]
    return samples


class LeGamerWindowDataset:
    """One sample per recorded canonical tick; optional media is not auto-enabled.

    Indexed VFR recordings decode a short frame range on a cache miss.
    Replay and unindexed media keep the sequential path, with a byte-bounded LRU.
    """
    def __init__(self,root,*,split,horizon=4,cache_bytes=128*1024*1024,ffmpeg=None,frame_stack=1,tick_stride_range=(1,1),seed=0,frame_size=(256,256),action_format='action-v1',_episode_inputs=None,_dataset_info=None):
        if split not in ('train','eval') or horizon not in (4,8): raise ValueError('invalid split/horizon')
        if action_format not in ('action-v1','action-v2'):raise ValueError('unknown dataset action format')
        self.action_format=action_format;self.is_v2=action_format=='action-v2'
        info = _dataset_info
        if info is None:
            info = json.loads((Path(root)/'meta/info.json').read_text(encoding='utf8'))
        if info.get('action_format','action-v1')!=action_format:raise ValueError('dataset action format mismatch; v1 policy requires v1 data until Step B')
        from ..core.deployment import DeploymentContract
        self.deployment_contract=DeploymentContract.from_dict(info['deployment_contract']) if info.get('deployment_contract') is not None else None
        if self.deployment_contract is not None and (not self.is_v2 or tuple(frame_size)!=self.deployment_contract.frame_size or frame_stack!=4):raise ValueError('dataset deployment spatial/format mismatch')
        self.motion=None;self.label_config_id=None
        if self.is_v2:
            motion_config = info['compiler_config']['motion']
            self.motion = MotionSpec(**motion_config_kwargs(motion_config, require_axis_range=True))
            self.label_config_id = label_config_id(v2_label_config(self.motion))
            if info.get('schema_version')!='0.5' or info.get('compiler_config_id')!=self.label_config_id:raise ValueError('unknown v2 dataset compiler')
        if self.deployment_contract is not None:
            c=self.deployment_contract
            if self.motion!=c.motion or info.get('profile')!=c.action_profile or info.get('video_profile')!=c.recording_encoding or info.get('crf')!=c.recording_crf:raise ValueError('dataset deployment motion/profile/transport mismatch')
        self.root=Path(root); self.split=split; self.horizon=horizon
        self.assembler=ObservationAssembler(frame_stack=frame_stack,frame_size=frame_size if frame_stack==4 else None); self.cache=DecodedFrameCache(cache_bytes)
        if len(tick_stride_range)!=2 or any(type(x) is not int or x<1 for x in tick_stride_range) or tick_stride_range[1]<tick_stride_range[0]:raise ValueError('ordered positive tick stride range required')
        self.tick_stride_range=tuple(tick_stride_range);rng=np.random.default_rng(seed)
        self.episodes={}
        episode_ticks = {}
        episode_inputs = _episode_inputs if _episode_inputs is not None else (
            (eid, marker, json.loads(marker['meta_json']), None)
            for eid, marker in _episode_markers(self.root)
        )
        for eid, marker, meta, verified_signals in episode_inputs:
            if meta['split'] != split: continue
            signal_table,checksum = verified_signals if verified_signals is not None else _read_verified_signals(self.root,eid,marker)
            replay=ReplayEnv(self.root,eid,ffmpeg=ffmpeg,_columnar_frames=True,_marker=marker,_episode_meta=meta,_signal_checksum=checksum)
            if self.deployment_contract is not None:
                capture=json.loads(marker['capture_json'])
                self.deployment_contract.match(capture.get('deployment_contract'))
                target=capture.get('capture_target','window_client')
                if target!=self.deployment_contract.capture_target:raise ValueError('dataset capture target mismatch')
            signals=_ArrowRows(signal_table)
            order_rows = _ArrowRows(signals.table.select(['episode_id', 'tick_index', 'decision_ns']))
            if any(r['episode_id']!=eid or r['tick_index']!=i or r['decision_ns']!=replay.meta.start_ns+i*50_000_000 for i,r in enumerate(order_rows)):
                raise ValueError('invalid signal episode/tick order')
            del order_rows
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
            packed_masks = None
            if self.is_v2 and replay.source_kind == 'window_capture':
                # The validated 112-channel columns use 14 bytes per tick each.
                mask_keys = ('held_before', 'supported')
                packed_masks = tuple(np.empty((len(signals), 14), dtype=np.uint8) for _ in mask_keys)
                offset = 0
                for batch in signals.table.select(mask_keys).to_batches(max_chunksize=1024):
                    end = offset + batch.num_rows
                    for packed, column in zip(packed_masks, batch.columns):
                        packed[offset:end] = np.packbits(column.flatten().to_numpy(zero_copy_only=False).reshape(-1, 112), axis=1)
                    offset = end
                signals = _ArrowRows(signals.table.drop(list(mask_keys)))
            terminal=replay.meta.end_ns
            for frame,outcome in zip(replay.frames,replay.outcomes):
                if outcome['task_done']:
                    terminal=replay.raw[frame['event_stop']-1].occurred_ns if frame['event_stop'] else frame['available_ns']
                    break
            # The loader only uses validated video metadata after this point.
            del replay.raw, replay.outcomes
            frame_table = replay.frames.table
            frame_index = replay._frame_index
            cursor_columns = ('cursor_valid','cursor_u','cursor_v','cursor_visible','client_width','client_height')
            cursor_rows = _ArrowRows(frame_table.select([k for k in cursor_columns if k in frame_table.column_names]))
            decisions = signals.table['decision_ns'].to_numpy()
            cursor_indices = frame_index.asof(decisions)
            self.episodes[eid]=dict(replay=replay,signals=signals,terminal_ns=terminal,packed_masks=packed_masks,
                frame_records=frame_index.rows,frame_index=frame_index,cursor_indices=cursor_indices,cursor_rows=cursor_rows,
                goal_text=frame_table['goal_text'][0].as_py(),
                image_index={fid:i for i,fid in enumerate(frame_table['frame_id'].to_pylist())})
            ticks = array('I')
            tick = 0
            while tick < len(signals):
                if frame_stack == 1 or cursor_indices[tick] >= 0:
                    ticks.append(tick)
                tick += int(rng.integers(tick_stride_range[0], tick_stride_range[1] + 1))
            if ticks:
                episode_ticks[eid] = ticks
        self.episode_ids=list(self.episodes)
        self.index = _TickIndex(episode_ticks)
        if not self.index: raise ValueError('no episodes in requested split')
        self.tick_dt = _TickMap(self.index, durations=True)
        self.tick_lookup = _TickMap(self.index)

    def __len__(self): return len(self.index)

    def frame_image(self,eid,frame_id):
        episode=self.episodes[eid]; index=episode['image_index'][frame_id]
        key=(eid,index); image=self.cache.get(key)
        if image is not None: return image
        self.cache.decoder_opens+=1
        replay=episode['replay']
        if replay.indexed_video:
            # A temporal clip requests up to four nearby frames in time order.
            images=replay.indexed_images(index,min(index+4,len(replay.frames)))
            for i,frame in enumerate(images,index):
                self.cache.put((eid,i),frame)
            return images[0]
        selected=None
        for i,obs in enumerate(replay.observations()):
            self.cache.put((eid,i),obs.image)
            if i==index: selected=obs.image
        if selected is None: raise ValueError('missing decoded frame')
        return selected

    def __getitem__(self, index):
        return self._sample(index)

    def load_chunk(self, indices):
        if self.assembler.frame_stack != 4 or self.assembler.frame_size is None:
            return [self[i] for i in indices]
        return _share_frame_clips([self._sample(i, stack_images=tuple) for i in indices])

    def _sample(self, index, *, stack_images=np.stack):
        eid,tick=self.index[index]; episode=self.episodes[eid]
        start = tick - int(self.is_v2 and tick > 0)
        labels = episode['signals'][start:tick+self.horizon]
        row = labels[tick-start]
        future_labels = labels[tick-start:]
        frames=episode['frame_index']; decision=row['decision_ns']
        cursor_index=episode['cursor_indices'][tick]
        latest=episode['cursor_rows'][cursor_index] if cursor_index>=0 else None
        cursor_valid=bool(latest and latest.get('cursor_valid',True))
        cursor=(latest['cursor_u'],latest['cursor_v']) if cursor_valid else (0.,0.)
        packed_masks = episode['packed_masks']
        held = tuple(row['held_before']) if packed_masks is None else _unpack_mask(packed_masks[0][tick])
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
            prior=labels[0]
            if prior['loss_mask'] and prior['decision_ns']+FRAME_PERIOD_NS<=decision and prior.get('input_epoch')==row.get('input_epoch') and prior.get('control_source')==row.get('control_source'):
                committed,_=decode_training_label(prior.get('action_json'),'action-v2')
                from dataclasses import replace
                state=replace(state,last_executed=(committed.dx,committed.dy,committed.wheel_y))
        sample=self.assembler.assemble(eid,decision,frames,lambda fid:self.frame_image(eid,fid),
            goal_text=episode['goal_text'],state=state,_stack_images=stack_images)
        if self.deployment_contract is not None:
            from ..core.deployment import format_goal
            sample['goal_text'],sample['goal_source']=format_goal(sample['goal_text'])
            sample['deployment_contract']=self.deployment_contract.to_dict()
        steps=[]; mask=[];channel_masks=[];actuator_caps=[]
        for future in range(self.horizon):
            j=tick+future
            label=future_labels[future] if future<len(future_labels) else None
            valid=bool(label is not None and label['decision_ns']<=episode['terminal_ns'] and label['loss_mask'])
            if episode['replay'].source_kind in DISTILL_SOURCES:
                valid=bool(valid and row.get('input_state_known') and label.get('input_epoch')==row.get('input_epoch'))
            if window:valid=bool(valid and known and label.get('input_epoch')==row.get('input_epoch') and label.get('control_source')==row.get('control_source'))
            if valid:
                step,carrier=decode_training_label(label.get('action_json'),'action-v2' if self.is_v2 else 'action-v1')
                if self.is_v2:
                    supported = tuple(label['supported']) if packed_masks is None else _unpack_mask(packed_masks[1][j])
                    if carrier.motion!=self.motion or carrier.observed_label_mask!=supported:raise ValueError('v2 label metadata mismatch')
            else: step=(ActionStepV2 if self.is_v2 else ActionStep)(f'pad-{future}',future*50,kind='PAD')
            if self.is_v2:
                channel_masks.append(carrier.observed_label_mask if valid else (False,)*112)
                actuator_caps.append(carrier.actuator_capabilities if valid else None)
            steps.append(step); mask.append(valid)
        if self.is_v2:
            observed = tuple(row['supported']) if packed_masks is None else _unpack_mask(packed_masks[1][tick])
            sample.update(action_format='action-v2',motion=self.motion,channel_table_hash=CHANNEL_TABLE_HASH,channel_label_mask=tuple(channel_masks),actuator_capabilities=tuple(actuator_caps),observation_supported=observed,ownership_observed=False)
        if self.is_v2 and 'pen_state_json' in row:
            from ..core.action_devices import PenValues,bits,NO_PEN
            if type(row.get('pen_state_available_ns')) is not int or not 0<=row['pen_state_available_ns']<=decision:raise ValueError('noncausal pen observation')
            sample['pen_state']=PenValues.from_dict(json.loads(row['pen_state_json'])).to_dict()
            sample['pen_observation_mask']=bits(tuple(row['pen_observation_mask']),8)
            sample['pen_target_steps']=tuple(PenValues.from_dict(json.loads(future_labels[i]['pen_target_json'])).to_dict() if ok else PenValues().to_dict() for i,ok in enumerate(mask))
            sample['pen_label_mask']=tuple(bits(tuple(future_labels[i]['pen_label_mask']),8) if ok else NO_PEN for i,ok in enumerate(mask))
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
