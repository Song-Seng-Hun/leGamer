"""Single-writer, bounded synthetic episodes. Episode index is the commit marker."""
import hashlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ..core.writer_lease import close_writer_lease, open_writer_lease
from ..core.action import ActionStep, MotionSpec, compile_continuous, encode_label
from ..core.action_registry import ACTION_WIRE_FORMAT, PHYSICAL_CHANNELS
from ..core.codec import RawEvent
from ..core.window_labels import action_label_config, label_config_id
from ..envs.synthetic_ui import SYNTHETIC_CAPABILITIES
from ..core.episode_id import validate_episode_id
from ..core.frame_stack import iter_label_frames
from ..core.schema import EpisodeMeta, FrameRecord, RawInputEvent
from .video import ffmpeg_path, encode_video, decode_frames, video_settings, verify_quality, MIN_PSNR_DB, _write_vfr, _verified_vfr_pixels


from ..core.recording_profile import measure,stage
from contextlib import closing

@stage("asset_hash")
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        f.flush(); os.fsync(f.fileno())


@stage("parquet_write")
def write_table(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows),path,compression='zstd')
    with path.open('r+b') as f: os.fsync(f.fileno())


def state_snapshot(env):
    """Evaluator-only state in its persisted JSON shape."""
    oracle = env.oracle_info()
    widgets = []
    for widget in oracle.widgets:
        row = asdict(widget)
        row['color'] = list(row['color'])
        row['bbox'] = list(row['bbox'])
        widgets.append(row)
    return dict(widgets=widgets, cursor=list(env.cursor),
                left_down=env._left_down, pressed=env._pressed, done=env._done,
                frame_seq=env.frame_seq, last_time=env._last_time, description=oracle.describe_after)


class EpisodeRecorder:
    """Owns one reset SyntheticUIEnv and holds a dataset writer lock until close.

    Each frame records the exact raw-event stop offset. Physical ns times live
    in the frame index. Synthetic MP4 uses its declared CFR; live capture
    stores actual capture PTS without duplicating observations.
    A process crash can leave orphan assets/.pending, never a completed episode.
    A kernel lease releases when the writer exits, including on a crash.
    """
    def __init__(self,root,env,*,dataset_id='local',episode_id=None,ffmpeg=None,max_frames=2400,video_profile='h264_yuv420p',crf=20):
        self.episode_id = validate_episode_id(episode_id or uuid4().hex)
        self.video=video_settings(video_profile,crf)
        self.ffmpeg=ffmpeg_path(ffmpeg)
        self.root=Path(root).resolve(); self.root.mkdir(parents=True,exist_ok=True)
        if type(max_frames) is not int or max_frames<1: raise ValueError('invalid frame budget')
        if env.frame_seq!=0 or env._last_time!=-1: raise ValueError('recorder requires a freshly reset environment')
        self.max_frames=max_frames; self.env=env; self.frames=[]; self.outcomes=[]; self.raw=[]
        self._closed=False; self._committed=False; self._raw_fp=None; self._rgb_fp=None
        self._lock=self.root/'.writer.lock'
        self._lock_fd=open_writer_lease(self._lock)
        self.stage=self.root/'.pending'/self.episode_id
        try:
            self.stage.mkdir(parents=True,exist_ok=False)
            self.meta=EpisodeMeta(dataset_id,self.episode_id,uuid4().hex,
                hashlib.sha256(env.goal_text.encode()).hexdigest()[:24],env.seed,env.split,env.task_type)
            self.motion = MotionSpec()
            self.label_mask = SYNTHETIC_CAPABILITIES
            action_config = action_label_config(self.motion)
            self.info=dict(format='legamer-step1',schema_version='0.5',dataset_id=dataset_id,
                action_format=ACTION_WIRE_FORMAT,compiler_config=action_config,compiler_config_id=label_config_id(action_config),
                profile=self.meta.profile,fps=20,video_codec='h264',labeler_version='synthetic-action',
                quality_psnr_min=MIN_PSNR_DB,**self.video)
            info=self.root/'meta'/'info.json'
            if info.exists() and json.loads(info.read_text(encoding='utf-8'))!=self.info:
                raise ValueError('dataset schema/config mismatch')
            if (self.root/'meta'/'episodes'/f'{self.episode_id}.parquet').exists(): raise ValueError('episode already committed')
            self._open_spools()
            self._capture(env.apply_events(()),0,0)
        except BaseException:
            self.close()
            raise

    def _open_spools(self, *, newline='\n', raw_binary=False):
        raw = self.stage/'raw/events'/f'{self.episode_id}.jsonl'
        raw.parent.mkdir(parents=True)
        self.rgb = self.stage/'frames.rgb'
        self._raw_fp = raw.open('xb') if raw_binary else raw.open('x', encoding='utf8', newline=newline)
        try:
            self._rgb_fp = self.rgb.open('xb')
        except BaseException:
            self._raw_fp.close()
            raise

    def _capture(self,effect,available_ns,event_begin):
        obs=self.env.observe(); index=len(self.frames)
        record=FrameRecord(f'{self.episode_id}:f{index}',self.episode_id,'screen',index,
                           available_ns,available_ns,obs.target_version)
        image=obs.image
        if image.shape!=(3,256,256) or image.dtype!=np.uint8: raise ValueError('uint8 CHW screen required')
        raw_bytes=image.transpose(1,2,0).tobytes()
        self._rgb_fp.write(raw_bytes)
        row=asdict(record)
        row.update(video_index=index,pts=index,time_base_num=1,time_base_den=20,
                   event_begin=event_begin,event_stop=len(self.raw),raw_image_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                   frame_height=int(image.shape[1]),frame_width=int(image.shape[2]),
                   cursor_u=obs.cursor_uv[0],cursor_v=obs.cursor_uv[1],goal_text=obs.goal_text,env_frame_seq=obs.frame_seq)
        self.frames.append(row)
        self.outcomes.append(dict(frame_id=record.frame_id,**asdict(effect),state_json=json.dumps(state_snapshot(self.env),sort_keys=True)))

    def record_events(self,events):
        if self._closed: raise RuntimeError('recorder closed')
        if len(self.frames)>=self.max_frames: raise ValueError('episode frame budget exceeded')
        events=tuple(events); begin=len(self.raw)
        if not events: raise ValueError('record an actual event batch; initial frame is automatic')
        # The environment preflights the complete batch before side effects.
        effect=self.env.apply_events(events)
        for event in events:
            i=len(self.raw)
            row=RawInputEvent(f'{self.episode_id}:e{i}',self.episode_id,i,event.time_ms*1_000_000,
                              event.time_ms*1_000_000,event.kind,event.channel,event.value,event.step_id)
            self.raw.append(row)
            self._raw_fp.write(json.dumps(asdict(row),ensure_ascii=False,allow_nan=False)+'\n')
        self._raw_fp.flush()
        # A post-effect frame cannot be visible at the same decision instant
        # as its causing event. Synthetic time uses a deterministic +1ns phase.
        self._capture(effect,max(events[-1].time_ms*1_000_000+1,self.frames[-1]['available_ns']+1),begin)
        return effect

    def _signals(self):
        events=[RawEvent(r.occurred_ns//1_000_000,r.kind,r.channel,r.value) for r in self.raw]
        compiled=compile_continuous(events,motion=self.motion,observed_label_mask=self.label_mask)
        valid={s.offset_ms//50:s for s in compiled.steps}; bad=dict(compiled.unsupported)
        held=[False]*len(PHYSICAL_CHANNELS); rows=[]; offset=0
        channel_indices={channel: index for index, channel in enumerate(PHYSICAL_CHANNELS)}
        decisions = range(0, self.frames[-1]['available_ns'] + 1, 50_000_000)
        for tick, (lo, frame) in enumerate(iter_label_frames(self.frames, decisions)):
            hi=lo+50_000_000; begin=offset; before=held.copy()
            while offset<len(self.raw) and self.raw[offset].occurred_ns<hi:
                event=self.raw[offset]
                if event.kind in ('down','up') and event.channel in channel_indices:
                    held[channel_indices[event.channel]]=event.kind=='down'
                offset+=1
            step=valid.get(tick) if tick in bad else valid.get(tick,ActionStep(str(tick),tick*50))
            rows.append(dict(episode_id=self.episode_id,tick_index=tick,decision_ns=lo,labeler_version='synthetic-action',
                frame_id=None if frame is None else frame['frame_id'],raw_begin=begin,raw_stop=offset,held_before=before, action_format=ACTION_WIRE_FORMAT, supported=list(self.label_mask),
                loss_mask=tick not in bad,unsupported_reason=bad.get(tick),
                action_json=encode_label(step,motion=self.motion,observed_label_mask=self.label_mask) if step else None))
        return rows

    def _marker_fields(self):
        return {}

    def _ensure_task_registered(self):
        tasks=self.root/'meta'/'tasks.parquet'
        rows=pq.read_table(tasks).to_pylist() if tasks.exists() else []
        matches=[r for r in rows if r['task_id']==self.meta.task_id]
        if matches and matches[0]['goal_text']!=self.env.goal_text: raise ValueError('task identity collision')
        if not matches:
            rows.append(dict(task_id=self.meta.task_id,goal_text=self.env.goal_text))
            tmp=self.stage/'tasks.parquet'; write_table(tmp,rows); os.replace(tmp,tasks)

    @stage("video_finalize_total")
    def finalize(self):
        try:
            return self._finalize()
        except BaseException:
            self.close()
            raise

    def _encode_cfr_video(self, video, frame_w, frame_h):
        encode_video(self.rgb,video,ffmpeg=self.ffmpeg,width=frame_w,height=frame_h,fps=self.info['fps'],
                     video_profile=self.video['video_profile'],crf=self.video['crf'])

    def _verify_video(self, video, frame_w, frame_h, pts=None):
        frame_bytes=frame_h*frame_w*3
        if pts is None:
            decoded=decode_frames(video,ffmpeg=self.ffmpeg,width=frame_w,height=frame_h,copy=False)
        else:
            decoded=_verified_vfr_pixels(video,pts,frame_w,frame_h)
        count=0
        with closing(decoded), self.rgb.open('rb') as original:
            for frame in decoded:
                if count>=len(self.frames): raise ValueError('extra decoded video frame')
                payload=original.read(frame_bytes)
                if len(payload)!=frame_bytes: raise ValueError('raw frame count mismatch')
                row=self.frames[count]
                if hashlib.sha256(payload).hexdigest()!=row['raw_image_sha256']:
                    raise ValueError('raw spool checksum mismatch')
                raw=np.frombuffer(payload,dtype=np.uint8).reshape(frame_h,frame_w,3).transpose(2,0,1)
                metrics=verify_quality(raw,frame,self.video['video_profile'])
                decoded_hwc=np.ascontiguousarray(frame.transpose(1,2,0))
                row['decoded_image_sha256']=hashlib.sha256(decoded_hwc).hexdigest()
                row['psnr_db']=None if np.isinf(metrics['psnr_db']) else metrics['psnr_db']
                row['mae']=metrics['mae']
                count+=1
            if count!=len(self.frames) or original.read(1): raise ValueError('decoded video frame count mismatch')

    def _finalize(self):
        if self._committed: return self.episode_id
        if self._closed: raise RuntimeError('recorder closed')
        pending = (self.root / '.pending').resolve()
        intended = (pending / self.episode_id).resolve()
        if self.stage.resolve() != intended or not intended.is_relative_to(pending):
            raise ValueError('staging cleanup target mismatch')
        # Close files before hashing/encoding; no episode marker exists yet.
        with measure('seal_spool_sync'):
            for f in (self._raw_fp,self._rgb_fp):
                f.flush(); os.fsync(f.fileno()); f.close()
        frame_h=int(self.frames[0].get('frame_height',256)); frame_w=int(self.frames[0].get('frame_width',256))
        pts=None
        video=self.stage/'videos'/'screen'/f'{self.episode_id}.mp4'; video.parent.mkdir(parents=True)
        if self.video.get('timing')=='capture-vfr-us-v1':
            with measure('video_encode'):
                pts=_write_vfr(self.rgb,video,width=frame_w,height=frame_h,fps=self.info['fps'],
                               settings=self.video,timestamps_ns=[r['capture_ns'] for r in self.frames])
        else:
            self._encode_cfr_video(video, frame_w, frame_h)
        self._verify_video(video, frame_w, frame_h, pts)
        frame_path=self.stage/'frames'/'screen'/f'{self.episode_id}.parquet'
        signal_path=self.stage/'signals'/f'{self.episode_id}.parquet'
        outcome_path=self.stage/'annotations'/'outcomes'/f'{self.episode_id}.parquet'
        raw_path=self.stage/'raw'/'events'/f'{self.episode_id}.jsonl'
        assets=[video,frame_path,signal_path,outcome_path,raw_path]
        write_table(frame_path,self.frames); write_table(signal_path,self._signals()); write_table(outcome_path,self.outcomes)
        manifest={str(p.relative_to(self.stage)).replace('\\','/'):digest(p) for p in assets}
        for src in assets:
            dest=self.root/src.relative_to(self.stage); dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists(): raise ValueError('asset already exists')
            os.replace(src,dest)
        info=self.root/'meta'/'info.json'
        info.parent.mkdir(parents=True,exist_ok=True)
        if not info.exists():
            tmp=self.stage/'info.json'; write_json(tmp,self.info); os.replace(tmp,info)
        self._ensure_task_registered()
        meta=asdict(replace(self.meta,end_ns=self.frames[-1]['available_ns']))
        marker=dict(episode_id=self.episode_id,finalized=True,meta_json=json.dumps(meta),assets_json=json.dumps(manifest),
                    frame_count=len(self.frames),event_count=len(self.raw),video_json=json.dumps(self.video),**self._marker_fields())
        tmp=self.stage/'episode.parquet'; write_table(tmp,[marker])
        target=self.root/'meta'/'episodes'/f'{self.episode_id}.parquet'; target.parent.mkdir(parents=True,exist_ok=True)
        os.replace(tmp,target)  # Commit point: all referenced assets already closed and verified.
        self._committed=True
        try:self.rgb.unlink()
        except OSError:pass  # A cleanup failure must not discard a published episode.
        self.close()
        # Only remove known empty staging directories, never recursively delete
        # diagnostic files or traverse an unverified computed target.
        if self.stage.resolve() == intended:
            directories = sorted((p for p in intended.rglob('*') if p.is_dir()),
                                 key=lambda p: len(p.parts), reverse=True)
            for directory in (*directories, intended):
                try:
                    directory.rmdir()  # The filesystem checks emptiness atomically.
                except OSError:
                    pass  # A committed episode remains valid; keep staging diagnostics.
        return self.episode_id

    def close(self):
        if self._closed: return
        for f in (self._raw_fp,self._rgb_fp):
            if f is not None and not f.closed: f.close()
        close_writer_lease(self._lock,self._lock_fd)
        self._closed=True

    def __enter__(self): return self
    def __exit__(self,*exc): self.close()


