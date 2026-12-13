"""Ordered media observations and explicit evaluator-only deterministic replay."""
import hashlib
import json
from operator import index as integer_index
from pathlib import Path
import re
from dataclasses import fields
import numpy as np
import pyarrow.parquet as pq
from ..core.codec import Event
from ..core.schema import EpisodeMeta, FrameRecord, RawInputEvent
from ..core.profiles import StreamSettings
from ..envs.synthetic_ui import SyntheticUIEnv, UIObservation
from .recorder import digest,state_snapshot
from .video import ffmpeg_path,decode_frames,video_settings,verify_quality


DISTILL_SOURCES=('lumine2_distill_relabel','lumine2_distill_dagger','lumine2_distill_bootstrap')

def _required_episode_assets(episode_id):
    return {
        f'videos/screen/{episode_id}.mp4',
        f'frames/screen/{episode_id}.parquet',
        f'signals/{episode_id}.parquet',
        f'annotations/outcomes/{episode_id}.parquet',
        f'raw/events/{episode_id}.jsonl',
    }


def list_episodes(root):
    result=[]
    for p in sorted((Path(root)/'meta'/'episodes').glob('*.parquet')):
        rows=pq.read_table(p).to_pylist()
        if len(rows)!=1 or rows[0].get('episode_id')!=p.stem or rows[0].get('finalized') is not True:
            raise ValueError('invalid episode commit marker')
        result.append(p.stem)
    return result


class ReplayEnv:
    """Read committed assets only. observations() never returns oracle labels.

    validate() reconstructs the synthetic dynamics and compares saved effects;
    it is an evaluator, not a counterfactual environment for altered actions.
    """
    def __init__(self,root,episode_id,*,ffmpeg=None):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',episode_id): raise ValueError('unsafe episode ID')
        self.root=Path(root).resolve(); self.episode_id=episode_id
        marker=self.root/'meta'/'episodes'/f'{episode_id}.parquet'
        if not marker.exists(): raise ValueError('episode is not committed')
        rows=pq.read_table(marker).to_pylist()
        if len(rows)!=1 or rows[0]['episode_id']!=episode_id or not rows[0]['finalized']: raise ValueError('invalid commit marker')
        self.marker=rows[0]
        self.source_kind=self.marker.get('source_kind','synthetic')
        if self.source_kind not in ('synthetic','window_capture','video_import','teacher_adapter','lumine2_import')+DISTILL_SOURCES:raise ValueError('unsupported episode source')
        if 'video_json' not in self.marker: raise ValueError('unsupported pre-profile Step1 format')
        self.video=json.loads(self.marker['video_json'])
        if self.video!=video_settings(self.video['video_profile'],self.video['crf']):
            raise ValueError('invalid video metadata')
        meta=json.loads(self.marker['meta_json'])
        meta['optional_streams']={k:StreamSettings(**v) for k,v in meta['optional_streams'].items()}
        self.meta=EpisodeMeta(**meta)
        if self.meta.task_type not in {'synthetic':('click','toggle','drag'),'window_capture':('window_capture',),'video_import':('video_import',),'teacher_adapter':('teacher_adapter',),'lumine2_import':('video_import',),**{kind:('video_import',) for kind in DISTILL_SOURCES}}[self.source_kind]:raise ValueError('episode source/task mismatch')
        if self.meta.episode_id!=episode_id: raise ValueError('episode metadata FK')
        assets=json.loads(self.marker['assets_json'])
        if set(assets) != _required_episode_assets(episode_id):
            raise ValueError('invalid asset manifest paths')
        for relative,checksum in assets.items():
            p=(self.root/relative).resolve()
            if not p.is_relative_to(self.root) or not p.is_file() or digest(p)!=checksum:
                raise ValueError('asset checksum/path mismatch')
        self.frames=pq.read_table(self.root/'frames'/'screen'/f'{episode_id}.parquet').to_pylist()
        self.outcomes=pq.read_table(self.root/'annotations'/'outcomes'/f'{episode_id}.parquet').to_pylist()
        raw_path=self.root/'raw'/'events'/f'{episode_id}.jsonl'
        self.raw=[RawInputEvent(**json.loads(line)) for line in raw_path.read_text(encoding='utf-8').splitlines()]
        self.ffmpeg=ffmpeg_path(ffmpeg)
        if len(self.frames)!=self.marker['frame_count'] or len(self.raw)!=self.marker['event_count'] or len(self.outcomes)!=len(self.frames):
            raise ValueError('episode count mismatch')
        if not self.frames: raise ValueError('empty episode')
        ids=set(); previous=-1; stop=0
        raw = self.raw
        late_event = False
        names={f.name for f in fields(FrameRecord)}
        for i,(row,outcome) in enumerate(zip(self.frames,self.outcomes)):
            f=FrameRecord(**{k:row[k] for k in names})
            if f.episode_id!=episode_id or f.frame_id in ids or f.frame_seq!=i or row['video_index']!=i or f.available_ns<previous:
                raise ValueError('frame PK/order mismatch')
            event_begin = integer_index(row['event_begin'])
            event_stop = integer_index(row['event_stop'])
            if event_begin!=stop or not stop<=event_stop<=len(raw) or outcome['frame_id']!=f.frame_id:
                raise ValueError('frame/event/outcome FK mismatch')
            late_event = late_event or (stop < event_stop and raw[event_stop - 1].available_ns >= f.available_ns)
            ids.add(f.frame_id); previous=f.available_ns; stop=event_stop
        if stop!=len(raw): raise ValueError('unreferenced raw events')
        if late_event:
            raise ValueError('post-effect frame available before its event batch')
        ids=set(); previous=-1
        for i,r in enumerate(raw):
            if r.episode_id!=episode_id or r.sequence!=i or r.event_id in ids or r.available_ns<previous:
                raise ValueError('raw PK/order mismatch')
            if self.source_kind=='synthetic' and r.occurred_ns%1_000_000: raise ValueError('synthetic replay expects exact codec milliseconds')
            ids.add(r.event_id); previous=r.available_ns

    def observations(self):
        count=0
        frame_h=int(self.frames[0].get('frame_height',256)); frame_w=int(self.frames[0].get('frame_width',256))
        for image in decode_frames(self.root/'videos'/'screen'/f'{self.episode_id}.mp4',ffmpeg=self.ffmpeg,width=frame_w,height=frame_h):
            if count>=len(self.frames): raise ValueError('extra video frames')
            r=self.frames[count]
            if hashlib.sha256(image.transpose(1,2,0).tobytes()).hexdigest()!=r['decoded_image_sha256']:
                raise ValueError('decoded frame checksum mismatch')
            yield UIObservation(image,r['goal_text'],f"{r['target_version']}:f{r['env_frame_seq']}",r['env_frame_seq'],r['target_version'],
                                r.get('cursor_visible',True),r.get('cursor_valid',True),(r['cursor_u'] or 0.,r['cursor_v'] or 0.),width=frame_w,height=frame_h,profile=self.meta.profile)
            count+=1
        if count!=len(self.frames): raise ValueError('missing video frames')

    def temporal_observations(self,*,frame_stack=4,frame_size=(256,256)):
        """Decode recordings/video through the same bounded live frame contract."""
        from ..core.frame_stack import RecentFrameStack
        ring=RecentFrameStack(frame_stack,frame_size=frame_size)
        for row,obs in zip(self.frames,self.observations()):
            clip=ring.push(obs.image,capture_ns=row['capture_ns'],available_ns=row['available_ns'],frame_seq=row['frame_seq'],frame_id=row['frame_id'],target_version=row['target_version'])
            yield dict(clip,episode_id=self.episode_id,goal_text=obs.goal_text)

    def validate(self):
        if self.source_kind in ('window_capture','video_import','teacher_adapter','lumine2_import')+DISTILL_SOURCES:
            count=sum(1 for _ in self.observations())
            return dict(frames_valid=True,frame_count=count,event_count=len(self.raw),synthetic_replay=False)
        env=SyntheticUIEnv(); env.reset(self.meta.seed,self.meta.split,self.meta.task_type)
        min_psnr=float('inf'); sum_mae=0.; exact=True
        for i,obs in enumerate(self.observations()):
            r=self.frames[i]
            raw=self.raw[r['event_begin']:r['event_stop']]
            events=[Event(e.occurred_ns//1_000_000,e.kind,e.channel,e.value,e.step_id) for e in raw]
            effect=env.apply_events(events)
            expected=self.outcomes[i]
            for key,value in vars(effect).items():
                if value!=expected[key]: raise ValueError('replay effect mismatch: '+key)
            if state_snapshot(env) != json.loads(expected['state_json']):
                raise ValueError('replay state mismatch')
            original=env.observe()
            if hashlib.sha256(original.image.transpose(1,2,0).tobytes()).hexdigest()!=r['raw_image_sha256']:
                raise ValueError('raw reference checksum mismatch')
            metrics=verify_quality(original.image,obs.image,self.video['video_profile'])
            min_psnr=min(min_psnr,metrics['psnr_db']); sum_mae+=metrics['mae']
            exact &= np.array_equal(original.image,obs.image)
            if any(getattr(original,k)!=getattr(obs,k) for k in ('goal_text','obs_id','frame_seq','target_version','cursor_uv','profile','width','height','cursor_visible','cursor_position_valid')):
                raise ValueError('replay observation mismatch')
        return dict(effects_equal=True,state_equal=True,frames_valid=True,frames_equal=bool(exact),
                    min_psnr_db=min_psnr,mean_mae=sum_mae/len(self.frames),video_profile=self.video['video_profile'],
                    frame_count=len(self.frames),task_done=env._done,event_count=len(self.raw))
