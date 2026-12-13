"""Ordered media observations and explicit evaluator-only deterministic replay."""
from contextlib import closing
from functools import cached_property
from collections.abc import Sequence
from operator import index as integer_index
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
from dataclasses import fields
import numpy as np
from pyarrow import BufferReader
import pyarrow.parquet as pq
from ..core.codec import Event
from ..core.frame_stack import FrameTimeIndex
from ..core.episode_id import validate_episode_id
from ..core.schema import EpisodeMeta, FrameRecord, RawInputEvent
from ..core.profiles import StreamSettings
from ..envs.synthetic_ui import SyntheticUIEnv, UIObservation
from .episode_marker import read_episode_marker as _read_marker
from .recorder import digest,state_snapshot
from .video import ffmpeg_path,decode_frames,decode_vfr_range,video_settings,verify_quality,capture_vfr_pts,VFR_TIME_BASE_DEN


DISTILL_SOURCES=('lumine2_distill_relabel','lumine2_distill_dagger','lumine2_distill_bootstrap')


class _ArrowRows(Sequence):
    """Keep the table columnar and materialize Python rows only when accessed."""

    def __init__(self, table):
        self.table = table

    def __len__(self):
        return self.table.num_rows

    def __iter__(self):
        for batch in self.table.to_batches(max_chunksize=1024):
            yield from batch.to_pylist()

    def __getitem__(self, position):
        if isinstance(position, slice):
            start, stop, step = position.indices(len(self))
            if step != 1:
                return [self[i] for i in range(start, stop, step)]
            return self.table.slice(start, max(0, stop - start)).to_pylist()
        position = integer_index(position)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(position)
        return self.table.slice(position, 1).to_pylist()[0]


def _read_marker_with_digest(path):
    content = path.read_bytes()
    return _read_marker(path, content=content), hashlib.sha256(content).hexdigest()


def _episode_markers(root, *, marker_reader=None):
    read = _read_marker if marker_reader is None else marker_reader
    for p in sorted((Path(root)/'meta'/'episodes').glob('*.parquet')):
        yield p.stem,read(p)


def list_episodes(root):
    return [eid for eid,_ in _episode_markers(root)]


def _required_episode_assets(episode_id):
    return {
        f'videos/screen/{episode_id}.mp4',
        f'frames/screen/{episode_id}.parquet',
        f'signals/{episode_id}.parquet',
        f'annotations/outcomes/{episode_id}.parquet',
        f'raw/events/{episode_id}.jsonl',
    }


def _verified_asset(root,relative,expected):
    path=(root/relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('asset checksum/path mismatch')
    content=path.read_bytes()
    if hashlib.sha256(content).hexdigest()!=expected:
        raise ValueError('asset checksum/path mismatch')
    return content


def _read_verified_signals(root,eid,marker):
    relative=f'signals/{eid}.parquet'
    expected=json.loads(marker['assets_json']).get(relative)
    if expected is None:raise ValueError('invalid asset manifest paths')
    content=_verified_asset(Path(root).resolve(),relative,expected)
    return pq.read_table(BufferReader(content)),expected


class ReplayEnv:
    """Read committed assets only. observations() never returns oracle labels.

    validate() reconstructs the synthetic dynamics and compares saved effects;
    it is an evaluator, not a counterfactual environment for altered actions.
    """
    def __init__(self,root,episode_id,*,ffmpeg=None,_columnar_frames=False,_marker=None,_episode_meta=None,_signal_checksum=None):
        validate_episode_id(episode_id)
        self.root=Path(root).resolve(); self.episode_id=episode_id
        marker=self.root/'meta'/'episodes'/f'{episode_id}.parquet'
        if _marker is None:
            if not marker.exists(): raise ValueError('episode is not committed')
            _marker=_read_marker(marker)
        self.marker=_marker
        self.source_kind=self.marker.get('source_kind','synthetic')
        if self.source_kind not in ('synthetic','window_capture','video_import','teacher_adapter','lumine2_import')+DISTILL_SOURCES:raise ValueError('unsupported episode source')
        if 'video_json' not in self.marker: raise ValueError('unsupported pre-profile Step1 format')
        self.video=json.loads(self.marker['video_json'])
        expected_video=video_settings(self.video['video_profile'],self.video['crf'])
        if self.source_kind=='window_capture' and self.video.get('timing')=='capture-vfr-us-v1':expected_video['timing']='capture-vfr-us-v1'
        if self.video!=expected_video:
            raise ValueError('invalid video metadata')
        self.indexed_video = self.video.get('timing')=='capture-vfr-us-v1' and find_spec('av') is not None
        meta = json.loads(self.marker['meta_json']) if _episode_meta is None else dict(_episode_meta)
        meta['optional_streams']={k:StreamSettings(**v) for k,v in meta['optional_streams'].items()}
        self.meta=EpisodeMeta(**meta)
        if self.meta.task_type not in {'synthetic':('click','toggle','drag'),'window_capture':('window_capture',),'video_import':('video_import',),'teacher_adapter':('teacher_adapter',),'lumine2_import':('video_import',),**{kind:('video_import',) for kind in DISTILL_SOURCES}}[self.source_kind]:raise ValueError('episode source/task mismatch')
        if self.meta.episode_id!=episode_id: raise ValueError('episode metadata FK')
        assets=json.loads(self.marker['assets_json'])
        if set(assets) != _required_episode_assets(episode_id):
            raise ValueError('invalid asset manifest paths')
        event_assets = (f'raw/events/{episode_id}.jsonl', f'annotations/outcomes/{episode_id}.parquet')
        frame_asset = f'frames/screen/{episode_id}.parquet'
        for relative,checksum in assets.items():
            if relative == frame_asset or relative in event_assets:
                continue  # These readers verify the bytes they parse.
            if relative==f'signals/{episode_id}.parquet' and _signal_checksum is not None:
                if _signal_checksum!=checksum:raise ValueError('asset checksum/path mismatch')
                continue  # The training loader already verified the exact Parquet buffer it decoded.
            p=(self.root/relative).resolve()
            if not p.is_relative_to(self.root) or not p.is_file() or digest(p)!=checksum:
                raise ValueError('asset checksum/path mismatch')
        table = pq.read_table(BufferReader(_verified_asset(self.root, frame_asset, assets[frame_asset])))
        self.frames=_ArrowRows(table) if _columnar_frames else table.to_pylist()
        del table
        self.ffmpeg=ffmpeg_path(ffmpeg)
        if len(self.frames)!=self.marker['frame_count'] or len(self.raw)!=self.marker['event_count'] or len(self.outcomes)!=len(self.frames):
            raise ValueError('episode count mismatch')
        if not self.frames: raise ValueError('empty episode')
        if self.video.get('timing')=='capture-vfr-us-v1':
            origin=self.frames[0]['capture_ns']
            previous_pts=-1
            for row in self.frames:
                expected_pts=capture_vfr_pts(row['capture_ns'],origin)
                if row['time_base_num']!=1 or row['time_base_den']!=VFR_TIME_BASE_DEN or row['pts']!=expected_pts or row['pts']<=previous_pts:
                    raise ValueError('VFR index/capture timestamp mismatch')
                previous_pts=row['pts']
        ids=set(); previous=-1; stop=0
        raw = self.raw
        late_event = False
        names={f.name for f in fields(FrameRecord)}
        frame_records = [] if _columnar_frames else None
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
            if frame_records is not None:
                frame_records.append(f)
        if stop!=len(raw): raise ValueError('unreferenced raw events')
        if late_event:
            raise ValueError('post-effect frame available before its event batch')
        ids=set(); previous=-1
        for i,r in enumerate(raw):
            if r.episode_id!=episode_id or r.sequence!=i or r.event_id in ids or r.available_ns<previous:
                raise ValueError('raw PK/order mismatch')
            if self.source_kind=='synthetic' and r.occurred_ns%1_000_000: raise ValueError('synthetic replay expects exact codec milliseconds')
            ids.add(r.event_id); previous=r.available_ns
        if frame_records is not None:
            self._frame_index = FrameTimeIndex(episode_id, frame_records)

    def _verified_event_asset(self, relative):
        expected = json.loads(self.marker['assets_json'])[relative]
        return _verified_asset(self.root,relative,expected)

    @cached_property
    def raw(self):
        content = self._verified_event_asset(f'raw/events/{self.episode_id}.jsonl')
        return [RawInputEvent(**json.loads(line)) for line in content.decode('utf-8').splitlines()]

    @cached_property
    def outcomes(self):
        content = self._verified_event_asset(f'annotations/outcomes/{self.episode_id}.parquet')
        return pq.read_table(BufferReader(content)).to_pylist()

    @staticmethod
    def _check_image(image,row):
        if hashlib.sha256(image.transpose(1,2,0).tobytes()).hexdigest()!=row['decoded_image_sha256']:
            raise ValueError('decoded frame checksum mismatch')

    def indexed_images(self,start,stop):
        """Return a verified slice of indexed VFR pixels without a full replay."""
        return list(self.iter_indexed_images(start, stop))

    def iter_indexed_images(self, start, stop):
        """Stream verified VFR pixels in the requested index range."""
        if not self.indexed_video or not 0<=start<stop<=len(self.frames):
            raise ValueError('invalid indexed video range')
        rows=self.frames[start:stop]
        path=self.root/'videos/screen'/f'{self.episode_id}.mp4'
        first=self.frames[0]
        images=decode_vfr_range(path,[r['pts'] for r in rows],
                                width=int(first.get('frame_width',256)),
                                height=int(first.get('frame_height',256)))
        with closing(images):
            for row,image in zip(rows,images,strict=True):
                self._check_image(image,row)
                yield image

    def observations(self):
        count=0
        frame_h=int(self.frames[0].get('frame_height',256)); frame_w=int(self.frames[0].get('frame_width',256))
        for image in decode_frames(self.root/'videos'/'screen'/f'{self.episode_id}.mp4',ffmpeg=self.ffmpeg,width=frame_w,height=frame_h):
            if count>=len(self.frames): raise ValueError('extra video frames')
            r=self.frames[count]
            self._check_image(image,r)
            yield UIObservation(image,r['goal_text'],f"{r['target_version']}:f{r['env_frame_seq']}",r['env_frame_seq'],r['target_version'],
                                r.get('cursor_visible',True),r.get('cursor_valid',True),(r['cursor_u'] or 0.,r['cursor_v'] or 0.),width=frame_w,height=frame_h,profile=self.meta.profile)
            count+=1
        if count!=len(self.frames): raise ValueError('missing video frames')

    def temporal_observations(self,*,frame_stack=4,frame_size=(256,256)):
        """Decode recordings/video through the same bounded live frame contract."""
        from ..core.frame_stack import RecentFrameStack
        ring=RecentFrameStack(frame_stack,frame_size=frame_size)
        with closing(self.observations()) as observations:
            for index, obs in enumerate(observations):
                row = self.frames[index]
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
