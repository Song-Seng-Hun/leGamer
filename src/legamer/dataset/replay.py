"""Ordered media observations and explicit evaluator-only deterministic replay."""
from contextlib import closing
from functools import cached_property, lru_cache
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from operator import attrgetter, index as integer_index
import hashlib
from importlib.util import find_spec
from inspect import getsource
import json
from pathlib import Path
from dataclasses import fields
import numpy as np
import pyarrow as pa
from pyarrow import BufferReader
import pyarrow.compute as pc
import pyarrow.parquet as pq
from ..core.codec import Event
from ..core.frame_stack import FrameTimeIndex
from ..core.episode_id import validate_episode_id
from ..core.schema import EpisodeMeta, FrameRecord, RAW_INPUT_EVENT_KINDS, RawInputEvent, identity, ns
from ..core.profiles import ActionProfile, StreamSettings
from ..envs.synthetic_ui import SyntheticUIEnv, UIObservation
from .episode_marker import read_episode_marker as _read_marker
from .episode_catalog import episode_catalog, prune_cached_episodes
from .aligned_label_cache import load_or_compile
from . import raw_event_index
from .raw_event_index import RawEventIndex, raw_event_table
from .native_event_index import native_event_table, native_event_recipe
from .recorder import digest,state_snapshot
from .video_digests import replay_sidecar_digest, replay_video_digest
from .video import ffmpeg_path,decode_frames,decode_vfr_range,video_settings,verify_quality,capture_vfr_pts,VFR_TIME_BASE_DEN


DISTILL_SOURCES=('lumine2_distill_relabel','lumine2_distill_dagger','lumine2_distill_bootstrap')
# Short recordings are faster to parse directly when queried repeatedly.
_RAW_EVENT_CACHE_MIN_BYTES = 256 * 1024
_FRAME_CACHE_MIN_ROWS = 32


@lru_cache(maxsize=1)
def _raw_event_cache_recipe():
    sources = tuple(getsource(function) for function in (
        ReplayEnv._parse_raw_records, raw_event_table, native_event_table, RawInputEvent, identity, ns,
    ))
    return (b'legamer-raw-events-v3' + repr((pa.__version__, RAW_INPUT_EVENT_KINDS, native_event_recipe(), sources)).encode()
            + raw_event_index._SCHEMA.serialize().to_pybytes())


@lru_cache(maxsize=1)
def _frame_validation_recipe():
    sources = tuple(getsource(function) for function in (
        ReplayEnv._validate_frame_metadata, ReplayEnv._input_events, ReplayEnv._load_raw_records,
        ReplayEnv.outcomes.func, _ArrowRows, FrameRecord, ActionProfile,
        _validate_vfr_timing, capture_vfr_pts, _columnar_frame_metadata,
        RawEventIndex.__init__, RawEventIndex.__getitem__, RawEventIndex.__len__,
        RawEventIndex._event, RawEventIndex.validate_order,
    ))
    return (b'legamer-replay-frames-v2' + _raw_event_cache_recipe()
            + repr((VFR_TIME_BASE_DEN, np.__version__, sources)).encode())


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


def _validate_vfr_timing(rows):
    error = 'VFR index/capture timestamp mismatch'
    if isinstance(rows, _ArrowRows):
        columns = ('capture_ns', 'pts', 'time_base_num', 'time_base_den')
        selected = rows.table.select(columns)
        fields = selected.columns
        if len(rows) and all(field.type == pa.int64() and field.null_count == 0 for field in fields):
            capture, pts, numerator, denominator = (field.to_numpy() for field in fields)
            origin = int(capture[0])
            # Valid capture times are nonnegative int64. Keep the Python
            # integer arithmetic for unusual input that could overflow int64 subtraction.
            if capture.min() >= 0:
                ticks = (capture - origin) // (1_000_000_000 // VFR_TIME_BASE_DEN)
                if (pts[0] < 0 or np.any(pts[1:] <= pts[:-1]) or np.any(pts != ticks)
                        or np.any(numerator != 1) or np.any(denominator != VFR_TIME_BASE_DEN)):
                    raise ValueError(error)
                return
        rows = _ArrowRows(selected)
    origin = rows[0]['capture_ns']
    previous_pts = -1
    for row in rows:
        expected_pts = capture_vfr_pts(row['capture_ns'], origin)
        if (row['time_base_num'] != 1 or row['time_base_den'] != VFR_TIME_BASE_DEN
                or row['pts'] != expected_pts or row['pts'] <= previous_pts):
            raise ValueError(error)
        previous_pts = row['pts']


def _columnar_frame_metadata(table, outcomes, raw, episode_id):
    """Fast path for canonical Arrow rows; retain scalar errors for other inputs."""
    numbers = ('capture_ns', 'available_ns', 'frame_seq', 'video_index', 'event_begin', 'event_stop', 'width', 'height')
    names = ('frame_id', 'episode_id', 'stream_id', 'target_version', 'profile')
    if not table.num_rows or not episode_id or not set((*numbers, *names)).issubset(table.column_names):
        return None
    for columns, expected_type in ((numbers, pa.int64()), (names, pa.string())):
        if any(table[name].type != expected_type or table[name].null_count for name in columns):
            return None
    try:
        ids = [row['frame_id'] for row in outcomes]
        if any(not isinstance(value, str) for value in ids):
            return None
        outcome_ids = pa.array(ids, type=pa.string())
        done = np.fromiter((bool(row['task_done']) for row in outcomes), dtype=np.bool_, count=len(outcomes))
    except (KeyError, TypeError, pa.ArrowException):
        return None
    frame_ids = table['frame_id']
    if (outcome_ids.null_count or not pc.all(pc.equal(frame_ids, outcome_ids)).as_py()
            or not pc.all(pc.equal(table['episode_id'], episode_id)).as_py()
            or any(pc.any(pc.equal(table[key], '')).as_py() for key in ('frame_id', 'stream_id', 'target_version'))
            or pc.count_distinct(frame_ids).as_py() != table.num_rows
            or not pc.all(pc.is_in(table['profile'], value_set=pa.array([p.value for p in ActionProfile]))).as_py()):
        return None

    capture, available, sequence, index, begin, end, width, height = (
        table[name].to_numpy() for name in numbers
    )
    ordinal = np.arange(table.num_rows, dtype=np.int64)
    if (np.any(capture < 0) or np.any(available < capture) or np.any(available[1:] < available[:-1])
            or np.any(sequence != ordinal) or np.any(index != ordinal)
            or np.any(width < 2) or np.any(height < 2)
            or begin[0] != 0 or np.any(begin[1:] != end[:-1])
            or np.any(end < begin) or end[-1] != len(raw)):
        return None
    new_events = end > begin
    if np.any(raw.available[end[new_events] - 1] >= available[new_events]):
        return None
    targets = pc.dictionary_encode(table['target_version'].combine_chunks()).indices.to_numpy()
    changes = np.r_[True, targets[1:] != targets[:-1]]
    starts = np.maximum.accumulate(np.where(changes, ordinal, 0))
    completed = np.flatnonzero(done)
    terminal = -1
    if completed.size:
        pos = int(completed[0])
        stop = int(end[pos])
        terminal = raw[stop - 1].occurred_ns if stop else int(available[pos])
    return starts, terminal


class _FrameRecordRows(Sequence):
    """Typed row view over verified frame columns."""

    def __init__(self, table):
        self._rows = _ArrowRows(table)

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return (FrameRecord(**row) for row in self._rows)

    def __getitem__(self, position):
        row = self._rows[position]
        if isinstance(position, slice):
            return tuple(FrameRecord(**item) for item in row)
        return FrameRecord(**row)


def _read_marker_with_digest(path):
    content = path.read_bytes()
    return _read_marker(path, content=content), hashlib.sha256(content).hexdigest()


def _episode_markers(root, *, marker_reader=None, with_digest=False):
    with episode_catalog(root, enabled=marker_reader is None, read_only=with_digest) as catalog:
        read = marker_reader
        if read is None:
            read = catalog.read_with_digest if with_digest else catalog.read
        folder = Path(root) / 'meta' / 'episodes'
        markers = sorted(folder.glob('*.parquet'))
        for path in markers:
            yield path.stem, read(path)
        if catalog.db is not None and not catalog.read_only:
            prune_cached_episodes(catalog.db, 'markers_v1', folder.absolute(),
                                  listed={path.stem for path in markers})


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


def _asset_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('asset checksum/path mismatch')
    return path


def _verified_asset(root,relative,expected):
    content = _asset_path(root, relative).read_bytes()
    if hashlib.sha256(content).hexdigest()!=expected:
        raise ValueError('asset checksum/path mismatch')
    return content


class _VerifiedSignalAsset:
    """One immutable copy of the verified compressed label file."""

    def __init__(self, root, eid, marker):
        relative=f'signals/{eid}.parquet'
        expected=json.loads(marker['assets_json']).get(relative)
        if expected is None:raise ValueError('invalid asset manifest paths')
        self.content=_verified_asset(Path(root).resolve(),relative,expected)
        self.checksum=expected

    def open(self, *, metadata=None):
        return pq.ParquetFile(BufferReader(self.content), metadata=metadata)

    def read(self, *, columns=None):
        if columns is not None:
            # Read only available columns, so older signals may omit optional state.
            with self.open() as parquet:
                return parquet.read(columns=columns)
        return pq.read_table(BufferReader(self.content))


def _read_verified_signals(root,eid,marker,*,columns=None):
    asset=_VerifiedSignalAsset(root,eid,marker)
    return asset.read(columns=columns),asset.checksum


class ReplayEnv:
    """Read committed assets only. observations() never returns oracle labels.

    validate() reconstructs the synthetic dynamics and compares saved effects;
    it is an evaluator, not a counterfactual environment for altered actions.
    """
    def __init__(self,root,episode_id,*,ffmpeg=None,_columnar_frames=False,_marker=None,_episode_meta=None,_signal_checksum=None,_reuse_video_digest=False,_video_digest_read_only=False,_cached_file_digest=None,
                 _reuse_signal_digest=False):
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
        self._asset_checksums = assets
        self._reuse_video_digest = _reuse_video_digest
        self._reuse_signal_digest = _reuse_signal_digest
        self._cached_file_digest = _cached_file_digest
        video_asset = f'videos/screen/{episode_id}.mp4'
        signal_asset = f'signals/{episode_id}.parquet'
        event_assets = (f'raw/events/{episode_id}.jsonl', f'annotations/outcomes/{episode_id}.parquet')
        frame_asset = f'frames/screen/{episode_id}.parquet'
        for relative,checksum in assets.items():
            if relative == frame_asset or relative in event_assets:
                continue  # These readers verify the bytes they parse.
            if relative == signal_asset and _signal_checksum is not None:
                if _signal_checksum!=checksum:raise ValueError('asset checksum/path mismatch')
                continue  # The training loader already verified the exact Parquet buffer it decoded.
            p=(self.root/relative).resolve()
            if not p.is_relative_to(self.root) or not p.is_file():
                raise ValueError('asset checksum/path mismatch')
            if _reuse_video_digest and relative == video_asset:
                actual = replay_video_digest(p, self.root, read_only=_video_digest_read_only, cached=_cached_file_digest)
            elif _reuse_signal_digest and relative == signal_asset:
                actual = replay_sidecar_digest(p, self.root, cached=_cached_file_digest)
            else:
                actual = digest(p)
            if actual != checksum:
                raise ValueError('asset checksum/path mismatch')
        with pq.ParquetFile(BufferReader(_verified_asset(self.root, frame_asset, assets[frame_asset]))) as frames:
            table = frames.read()
        self.frames=_ArrowRows(table) if _columnar_frames else table.to_pylist()
        del table
        self.ffmpeg=ffmpeg_path(ffmpeg)
        if len(self.frames) != self.marker['frame_count']:
            raise ValueError('episode count mismatch')
        if not self.frames: raise ValueError('empty episode')
        target_starts = None
        if len(self.frames) >= _FRAME_CACHE_MIN_ROWS:
            recipe = (episode_id, self.source_kind, self.video.get('timing'), self.marker['event_count'],
                      assets[frame_asset], *(assets[name] for name in event_assets))
            key = hashlib.sha256(_frame_validation_recipe() + json.dumps(recipe).encode()).digest()

            compiled = False

            def compile_metadata():
                nonlocal compiled
                starts, terminal = self._validate_frame_metadata()
                compiled = True
                return pa.table({'target_start': starts},
                                metadata={b'terminal_ns': terminal.to_bytes(8, 'little', signed=True)})

            validation = load_or_compile(self.root / '.replay-frame-cache', episode_id, key, compile_metadata)
            terminal_bytes = (validation.schema.metadata or {}).get(b'terminal_ns', b'')
            if (validation.schema.remove_metadata() == pa.schema([('target_start', pa.int64())])
                and len(validation) == len(self.frames) and not validation['target_start'].null_count
                and len(terminal_bytes) == 8):
                terminal = int.from_bytes(terminal_bytes, 'little', signed=True)
                if terminal >= -1:
                    if not compiled:
                        # The receipt covers the verified row counts and relationships.
                        raw_name, outcomes_name = event_assets
                        raw_path = _asset_path(self.root, raw_name)
                        if replay_sidecar_digest(raw_path, self.root, cached=_cached_file_digest) != assets[raw_name]:
                            raise ValueError('asset checksum/path mismatch')
                        outcomes_path = _asset_path(self.root, outcomes_name)
                        outcomes_sha = (replay_sidecar_digest(outcomes_path, self.root, cached=_cached_file_digest)
                                        if self._reuse_video_digest else digest(outcomes_path))
                        if outcomes_sha != assets[outcomes_name]:
                            raise ValueError('asset checksum/path mismatch')
                    target_starts = validation['target_start'].to_numpy()
        if target_starts is None:
            target_starts, terminal = self._validate_frame_metadata()
        self._terminal_ns = terminal if terminal >= 0 else self.meta.end_ns
        if _columnar_frames:
            table = self.frames.table
            names = [field.name for field in fields(FrameRecord)]
            self._frame_index = FrameTimeIndex.from_validated_rows(
                episode_id, _FrameRecordRows(table.select(names)), table['available_ns'].to_numpy(), target_starts,
            )

    def _validate_frame_metadata(self):
        episode_id = self.episode_id
        raw = self._input_events()
        outcomes = self.outcomes
        if len(raw) != self.marker['event_count'] or len(outcomes) != len(self.frames):
            raise ValueError('episode count mismatch')
        if self.video.get('timing')=='capture-vfr-us-v1':
            _validate_vfr_timing(self.frames)
        if isinstance(self.frames, _ArrowRows) and isinstance(raw, RawEventIndex):
            metadata = _columnar_frame_metadata(self.frames.table, outcomes, raw, episode_id)
            if metadata is not None:
                raw.validate_order(episode_id, self.source_kind == 'synthetic')
                return metadata
        ids=set(); previous=-1; stop=0
        late_event = False
        terminal = -1
        names = [f.name for f in fields(FrameRecord)]
        target_starts = np.empty(len(self.frames), dtype=np.int64)
        previous_target = None
        target_start = 0
        for i,(row,outcome) in enumerate(zip(self.frames,outcomes)):
            f=FrameRecord(**{k:row[k] for k in names})
            if f.episode_id!=episode_id or f.frame_id in ids or f.frame_seq!=i or row['video_index']!=i or f.available_ns<previous:
                raise ValueError('frame PK/order mismatch')
            event_begin = integer_index(row['event_begin'])
            event_stop = integer_index(row['event_stop'])
            if event_begin!=stop or not stop<=event_stop<=len(raw) or outcome['frame_id']!=f.frame_id:
                raise ValueError('frame/event/outcome FK mismatch')
            if terminal < 0 and outcome['task_done']:
                terminal = raw[event_stop - 1].occurred_ns if event_stop else f.available_ns
            if not late_event and stop < event_stop:
                available = (raw.available[event_stop - 1] if isinstance(raw, RawEventIndex)
                             else raw[event_stop - 1].available_ns)
                late_event = available >= f.available_ns
            ids.add(f.frame_id); previous=f.available_ns; stop=event_stop
            if f.target_version != previous_target:
                target_start, previous_target = i, f.target_version
            target_starts[i] = target_start
        if stop!=len(raw): raise ValueError('unreferenced raw events')
        if late_event:
            raise ValueError('post-effect frame available before its event batch')
        if isinstance(raw, RawEventIndex):
            raw.validate_order(episode_id, self.source_kind == 'synthetic')
        else:
            ids=set(); previous=-1
            for i,r in enumerate(raw):
                if r.episode_id!=episode_id or r.sequence!=i or r.event_id in ids or r.available_ns<previous:
                    raise ValueError('raw PK/order mismatch')
                if self.source_kind=='synthetic' and r.occurred_ns%1_000_000: raise ValueError('synthetic replay expects exact codec milliseconds')
                ids.add(r.event_id); previous=r.available_ns
        return target_starts, terminal

    def _verified_event_asset(self, relative):
        return _verified_asset(self.root, relative, self._asset_checksums[relative])

    def _raw_asset(self):
        relative = f'raw/events/{self.episode_id}.jsonl'
        return _asset_path(self.root, relative), self._asset_checksums[relative]

    @staticmethod
    def _parse_raw_records(path, expected):
        checksum = hashlib.sha256()
        events = []
        parse_error = None
        with path.open('rb') as stream:
            for line in stream:
                checksum.update(line)
                if parse_error is None:
                    try:
                        for record in line.decode('utf-8').splitlines():
                            events.append(RawInputEvent(**json.loads(record)))
                    except (ValueError, TypeError) as error:
                        # Continue hashing so a modified asset reports a checksum error.
                        parse_error = error.with_traceback(None)
                        events.clear()
        if checksum.hexdigest() != expected:
            raise ValueError('asset checksum/path mismatch')
        if parse_error is not None:
            raise parse_error
        return events

    def _load_raw_records(self, *, strict=False):
        path, expected = self._raw_asset()
        if path.stat().st_size < _RAW_EVENT_CACHE_MIN_BYTES:
            return self._parse_raw_records(path, expected)
        # Cache schema and typed-record contract jointly version this derivative.
        key = hashlib.sha256(_raw_event_cache_recipe() + expected.encode()).digest()
        parsed = None
        native_verified = False

        def compile_events():
            nonlocal parsed, native_verified
            table = native_event_table(path, expected)
            if table is not None:
                native_verified = True
                return table
            parsed = self._parse_raw_records(path, expected)
            return raw_event_table(parsed)

        try:
            table = load_or_compile(self.root / '.replay-event-cache', self.episode_id, key, compile_events)
        except (pa.ArrowException, UnicodeError):
            if parsed is not None:
                return parsed  # Preserve historical payloads outside Arrow's compact types.
            raise
        if parsed is not None:
            return parsed
        if not native_verified:
            actual = digest(path) if strict else replay_sidecar_digest(path, self.root, cached=self._cached_file_digest)
            if actual != expected:
                raise ValueError('asset checksum/path mismatch')
        return RawEventIndex(table)

    @cached_property
    def raw(self):
        index = getattr(self, '_raw_index', None)
        if index is None:
            records = self._load_raw_records(strict=True)
            return records if isinstance(records, list) else list(records)
        path, expected = self._raw_asset()
        if digest(path) != expected:
            raise ValueError('asset checksum/path mismatch')
        return list(index)

    def _input_events(self, *, strict=False):
        index = getattr(self, '_raw_index', None)
        if index is not None:
            if strict:
                path, expected = self._raw_asset()
                if digest(path) != expected:
                    raise ValueError('asset checksum/path mismatch')
            return index
        if 'raw' in self.__dict__:
            return self.raw
        records = self._load_raw_records(strict=strict)
        if isinstance(records, RawEventIndex):
            self._raw_index = records
        else:
            self.raw = records
        return records

    def _input_events_between(self, start_ns, end_ns, *, limit):
        events = self._input_events()
        if isinstance(events, RawEventIndex):
            return events.recent_window(start_ns, end_ns, limit)
        event_time = attrgetter('available_ns')
        first = bisect_left(events, start_ns, key=event_time)
        stop = bisect_right(events, end_ns, lo=first, key=event_time)
        return events[max(first, stop - limit):stop], stop - first


    @cached_property
    def outcomes(self):
        content = self._verified_event_asset(f'annotations/outcomes/{self.episode_id}.parquet')
        return pq.read_table(BufferReader(content)).to_pylist()

    @staticmethod
    def _check_image(image,row):
        rgb = image.transpose(1, 2, 0)
        packed = rgb if rgb.flags.c_contiguous else rgb.tobytes()
        if hashlib.sha256(packed).hexdigest()!=row['decoded_image_sha256']:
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
                                height=int(first.get('frame_height',256)), copy=False)
        with closing(images):
            for row,image in zip(rows,images,strict=True):
                self._check_image(image,row)
                yield image.copy()

    def observations(self):
        count=0
        frame_h=int(self.frames[0].get('frame_height',256)); frame_w=int(self.frames[0].get('frame_width',256))
        for image in decode_frames(self.root/'videos'/'screen'/f'{self.episode_id}.mp4',
                                   ffmpeg=self.ffmpeg,width=frame_w,height=frame_h,copy=False):
            if count>=len(self.frames): raise ValueError('extra video frames')
            r=self.frames[count]
            self._check_image(image,r)
            yield UIObservation(image.copy(),r['goal_text'],f"{r['target_version']}:f{r['env_frame_seq']}",r['env_frame_seq'],r['target_version'],
                                r.get('cursor_visible',True),r.get('cursor_valid',True),(r['cursor_u'] or 0.,r['cursor_v'] or 0.),width=frame_w,height=frame_h,profile=self.meta.profile)
            count+=1
        if count!=len(self.frames): raise ValueError('missing video frames')

    def temporal_observations(self,*,frame_stack=4,frame_size=None):
        """Keep live recordings at captured size by default."""
        from ..core.frame_stack import RecentFrameStack
        if frame_size is None:
            if self.source_kind == 'window_capture':
                first = self.frames[0]
                frame_size = (int(first.get('frame_height', 256)), int(first.get('frame_width', 256)))
            else:
                frame_size = (256, 256)
        capture=json.loads(self.marker.get('capture_json') or '{}')
        contract=capture.get('deployment_contract') or {}
        ring=RecentFrameStack(frame_stack,frame_size=frame_size,
                             latest_tail=frame_stack==4 and contract.get('capture_target')=='window_client')
        with closing(self.observations()) as observations:
            for index, obs in enumerate(observations):
                row = self.frames[index]
                clip=ring.push(obs.image,capture_ns=row['capture_ns'],available_ns=row['available_ns'],frame_seq=row['frame_seq'],frame_id=row['frame_id'],target_version=row['target_version'])
                yield dict(clip,episode_id=self.episode_id,goal_text=obs.goal_text)

    def validate(self):
        if self._reuse_video_digest:
            for relative in (f'videos/screen/{self.episode_id}.mp4',
                             f'annotations/outcomes/{self.episode_id}.parquet'):
                if digest(_asset_path(self.root, relative)) != self._asset_checksums[relative]:
                    raise ValueError('asset checksum/path mismatch')
        if self._reuse_signal_digest:
            relative = f'signals/{self.episode_id}.parquet'
            if digest(_asset_path(self.root, relative)) != self._asset_checksums[relative]:
                raise ValueError('asset checksum/path mismatch')
        raw_events = self._input_events(strict=True)
        if self.source_kind in ('window_capture','video_import','teacher_adapter','lumine2_import')+DISTILL_SOURCES:
            count=sum(1 for _ in self.observations())
            return dict(frames_valid=True,frame_count=count,event_count=len(raw_events),synthetic_replay=False)
        env=SyntheticUIEnv(); env.reset(self.meta.seed,self.meta.split,self.meta.task_type)
        min_psnr=float('inf'); sum_mae=0.; exact=True
        for i,obs in enumerate(self.observations()):
            r=self.frames[i]
            raw=raw_events[r['event_begin']:r['event_stop']]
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
                    frame_count=len(self.frames),task_done=env._done,event_count=len(raw_events))
