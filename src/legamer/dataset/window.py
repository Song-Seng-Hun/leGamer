"""Torch-free causal assembler and episode-local video/action windows."""
import json
import math
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
from array import array
from bisect import bisect_left, bisect_right
from itertools import accumulate
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from itertools import islice
from operator import attrgetter, index as integer_index
from pathlib import Path
from struct import Struct
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from ..core import action_timing
from ..tools.stt_model_hash import file_sha256_read_session
from ..core.codec import ActionState,ActionStep,CHANNELS,KINDS
from ..core.schema import ns
from ..core.action_devices import PenValues, bits, NO_PEN
from ..core.action_v2 import ActionLabelV2,ActionStateV2,ActionStepV2,FALSE112,MotionSpec,encode_label,motion_config_kwargs
from .action_labels import decode_training_label
from .aligned_label_cache import load_or_compile
from .frame_stack_cache import TrainingStackPlan, MIN_STACK_ROWS, MAX_STACK_ROWS
from .decoded_frame_disk_cache import DecodedFrameDiskCache, DEFAULT_FRAME_DISK_BYTES, FRAME_BLOCK_SIZE
from ..core.action_registry import CHANNEL_TABLE_HASH
from ..core.window_labels import iter_window_labels, label_config_id, v2_label_config
from .replay import ReplayEnv,DISTILL_SOURCES,_ArrowRows,_VerifiedSignalAsset,_episode_markers,_read_verified_signals
from ..core.frame_stack import FRAME_PERIOD_NS, FrameTimeIndex, frame_stack_metadata, resize_frame, select_frame_stack


# Retain at least one maximum-sized plan (262,144 rows at 33 bytes per row).
_STACK_PLAN_CACHE_BYTES = 9 * 1024**2
_STACK_PLAN_CACHE_ENTRIES = 8
_TRAINING_ACTION_CACHE_ENTRIES = 512
_MAX_CACHED_ACTION_JSON_CHARS = 4096


@lru_cache(maxsize=1)
def _aligned_label_code_digest():
    # Compiler and packing changes invalidate existing derived tables.
    core = Path(iter_window_labels.__code__.co_filename).resolve().parent
    paths = (Path(__file__), *(core / name for name in (
        'window_labels.py', 'action_v2.py', 'action_registry.py', 'codec.py',
        'frame_stack.py', 'schema.py',
    )))
    return b''.join(sha256(path.read_bytes()).digest() for path in paths)


@lru_cache(maxsize=1)
def _training_tick_code_digest():
    return sha256(Path(__file__).with_name('mixed.py').read_bytes()).digest()


_RAW_CANDIDATE_MIN_ROWS = 32


@lru_cache(maxsize=1)
def _raw_training_tick_code_digest():
    return (_training_tick_code_digest() + _aligned_label_code_digest()
            + sha256(Path(__file__).with_name('action_labels.py').read_bytes()).digest())


@lru_cache(maxsize=1)
def _latency_schedule_code_digest():
    return _aligned_label_code_digest() + sha256(Path(action_timing.__file__).read_bytes()).digest()


class ObservationAssembler:
    def __init__(self,offsets_ns=(-150_000_000,-100_000_000,-50_000_000,0),*,frame_stack=1,frame_size=None,latest_tail=False):
        if not offsets_ns or any(type(x) is not int or x>0 for x in offsets_ns) or tuple(sorted(set(offsets_ns)))!=tuple(offsets_ns):
            raise ValueError('ordered unique causal offsets required')
        self.offsets_ns=tuple(offsets_ns)
        if frame_stack not in (1,4):raise ValueError('frame_stack must be1 or4')
        self.frame_stack=frame_stack
        self.frame_size=frame_size
        self.latest_tail=latest_tail

    def assemble(self,episode_id,decision_ns,frames,get_image,*,goal_text='',state=None,frame_decision_ns=None,_stack_images=np.stack,_resized_frames=None,_get_image_by_seq=False,_selection=None):
        ns(decision_ns)
        index = frames if isinstance(frames, FrameTimeIndex) else FrameTimeIndex(episode_id, frames)
        if index.episode_id!=episode_id:raise ValueError('cross-episode frame candidates')
        image_key = attrgetter('frame_seq' if _get_image_by_seq else 'frame_id')
        if self.frame_stack==4:
            frame_decision_ns = decision_ns if frame_decision_ns is None else frame_decision_ns
            ns(frame_decision_ns)
            if frame_decision_ns > decision_ns:
                raise ValueError('frame decision exceeds label decision')
            selection = (_selection if _selection is not None
                         else select_frame_stack(index, frame_decision_ns, latest_tail=self.latest_tail))
            clip = frame_stack_metadata(selection, decision_ns)
            clip.update(episode_id=episode_id, goal_text=goal_text,
                        state=state or ActionState(supported=(True,)+(False,)*62))
            if get_image is None:
                return clip
            if _resized_frames is None:
                images=[resize_frame(get_image(image_key(row)),self.frame_size) for row in selection[0]]
            else:
                images = []
                for row in selection[0]:
                    image = _resized_frames.get(row.frame_id)
                    if image is None:
                        image = resize_frame(get_image(image_key(row)), self.frame_size)
                        _resized_frames[row.frame_id] = image
                    images.append(image)
            if any(x.dtype!=np.uint8 or x.ndim!=3 or x.shape[0]!=3 or x.shape!=images[0].shape for x in images):raise ValueError('matching uint8 CHW frames required')
            clip['images'] = _stack_images(images)
            return clip
        targets = tuple(decision_ns+delta for delta in self.offsets_ns)
        positions = index.asof(tuple(max(-1, target) for target in targets))
        images=[]; ids=[]; pad=[]; age=[]; available=[]; versions=[]; previous=None;image_shape=None
        for target, position in zip(targets, positions):
            if position<0:
                if get_image is not None:
                    images.append(None)
                ids.append(None); pad.append(True); age.append(-1);available.append(-1);versions.append(None)
            else:
                r=index.rows[position]
                if get_image is not None:
                    image=get_image(image_key(r))
                    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[0]!=3: raise ValueError('uint8 CHW screen required')
                    if image_shape is not None and image.shape!=image_shape:raise ValueError('mixed frame shapes require a new observation window')
                    image_shape=image.shape
                    images.append(image)
                ids.append(r.frame_id); pad.append(r.frame_id==previous)
                age.append(target-r.capture_ns);available.append(r.available_ns);versions.append(r.target_version); previous=r.frame_id
        clip = dict(episode_id=episode_id,decision_ns=decision_ns,frame_ids=tuple(ids),
                    frame_pad_mask=np.array(pad,dtype=bool),frame_age_ns=np.array(age,dtype=np.int64),
                    goal_text=goal_text,state=state or ActionState(supported=(True,)+(False,)*62),
                    target_version=versions[-1] if ids[-1] is not None else '',frame_available_ns=tuple(available),frame_target_versions=tuple(versions))
        if get_image is not None:
            images = [np.zeros(image_shape or (3,256,256),np.uint8) if image is None else image for image in images]
            clip['images'] = np.stack(images)
        return clip


class DecodedFrameCache:
    def __init__(self,budget=128*1024*1024):
        if type(budget) is not int or budget<1: raise ValueError('positive cache byte budget required')
        self.budget=budget; self.items=OrderedDict(); self.bytes_used=0; self.decoder_opens=0; self.disk_hits=0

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


def _select_episode_ticks(cursor_indices, frame_stack, stride_range, rng):
    ticks = array('I')
    count = len(cursor_indices)
    dtype = np.dtype(f'=u{ticks.itemsize}')
    if stride_range == (1, 1) and count - 1 <= np.iinfo(dtype).max:
        if frame_stack == 1:
            selected = np.arange(count, dtype=dtype)
        else:
            selected = np.flatnonzero(cursor_indices >= 0).astype(dtype, copy=False)
        ticks.frombytes(memoryview(selected).cast('B'))
        return ticks

    tick = 0
    while tick < count:
        if frame_stack == 1 or cursor_indices[tick] >= 0:
            ticks.append(tick)
        tick += int(rng.integers(stride_range[0], stride_range[1] + 1))
    return ticks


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

    def __init__(self, index, *, durations=False, timed_episodes=None):
        self.index = index
        self.durations = durations
        self.timed_episodes = timed_episodes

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
            if offset and self.timed_episodes is not None:
                metadata = self.timed_episodes[eid]
                if metadata['aligned'] is not None:
                    if tick in metadata['state_boundaries']:
                        return FRAME_PERIOD_NS
                    times, positions = metadata['frame_index'].times, metadata['cursor_indices']
                    return int(times[positions[tick]] - times[positions[ticks[offset - 1]]])
            # Signal decision times are validated at a fixed cadence on load.
            return (tick - ticks[offset - 1] if offset else 1) * FRAME_PERIOD_NS
        return self.index.starts[episode] + offset


def _pen_values(payload, decoded_pen):
    if decoded_pen is None or not isinstance(payload, (str, bytes)):
        return PenValues.from_dict(json.loads(payload)).to_dict()
    values = decoded_pen.get(payload)
    if values is None:
        values = PenValues.from_dict(json.loads(payload)).to_dict()
        decoded_pen[payload] = values
    return values.copy()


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


def _signal_validation_rows(table, *extra_columns):
    columns = ('labeler_version', 'supported', 'loss_mask', *extra_columns)
    available = set(table.column_names)
    return _ArrowRows(table.select([column for column in columns if column in available]))


def _signal_order_matches(table, episode_id, start_ns):
    keys = table.select(['episode_id', 'tick_index', 'decision_ns'])
    if (keys.schema.types != [pa.string(), pa.int64(), pa.int64()]
            or start_ns + (keys.num_rows - 1) * FRAME_PERIOD_NS >= 2**63):
        # Retain Python comparisons for legacy Parquet types and avoid int64
        # wraparound when computing expected timestamps for a malformed table.
        return all(row['episode_id'] == episode_id and row['tick_index'] == i
                   and row['decision_ns'] == start_ns + i * FRAME_PERIOD_NS
                   for i, row in enumerate(_ArrowRows(keys)))

    offset = 0
    for batch in keys.to_batches(max_chunksize=32_768):
        ticks = np.arange(offset, offset + batch.num_rows, dtype=np.int64)
        expected = (episode_id, pa.array(ticks), pa.array(start_ns + ticks * FRAME_PERIOD_NS))
        if not all(pc.all(pc.equal(col, value), skip_nulls=False).as_py()
                   for col, value in zip(batch.columns, expected, strict=True)):
            return False
        offset += batch.num_rows
    return True


_IMPORT_SIGNAL_SOURCES = ('video_import', 'lumine2_import', *DISTILL_SOURCES)
_IMPORT_SIGNAL_RECEIPT_MIN_ROWS = 512


def _validate_import_signals(table, source_kind, eid, start_ns, checksum, cache_dir):
    def validate():
        if not _signal_order_matches(table, eid, start_ns):
            raise ValueError('invalid signal episode/tick order')
        if source_kind=='video_import':
            for row in _signal_validation_rows(table, 'action_json'):
                if row['labeler_version'] not in ('video-unlabeled-v1','idm-pseudo-v1'):raise ValueError('unknown video label version')
                if len(row.get('supported',()))!=63 or any(type(v) is not bool for v in row['supported']):raise ValueError('invalid video support mask')
                if row['loss_mask'] and (row['labeler_version']!='idm-pseudo-v1' or not row.get('action_json')):raise ValueError('unlabeled video cannot supervise actions')
        if source_kind=='lumine2_import':
            for row in _signal_validation_rows(table, 'input_state_known', 'action_json'):
                if row['labeler_version']!='lumine2-raw-v1' or len(row.get('supported',()))!=63:
                    raise ValueError('invalid Lumine2 label contract')
                if row['loss_mask'] and (not row.get('input_state_known') or not row.get('action_json')):
                    raise ValueError('Lumine2 action missing causal state')
        if source_kind in DISTILL_SOURCES:
            for row in _signal_validation_rows(table, 'input_state_known', 'action_json'):
                if row['labeler_version']!='lumine2-distill-v1' or len(row.get('supported',()))!=63:
                    raise ValueError('invalid distillation label contract')
                if row['loss_mask'] and (not row.get('input_state_known') or not row.get('action_json')):
                    raise ValueError('distillation label missing state/action')

    if cache_dir is None or table.num_rows < _IMPORT_SIGNAL_RECEIPT_MIN_ROWS:
        validate()
        return

    # The caller already verified the source bytes. Only reuse the validation verdict.
    recipe = json.dumps((source_kind, eid, start_ns, pa.__version__, np.__version__)).encode()
    key = sha256(b'legamer-import-signal-validation-v1' + _aligned_label_code_digest()
                 + bytes.fromhex(checksum) + recipe).digest()
    receipt = pa.table({'validated_rows': [table.num_rows]})

    def compile_receipt():
        validate()
        return receipt

    load_or_compile(cache_dir, f'{eid}.import-signal-validation', key,
                    compile_receipt, validate=receipt.equals)


_ALIGNED_LABEL_BATCH_ROWS = 256
_V2_WINDOW_MASKS = ('held_before', 'supported')
_RAW_V2_MASK_CACHE_MIN_ROWS = 512


def _pack_v2_window_masks(table, config_id):
    metadata_keys = ('labeler_version', 'action_format', 'channel_table_hash',
                     'compiler_config_id', 'loss_mask', 'input_state_known')
    metadata = table.select([key for key in metadata_keys if key in table.column_names])
    for row in _ArrowRows(metadata):
        if (row['labeler_version'] != 'window-labeled-v2' or row.get('action_format') != 'action-v2'
                or row.get('channel_table_hash') != CHANNEL_TABLE_HASH
                or row.get('compiler_config_id') != config_id):
            raise ValueError('v2 window label contract mismatch')
        if row['loss_mask'] and not row.get('input_state_known'):
            raise ValueError('v2 label without observed state')

    messages = ('v2 held state mismatch', 'v2 supported mask mismatch')
    for key, message in zip(_V2_WINDOW_MASKS, messages, strict=True):
        if key not in table.column_names:
            raise ValueError(message)
    packed_masks = tuple(np.empty((table.num_rows, 14), dtype=np.uint8) for _ in _V2_WINDOW_MASKS)
    offset = 0
    for batch in table.select(_V2_WINDOW_MASKS).to_batches(max_chunksize=1024):
        end = offset + batch.num_rows
        for column, packed, message in zip(batch.columns, packed_masks, messages, strict=True):
            kind = column.type
            if (not (pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind))
                    or column.null_count or not pc.all(pc.equal(pc.list_value_length(column), 112)).as_py()):
                raise ValueError(message)
            flat = column.flatten()
            if pa.types.is_dictionary(flat.type):
                flat = flat.dictionary_decode()
            if not pa.types.is_boolean(flat.type) or flat.null_count:
                raise ValueError(message)
            packed[offset:end] = np.packbits(flat.to_numpy(zero_copy_only=False).reshape(-1, 112), axis=1)
        offset = end
    return packed_masks


def _packed_window_mask_views(table):
    masks = []
    for name in _V2_WINDOW_MASKS:
        column = table[name]
        packed = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
        width = packed.type.byte_width
        masks.append(np.frombuffer(packed.buffers()[1], dtype=np.uint8, count=len(packed) * width,
                                   offset=packed.offset * width).reshape(-1, width))
    return tuple(masks)


def _raw_v2_window_masks(table, config_id, checksum, cache_dir, eid):
    if cache_dir is None or table.num_rows < _RAW_V2_MASK_CACHE_MIN_ROWS:
        return _pack_v2_window_masks(table, config_id)
    key = sha256(b'legamer-raw-window-masks-v1' + _aligned_label_code_digest() + bytes.fromhex(checksum))
    key.update(json.dumps((eid, config_id, pa.__version__, np.__version__)).encode())
    key = key.digest()
    schema = pa.schema([(name, pa.binary(14)) for name in _V2_WINDOW_MASKS],
                       metadata={b'window_mask_key': key})

    def pack_table():
        arrays = [pa.Array.from_buffers(pa.binary(14), len(mask), [None, pa.py_buffer(mask)])
                  for mask in _pack_v2_window_masks(table, config_id)]
        return pa.Table.from_arrays(arrays, schema=schema)

    def validate(cached):
        return (cached.num_rows == table.num_rows and cached.schema.equals(schema, check_metadata=True)
                and all(not column.null_count for column in cached.columns))

    cached = load_or_compile(cache_dir, f'{eid}.raw-v2-masks', key, pack_table, validate=validate)
    return _packed_window_mask_views(cached)


_ALIGNED_SIGNAL_SCHEMA = pa.schema([('decision_ns', pa.int64())])


def _validate_aligned_signal_projection(table):
    return (table.schema.equals(_ALIGNED_SIGNAL_SCHEMA, check_metadata=True)
            and table.num_rows > 0 and not table['decision_ns'].null_count)


# Compiler-generated window labels share the motion contract and row mask.
# Save double precision and the original int/float tags for exact round trips.
_ALIGNED_ACTION = Struct('<dd b B 28s')
_NEUTRAL_COMMANDS = ActionStepV2.commands
_NEUTRAL_PACKED_COMMANDS = bytes(28)
_COMMAND_GROUPS = tuple(tuple((byte >> shift) & 3 for shift in (0, 2, 4, 6))
                        for byte in range(256))


def _pack_aligned_action(step, *, motion, observed_label_mask):
    ActionLabelV2(step, observed_label_mask, motion=motion, profile=motion.profile)
    if step.text is not None:
        raise ValueError('aligned window labels contain physical input only')
    commands = _NEUTRAL_PACKED_COMMANDS
    if step.commands != _NEUTRAL_COMMANDS:
        codes = iter(step.commands)
        commands = bytes(a | (b << 2) | (c << 4) | (d << 6) for a, b, c, d in zip(codes, codes, codes, codes))
    flags = (KINDS.index(step.kind) << 2) | (type(step.dx) is int) | ((type(step.dy) is int) << 1)
    return _ALIGNED_ACTION.pack(step.dx, step.dy, step.wheel_y, flags, commands)


_LAZY_SIGNAL_MIN_BYTES = 64 * 1024
_SIGNAL_GROUP_CACHE_BYTES = 1024 * 1024
_SIGNAL_GROUP_CACHE_SIZE = 4
_SIGNAL_FOOTER_CACHE_SIZE = 8
_MAX_SIGNAL_FOOTER_BYTES = 128 * 1024


class _ParquetSignalRows(Sequence):
    """Decode one verified Parquet row group at a time, shared across episodes."""

    def __init__(self, asset, columns, cache, footer_cache):
        self.asset = asset
        self.columns = columns
        self.cache = cache
        self.footer_cache = footer_cache
        with asset.open() as parquet:
            footer = parquet.metadata
            self.ends = tuple(accumulate(footer.row_group(i).num_rows
                                         for i in range(footer.num_row_groups)))
        self._remember_footer(footer)

    def _remember_footer(self, footer):
        if footer.serialized_size <= _MAX_SIGNAL_FOOTER_BYTES:
            # Only reuse metadata with the identical verified byte snapshot.
            cache = self.footer_cache
            cache[self.asset] = footer
            if len(cache) > _SIGNAL_FOOTER_CACHE_SIZE:
                cache.popitem(last=False)

    @property
    def table(self):
        return self.asset.read(columns=self.columns)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def _group(self, index):
        key = (self.asset, index)
        rows = self.cache.get(key)
        if rows is not None:
            self.cache.move_to_end(key)
            return rows
        footer = self.footer_cache.get(self.asset)
        with self.asset.open(metadata=footer) as parquet:
            rows = _ArrowRows(parquet.read_row_group(index, columns=self.columns))
            if footer is None:
                self._remember_footer(parquet.metadata)
            else:
                self.footer_cache.move_to_end(self.asset)
        if rows.table.nbytes <= _SIGNAL_GROUP_CACHE_BYTES:
            if len(self.cache) >= _SIGNAL_GROUP_CACHE_SIZE:
                self.cache.popitem(last=False)
            self.cache[key] = rows
        return rows

    def __iter__(self):
        for group in range(len(self.ends)):
            yield from self._group(group)

    def __getitem__(self, position):
        if isinstance(position, slice):
            start, stop, step = position.indices(len(self))
            if step != 1:
                return [self[i] for i in range(start, stop, step)]
            rows = []
            while start < stop:
                group = bisect_right(self.ends, start)
                first = self.ends[group-1] if group else 0
                end = min(stop, self.ends[group])
                rows.extend(self._group(group)[start-first:end-first])
                start = end
            return rows
        i = integer_index(position)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(position)
        group = bisect_right(self.ends, i)
        return self._group(group)[i-(self.ends[group-1] if group else 0)]


class _VerifiedCaptureSignals(Sequence):
    """Read canonical rows on demand when aligned labels own the training path."""

    def __init__(self, replay, count):
        self.replay = replay
        self.count = count

    @property
    def table(self):
        replay = self.replay
        table, _ = _read_verified_signals(replay.root, replay.episode_id, replay.marker)
        return table.drop(_V2_WINDOW_MASKS)

    def __len__(self):
        return self.count

    def __iter__(self):
        return iter(_ArrowRows(self.table))

    def __getitem__(self, position):
        return _ArrowRows(self.table)[position]


class LeGamerWindowDataset:
    """One sample per recorded canonical tick; optional media is not auto-enabled.

    Indexed VFR recordings decode a short frame range on a cache miss.
    Replay and unindexed media keep the sequential path, with a byte-bounded LRU.
    """
    def __init__(self,root,*,split,horizon=4,cache_bytes=128*1024*1024,ffmpeg=None,frame_stack=1,tick_stride_range=(1,1),seed=0,frame_size=None,action_format='action-v1',_episode_inputs=None,_dataset_info=None,_executable_suffix=False,latency_replay=None,frame_disk_cache=None,frame_disk_cache_bytes=DEFAULT_FRAME_DISK_BYTES):
        if split not in ('train','eval') or horizon not in (4,8): raise ValueError('invalid split/horizon')
        if action_format not in ('action-v1','action-v2'):raise ValueError('unknown dataset action format')
        self.action_format=action_format;self.is_v2=action_format=='action-v2'
        info = _dataset_info
        if info is None:
            info = json.loads((Path(root)/'meta/info.json').read_text(encoding='utf8'))
        if info.get('action_format','action-v1')!=action_format:raise ValueError('dataset action format mismatch; v1 policy requires v1 data until Step B')
        from ..core.deployment import DeploymentContract
        self.deployment_contract=DeploymentContract.from_dict(info['deployment_contract']) if info.get('deployment_contract') is not None else None
        if frame_size is None:
            from ..core.vision_geometry import LEGACY_SQUARE_HW
            frame_size=self.deployment_contract.frame_size if self.deployment_contract is not None else LEGACY_SQUARE_HW
        if self.deployment_contract is not None and (not self.is_v2 or tuple(frame_size)!=self.deployment_contract.frame_size or frame_stack!=4):raise ValueError('dataset deployment spatial/format mismatch')
        self.align_state = self.deployment_contract is not None and self.deployment_contract.capture_target == 'window_client'
        self.first_action_index = int(_executable_suffix and self.align_state)
        if latency_replay is not None and (not self.first_action_index or split!='train'):
            raise ValueError('latency replay requires verified selected-window executable-suffix training')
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
        self.assembler=ObservationAssembler(frame_stack=frame_stack,frame_size=frame_size if frame_stack==4 else None,
                                            latest_tail=self.align_state)
        self.cache=DecodedFrameCache(cache_bytes)
        self.frame_disk_cache = (DecodedFrameDiskCache(frame_disk_cache, frame_disk_cache_bytes)
                                 if frame_disk_cache is not None else None)
        self._frame_cache_namespace = object()
        if len(tick_stride_range)!=2 or any(type(x) is not int or x<1 for x in tick_stride_range) or tick_stride_range[1]<tick_stride_range[0]:raise ValueError('ordered positive tick stride range required')
        self.tick_stride_range=tuple(tick_stride_range);rng=np.random.default_rng(seed)
        if latency_replay is not None and self.tick_stride_range != (1, 1):
            raise ValueError('latency replay requires unit tick stride')
        self.episodes={}
        self._stack_plans = OrderedDict()
        self._training_actions = OrderedDict() if split == 'train' else None
        self._stack_plan_bytes = 0
        with (file_sha256_read_session(batch_writes=True) if split == 'train' else nullcontext()) as cached_digest:
            episode_ticks = self._load_episodes(_episode_inputs, ffmpeg, frame_stack, rng, latency_replay, cached_digest)
        self.episode_ids=list(self.episodes)
        self.index = _TickIndex(episode_ticks)
        if not self.index: raise ValueError('no episodes in requested split')
        self.tick_dt = _TickMap(self.index, durations=True, timed_episodes=self.episodes if self.align_state else None)
        self.tick_lookup = _TickMap(self.index)

    def _load_episodes(self, _episode_inputs, ffmpeg, frame_stack, rng, latency_replay, cached_digest):
        episode_ticks = {}
        signal_cache = OrderedDict()
        footer_cache = OrderedDict()
        label_cache_dir = None
        if self.split == 'train' and not any(
            (base/'staging_manifest.json').is_file() for base in (self.root, self.root.parent)
        ):
            label_cache_dir = self.root/'.aligned-label-cache'
        mask_cache_dir = label_cache_dir if self.is_v2 else None
        episode_inputs = _episode_inputs if _episode_inputs is not None else (
            (eid, marker, json.loads(marker['meta_json']), None)
            for eid, marker in _episode_markers(self.root)
        )
        for eid, marker, meta, verified_signals in episode_inputs:
            if meta['split'] != self.split: continue
            asset = verified_signals if verified_signals is not None else _VerifiedSignalAsset(self.root,eid,marker)
            checksum = asset.checksum
            replay = ReplayEnv(self.root, eid, ffmpeg=ffmpeg, _columnar_frames=True, _marker=marker,
                               _episode_meta=meta, _signal_checksum=checksum,
                               _reuse_video_digest=self.split == 'train', _cached_file_digest=cached_digest)
            if self.deployment_contract is not None:
                capture=json.loads(marker['capture_json'])
                self.deployment_contract.match(capture.get('deployment_contract'))
                target=capture.get('capture_target','window_client')
                if target!=self.deployment_contract.capture_target:raise ValueError('dataset capture target mismatch')
            projection_key = None
            projection = None
            if mask_cache_dir is not None and frame_stack == 4 and replay.source_kind == 'window_capture':
                key = sha256(b'legamer-aligned-signal-decisions-v1' + _aligned_label_code_digest()
                             + bytes.fromhex(checksum))
                key.update(json.dumps((eid, replay.meta.start_ns, self.label_config_id,
                                       pa.__version__, np.__version__)).encode())
                projection_key = key.digest()
                projection = load_or_compile(mask_cache_dir, f'{eid}.aligned-signal-decisions',
                                             projection_key, validate=_validate_aligned_signal_projection)

            signal_table = asset.read() if projection is None else projection
            signals = _ArrowRows(signal_table)
            if replay.source_kind in _IMPORT_SIGNAL_SOURCES:
                _validate_import_signals(signal_table, replay.source_kind, eid, replay.meta.start_ns,
                                         checksum, label_cache_dir)
            elif projection is None and not _signal_order_matches(signal_table, eid, replay.meta.start_ns):
                raise ValueError('invalid signal episode/tick order')
            packed_masks = None
            if replay.source_kind == 'window_capture' and self.is_v2:
                if projection is None:
                    packed_masks = _raw_v2_window_masks(signal_table, self.label_config_id,
                                                        checksum, mask_cache_dir, eid)
                    signals = _ArrowRows(signal_table.drop(_V2_WINDOW_MASKS))
            elif replay.source_kind=='window_capture':
                from ..core.window_labels import LABELER_VERSION,CONFIG_ID
                for row in _signal_validation_rows(signal_table, 'compiler_config_id', 'input_state_known'):
                    if row['labeler_version']==LABELER_VERSION:
                        if row.get('compiler_config_id')!=CONFIG_ID:raise ValueError('unknown window label compiler')
                        if len(row.get('supported',()))!=63 or any(type(x) is not bool for x in row['supported']):raise ValueError('invalid supported mask')
                        if row['loss_mask'] and not row.get('input_state_known'):raise ValueError('label without causal held state')
                    elif row['labeler_version']!='window-unlabeled-v1':raise ValueError('unknown window label version')
            if replay.source_kind=='teacher_adapter':
                for row in _signal_validation_rows(signal_table, 'action_json'):
                    if row['labeler_version']!='teacher-adapter-v1' or len(row.get('supported',()))!=63:raise ValueError('invalid teacher label contract')
                    if row['loss_mask'] and not row.get('action_json'):raise ValueError('teacher action missing')
            terminal = replay._terminal_ns
            frame_table = replay.frames.table
            frame_index = replay._frame_index
            cursor_columns = ('cursor_valid','cursor_u','cursor_v','cursor_visible','client_width','client_height')
            cursor_rows = _ArrowRows(frame_table.select([k for k in cursor_columns if k in frame_table.column_names]))
            align_labels = (self.is_v2 and frame_stack == 4 and replay.source_kind == 'window_capture'
                            and 'pen_state_json' not in signal_table.column_names)
            replay_publications = latency_replay is not None and align_labels
            valid = None
            if align_labels and self.align_state and replay.meta.profile == 'ui_client_px':
                valid = frame_table['cursor_valid'].fill_null(False).to_numpy(zero_copy_only=False)
            boundaries = set()
            if replay_publications:
                # Every publication participates in the latest-wins read, including invalid cursor state.
                cursor_indices = np.arange(len(frame_index.rows), dtype=np.intp)
            else:
                cursor_indices = frame_index.asof(signals.table['decision_ns'].to_numpy())
                eligible = cursor_indices
                if valid is not None:
                    eligible = np.where((cursor_indices >= 0) & valid[np.maximum(cursor_indices, 0)], cursor_indices, -1)
                ticks = _select_episode_ticks(eligible, frame_stack, self.tick_stride_range, rng)
                if align_labels and len(ticks) > 1:
                    # Fixed-rate ticks can point at the same capture publication during a gap.
                    tick_values = np.asarray(ticks)
                    frame_positions = cursor_indices[tick_values]
                    keep = np.r_[True, frame_positions[1:] != frame_positions[:-1]]
                    ticks = array(ticks.typecode)
                    tick_values = tick_values[keep]
                    ticks.frombytes(tick_values.tobytes())
                    if valid is not None:
                        recoveries = np.flatnonzero(
                            (eligible[1:] >= 0) & (eligible[:-1] < 0) & (cursor_indices[:-1] >= 0)
                        ) + 1
                        recovery = np.searchsorted(recoveries, tick_values, side='right')
                        boundaries.update(tick_values[1:][recovery[1:] != recovery[:-1]].tolist())
            action_windows = None
            aligned = None
            aligned_key = None
            if align_labels and not replay_publications:
                aligned, aligned_key = self._align_episode_labels(
                    replay, frame_table, frame_index.times, np.unique(cursor_indices))
            if replay_publications:
                ticks, boundaries, (aligned, aligned_key), action_windows = self._latency_episode_schedule(
                    replay, frame_table, frame_index.times, valid, latency_replay, terminal)
            if aligned is not None:
                if projection is None and projection_key is not None:
                    decisions = signal_table.select(['decision_ns']).replace_schema_metadata(None)
                    if _validate_aligned_signal_projection(decisions):
                        load_or_compile(mask_cache_dir, f'{eid}.aligned-signal-decisions', projection_key,
                                        lambda: decisions, validate=_validate_aligned_signal_projection)
                signals = _VerifiedCaptureSignals(replay, len(signals))
                packed_masks = None
            else:
                # A different alignment setup can require the original labels.
                if projection is not None:
                    signal_table = asset.read()
                    packed_masks = _raw_v2_window_masks(signal_table, self.label_config_id,
                                                        checksum, mask_cache_dir, eid)
                    signals = _ArrowRows(signal_table.drop(_V2_WINDOW_MASKS))
                table = signals.table
                if table.nbytes >= _LAZY_SIGNAL_MIN_BYTES and len(asset.content) <= table.nbytes // 2:
                    signals = _ParquetSignalRows(asset, table.column_names, signal_cache, footer_cache)
            # Avoid retaining the initialization-only connection callable on a worker's replay.
            replay._cached_file_digest = None
            replay.__dict__.pop('raw', None)
            replay.__dict__.pop('_raw_index', None)
            replay.__dict__.pop('outcomes', None)
            cached_resize = None
            disk_resize = False
            frame_size = self.assembler.frame_size
            if (self.deployment_contract is None and isinstance(frame_size, (tuple, list))
                and len(frame_size) == 2 and all(type(side) is int and side > 0 for side in frame_size)):
                source_pixels = math.prod(int(frame_table[name][0].as_py()) if name in frame_table.column_names else 256
                                          for name in ('frame_height', 'frame_width'))
                if math.prod(frame_size) < source_pixels:
                    cached_resize = tuple(frame_size)
                    disk_resize = 2 * math.prod(frame_size) <= source_pixels
            self.episodes[eid]=dict(aligned=aligned,aligned_key=aligned_key,replay=replay,signals=signals,terminal_ns=terminal,packed_masks=packed_masks,
                cached_resize=cached_resize, disk_resize=disk_resize,
                frame_records=frame_index.rows,frame_index=frame_index,cursor_indices=cursor_indices,cursor_rows=cursor_rows,
                goal_text=frame_table['goal_text'][0].as_py(),
                stack_signal_sha=checksum, image_index=None,
                ticks=ticks,state_boundaries=boundaries,replay_action_windows=action_windows)
            if ticks:
                episode_ticks[eid] = ticks
        return episode_ticks

    def __len__(self): return len(self.index)

    def _frame_id_index(self, eid):
        episode = self.episodes[eid]
        if episode['image_index'] is None:
            table = episode['replay'].frames.table
            episode['image_index'] = {fid: i for i, fid in enumerate(table['frame_id'].to_pylist())}
        return episode['image_index']

    def frame_image(self,eid,frame_id,*,disk_lookup=None):
        return self._frame_image_at(eid, self._frame_id_index(eid)[frame_id], disk_lookup=disk_lookup)

    def _sequence_status(self, replay, lookup, sequence_states):
        eid = replay.episode_id
        if sequence_states is not None and eid in sequence_states:
            return sequence_states[eid]
        disk = self.frame_disk_cache
        try:
            key = disk.sequence_key(replay)
        except OSError:
            return None, False
        result = key, disk.sequence_verified(key, lookup=lookup)
        if sequence_states is not None:
            sequence_states[eid] = result
        return result

    def _frame_image_at(self, eid, index, *, disk_lookup=None, verified_sequences=None,
                        cold_chunk_blocks=None):
        key=(self._frame_cache_namespace,eid,index); image=self.cache.get(key)
        if image is not None: return image
        replay=self.episodes[eid]['replay']
        disk = self.frame_disk_cache
        start = index if disk is None else (index // FRAME_BLOCK_SIZE) * FRAME_BLOCK_SIZE
        stop = min(start + FRAME_BLOCK_SIZE, len(replay.frames))
        sequence_key = None
        verified = replay.indexed_video
        if disk is not None:
            with (disk.read_session() if disk_lookup is None else nullcontext(disk_lookup)) as lookup:
                if not verified and 0 <= index < len(replay.frames):
                    sequence_key, verified = self._sequence_status(replay, lookup, verified_sequences)
                images = disk.read(replay, start, stop, lookup=lookup) if verified else None
            if images is not None:
                self.cache.disk_hits += 1
                for i, frame in enumerate(images, start):
                    self.cache.put((self._frame_cache_namespace,eid,i),frame)
                return images[index-start]

        self.cache.decoder_opens += 1
        if replay.indexed_video:
            images = replay.indexed_images(start, stop)
            if disk is not None:
                disk.write(replay, start, images)
            for i, frame in enumerate(images, start):
                self.cache.put((self._frame_cache_namespace,eid,i),frame)
            return images[index-start]

        blocks = {start: []} if sequence_key is not None else {}
        if blocks and not verified and cold_chunk_blocks is not None and not disk.read_only:
            first = replay.frames[0]
            height, width = (int(first.get(name, 256)) for name in ('frame_height', 'frame_width'))
            block_bytes = FRAME_BLOCK_SIZE * height * width * 3
            capacity = max(1, min(disk.budget, 32 * 1024**2) // block_bytes)
            if capacity > 1:
                # Keep the immediate request first. Admit only blocks the chunk uses.
                extra = (block for block in cold_chunk_blocks(eid) if block != start)
                blocks.update((block, []) for block in islice(extra, capacity - 1))

        selected = None
        for i, obs in enumerate(replay.observations()):
            self.cache.put((self._frame_cache_namespace,eid,i),obs.image)
            if i == index:
                selected = obs.image
            block = blocks.get((i // FRAME_BLOCK_SIZE) * FRAME_BLOCK_SIZE)
            if block is not None:
                block.append(obs.image)
        if selected is None:
            raise ValueError('missing decoded frame')
        if sequence_key is not None:
            try:
                verified = disk.sequence_key(replay) == sequence_key
            except OSError:
                verified = False
            if verified:
                with disk.buffered_writes() as enqueue:
                    for block_start, images in blocks.items():
                        disk.write(replay, block_start, images, enqueue=enqueue)
                    disk.mark_sequence_verified(sequence_key, enqueue=enqueue)
                if verified_sequences is not None:
                    verified_sequences[eid] = sequence_key, disk.sequence_verified(sequence_key, lookup=disk_lookup)
            elif verified_sequences is not None:
                verified_sequences.pop(eid, None)
        return selected

    def __getitem__(self, index):
        return self._sample(*self.index[index])

    def _decode_aligned_action(self, row, packed_mask):
        dx, dy, wheel, flags, commands = _ALIGNED_ACTION.unpack(row['packed_action'])
        if flags & 1:
            dx = int(dx)
        if flags & 2:
            dy = int(dy)
        tick = row['tick_index']
        codes = (_NEUTRAL_COMMANDS if commands == _NEUTRAL_PACKED_COMMANDS
                 else tuple(code for byte in commands for code in _COMMAND_GROUPS[byte]))
        step = ActionStepV2(str(tick), tick * 50, dx=dx, dy=dy, wheel_y=wheel,
                            kind=KINDS[flags >> 2], commands=codes)
        carrier = ActionLabelV2(step, _unpack_mask(packed_mask), motion=self.motion,
                                profile=self.motion.profile)
        return step, carrier

    def _align_episode_labels(self, replay, frame_table, frame_times, positions):
        eid = replay.episode_id
        aligned = aligned_key = None
        anchors = {int(frame_times[i]) for i in positions if i >= 0}
        offsets = range(-1, self.horizon)
        label_times = sorted({anchor + offset * FRAME_PERIOD_NS
                              for anchor in anchors for offset in offsets
                              if anchor + offset * FRAME_PERIOD_NS >= replay.meta.start_ns})
        if label_times:
            def compile_table():
                label_frames = _ArrowRows(frame_table.select([
                    key for key in ('episode_id', 'frame_id', 'available_ns',
                                    'input_observed_until_ns', 'input_end_reason')
                    if key in frame_table.column_names
                ]))
                labels = iter_window_labels(
                    replay._input_events(), label_frames, start_ns=replay.meta.start_ns, input_enabled=True,
                    action_format=self.action_format, motion=self.motion, decisions=label_times,
                    _encode_v2=_pack_aligned_action,
                )
                batches = []
                while batch := list(islice(labels, _ALIGNED_LABEL_BATCH_ROWS)):
                    batches.append(pa.Table.from_pylist(batch))
                    del batch
                # Some batches may contain only masked actions or no rejection reasons.
                table = pa.concat_tables(batches, promote_options='default')
                for name, mask in zip(_V2_WINDOW_MASKS, _pack_v2_window_masks(table, self.label_config_id), strict=True):
                    column = pa.Array.from_buffers(pa.binary(mask.shape[1]), len(mask),
                                                   [None, pa.py_buffer(mask)])
                    table = table.set_column(table.schema.get_field_index(name), name, column)
                action = table['action_json'].cast(pa.binary(_ALIGNED_ACTION.size))
                table = table.set_column(table.schema.get_field_index('action_json'), 'packed_action', action)
                for name in ('motion_json', 'channel_table_hash', 'compiler_config_id',
                             'episode_id', 'labeler_version', 'action_format', 'control_source'):
                    i = table.schema.get_field_index(name)
                    table = table.set_column(i, name, table[name].dictionary_encode())
                return table

            key = sha256(_aligned_label_code_digest())
            for relative in (f'frames/screen/{eid}.parquet', f'raw/events/{eid}.jsonl'):
                key.update(bytes.fromhex(replay._asset_checksums[relative]))
            key.update(json.dumps((eid, replay.meta.start_ns, self.label_config_id)).encode())
            key.update(np.asarray(label_times, dtype='<i8').tobytes())
            aligned_key = key.digest()
            table = load_or_compile(
                self.root / '.aligned-label-cache', eid, aligned_key, compile_table,
            )
            aligned = (_ArrowRows(table.drop(_V2_WINDOW_MASKS)), _packed_window_mask_views(table),
                       np.asarray(label_times, dtype=np.int64))
        return aligned, aligned_key

    def _latency_episode_schedule(self, replay, frame_table, frame_times, valid, timing, terminal):
        alignment = None

        def compile_schedule():
            nonlocal alignment
            capture_times = frame_table['capture_ns'].to_numpy()
            observations = [(tick, int(available), int(capture), False) for tick, (available, capture)
                            in enumerate(zip(frame_times, capture_times, strict=True))]
            unavailable = () if valid is None else np.flatnonzero(~valid)
            arrivals = list(timing.arrivals(observations, self.horizon, unavailable_ticks=unavailable))
            selected = [row[0] for row in arrivals]
            alignment = self._align_episode_labels(replay, frame_table, frame_times, selected)
            aligned, _ = alignment
            motion_for_tick = None
            if aligned is not None and replay.meta.profile == 'ui_client_px':
                motion_for_tick = self._replay_cursor_labels(aligned, frame_times, terminal)
            windows = timing.windows_for_arrivals(arrivals, self.horizon, motion_for_tick=motion_for_tick)
            if type(timing) is not action_timing.LatencyReplay:
                action_windows = np.zeros((len(frame_times), 2), dtype=np.uint8)
                for tick, first, stop in windows:
                    action_windows[tick] = first, stop
                return array('I', selected), {row[0] for row in arrivals if row[-1]}, alignment, action_windows
            return pa.table({
                'tick': pa.array(selected, type=pa.uint32()),
                'reset': pa.array([row[-1] for row in arrivals], type=pa.bool_()),
                'first': pa.array([first for _, first, _ in windows], type=pa.uint8()),
                'stop': pa.array([stop for _, _, stop in windows], type=pa.uint8()),
            })

        if type(timing) is action_timing.LatencyReplay:
            eid = replay.episode_id
            key = sha256(_latency_schedule_code_digest())
            key.update(json.dumps((asdict(timing), self.horizon, self.first_action_index,
                                   self.label_config_id, replay.meta.profile, replay.meta.start_ns,
                                   terminal, valid is not None), sort_keys=True).encode())
            for relative in (f'frames/screen/{eid}.parquet', f'raw/events/{eid}.jsonl',
                             f'annotations/outcomes/{eid}.parquet'):
                key.update(bytes.fromhex(replay._asset_checksums[relative]))
            table = load_or_compile(self.root / '.aligned-label-cache', f'{eid}.latency-schedule',
                                    key.digest(), compile_schedule)
        else:
            return compile_schedule()

        selected = table['tick'].to_numpy()
        reset = table['reset'].to_numpy(zero_copy_only=False)
        ticks = array('I')
        ticks.frombytes(selected.astype(np.uint32, copy=False).tobytes())
        if alignment is None:
            alignment = self._align_episode_labels(replay, frame_table, frame_times, ticks)
        action_windows = np.zeros((len(frame_times), 2), dtype=np.uint8)
        action_windows[selected, 0] = table['first'].to_numpy()
        action_windows[selected, 1] = table['stop'].to_numpy()
        return ticks, set(selected[reset].tolist()), alignment, action_windows

    def _replay_cursor_labels(self, aligned, frame_times, terminal):
        rows, _, times = aligned
        # Decode each timestamp at most once, even when it belongs to overlapping plans.
        decoded = {}

        def motion_for_tick(tick):
            anchor = int(frame_times[tick])
            base = rows[bisect_left(times, anchor)]
            for slot in range(self.horizon):
                at = anchor + slot * FRAME_PERIOD_NS
                if not base['input_state_known'] or at > terminal or slot < self.first_action_index:
                    yield 0., 0.
                    continue
                position = bisect_left(times, at)
                row = rows[position]
                if (not row['loss_mask'] or row['input_epoch'] != base['input_epoch']
                        or row['control_source'] != base['control_source']):
                    yield 0., 0.
                    continue
                if position not in decoded:
                    dx, dy, _, _, _ = _ALIGNED_ACTION.unpack(row['packed_action'])
                    decoded[position] = (dx, dy)
                yield decoded[position]

        return motion_for_tick

    def train_action_range(self, eid, tick):
        windows = self.episodes[eid]['replay_action_windows']
        if windows is None:
            return range(self.first_action_index, self.horizon)
        first, stop = map(int, windows[tick])
        first = max(self.first_action_index, first)
        return range(first, max(first, stop))

    def first_train_action(self, eid, tick):
        return self.train_action_range(eid, tick).start

    def _aligned_training_rows(self, eid):
        from .mixed import is_active_action

        episode = self.episodes[eid]
        rows, masks, times = episode['aligned']
        frame_times = episode['frame_index'].times
        for tick in episode['ticks']:
            anchor = int(frame_times[episode['cursor_indices'][tick]])
            if self.first_action_index:
                row = None
                # Keep an active reachable target when any remains inside the
                # same observation's epoch. Preserve the sample's anchor below.
                base = rows[bisect_left(times, anchor)]
                for offset in self.train_action_range(eid, tick):
                    at = anchor + offset * FRAME_PERIOD_NS
                    if at > episode['terminal_ns']:
                        break
                    position = bisect_left(times, at)
                    target = rows[position]
                    if (not base['input_state_known'] or not target['loss_mask']
                            or target['input_epoch'] != base['input_epoch']
                            or target['control_source'] != base['control_source']):
                        continue
                    action = self._decode_aligned_action(target, masks[1][position])
                    if row is None:
                        row, selected_action = target, action
                    if is_active_action(action[0]):
                        row, selected_action = target, action
                        break
                if row is None:
                    continue
            else:
                position = bisect_left(times, anchor)
                row = rows[position]
                selected_action = (
                    self._decode_aligned_action(row, masks[1][position])
                    if row['packed_action'] is not None else None
                )
                row['loss_mask'] &= anchor <= episode['terminal_ns']
            yield tick, anchor, row, selected_action

    def _cached_training_candidates(self, eid):
        from .mixed import _classify_idle_ticks,is_active_action

        episode = self.episodes[eid]
        if episode['aligned'] is None:
            signals = episode['signals']
            if len(signals) < _RAW_CANDIDATE_MIN_ROWS:
                return None
            checksum = episode['replay']._asset_checksums[f'signals/{eid}.parquet']
            key = sha256(b'legamer-raw-training-ticks-v1' + _raw_training_tick_code_digest()
                         + self.action_format.encode() + bytes.fromhex(checksum))
            folder = self.root / '.raw-training-tick-cache'

            def candidates():
                for _, row, _, active in _classify_idle_ticks(signals, self.action_format):
                    yield int(row['tick_index']), int(row['decision_ns']), active
        else:
            key = sha256(b'legamer-aligned-training-ticks-v1' + episode['aligned_key'] + _training_tick_code_digest())
            key.update(np.asarray((episode['terminal_ns'], self.first_action_index, self.horizon,
                                   len(episode['ticks'])), dtype='<i8').tobytes())
            ticks = np.asarray(episode['ticks'], dtype='<i8')
            key.update(ticks.tobytes())
            key.update(np.asarray(episode['cursor_indices'][ticks], dtype='<i8').tobytes())
            windows = episode['replay_action_windows']
            if windows is not None:
                key.update(windows[ticks].tobytes())
            folder = self.root / '.aligned-label-cache'

            def candidates():
                for tick, anchor, row, action in self._aligned_training_rows(eid):
                    if row['loss_mask']:
                        yield tick, anchor, is_active_action(action[0])

        def classify():
            selected_ticks, anchors, active = [], [], []
            for tick, anchor, is_active in candidates():
                selected_ticks.append(tick)
                anchors.append(anchor)
                active.append(is_active)
            return pa.table({
                'tick': pa.array(selected_ticks, type=pa.uint32()),
                'anchor': pa.array(anchors, type=pa.int64()),
                'active': pa.array(active, type=pa.bool_()),
            })

        return load_or_compile(folder, f'{eid}.training-ticks', key.digest(), classify)

    def training_signal_rows(self, eid):
        episode = self.episodes[eid]
        if episode['aligned'] is None:
            yield from episode['signals']
            return
        for tick, anchor, row, selected_action in self._aligned_training_rows(eid):
            del row['packed_action']
            row['action_json'] = (
                encode_label(selected_action[0], motion=self.motion,
                             observed_label_mask=selected_action[1].observed_label_mask)
                if selected_action is not None else None
            )
            row.update(tick_index=tick, decision_ns=anchor)
            yield row

    def _training_frame_selection(self, eid, episode, tick, position, decision, frame_decision_ns):
        replay = episode['replay']
        publications = replay.source_kind == 'window_capture' and self.is_v2
        origin = replay.meta.start_ns
        if publications:
            if frame_decision_ns is None or frame_decision_ns > decision:
                return None
            count = len(replay.frames)
        else:
            if decision != origin + tick * FRAME_PERIOD_NS:
                return None
            count = len(episode['signals'])
        if not MIN_STACK_ROWS <= count <= MAX_STACK_ROWS:
            return None
        plan = self._stack_plans.get(eid)
        if plan is None:
            plan = TrainingStackPlan(
                self.root, episode['frame_index'], replay.frames.table,
                sources=(replay._asset_checksums[f'frames/screen/{eid}.parquet'], episode['stack_signal_sha']),
                count=count, origin=origin, publications=publications, latest_tail=self.assembler.latest_tail,
            )
            if plan.data.size <= _STACK_PLAN_CACHE_BYTES:
                while (len(self._stack_plans) >= _STACK_PLAN_CACHE_ENTRIES
                       or self._stack_plan_bytes + plan.data.size > _STACK_PLAN_CACHE_BYTES):
                    _, oldest = self._stack_plans.popitem(last=False)
                    self._stack_plan_bytes -= oldest.data.size
                self._stack_plans[eid] = plan
                self._stack_plan_bytes += plan.data.size
        else:
            self._stack_plans.move_to_end(eid)
        return plan.select(int(position) if publications else tick,
                           frame_decision_ns if publications else decision)

    def load_chunk(self, indices):
        requests = [self.index[index] for index in indices]
        ranges = {}
        for eid, tick in requests:
            windows = ranges.setdefault(eid, set())
            if self.episodes[eid]['aligned'] is None:
                start = tick - int(self.is_v2 and tick > 0)
                windows.add((start, tick + self.horizon))

        chunk_rows = {}
        for eid, windows in ranges.items():
            merged = []
            for start, stop in sorted(windows):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
                else:
                    merged.append((start, stop))
            signals = self.episodes[eid]['signals']
            chunk_rows[eid] = {
                tick: row for start, stop in merged
                for tick, row in enumerate(signals[start:stop], start)
            }

        decoded_actions = self._training_actions if self._training_actions is not None else {}
        decoded_pen = {} if self.is_v2 else None
        share_frames = self.assembler.frame_stack == 4 and self.assembler.frame_size is not None
        # Frame IDs are local to an episode. The transformed pixels live only
        # until the chunk's adjacent clips have been packed into their slab.
        resized_by_episode = {eid: {} for eid in ranges} if share_frames else {}
        disk = self.frame_disk_cache
        def cold_chunk_blocks(eid):
            positions = self._frame_id_index(eid)
            blocks = {}
            for request_eid, tick in requests:
                if request_eid != eid:
                    continue
                sample = self._sample(eid, tick, signal_rows=chunk_rows[eid],
                                      decoded_actions=decoded_actions, decoded_pen=decoded_pen,
                                      _include_images=False)
                for frame_id in sample['frame_ids']:
                    if frame_id is not None:
                        blocks[(positions[frame_id] // FRAME_BLOCK_SIZE) * FRAME_BLOCK_SIZE] = None
            return blocks

        # Each CFR episode shares its verification status only within this chunk.
        verified_sequences = {}
        cache_resizes = (disk is not None and not disk.read_only and self.split == 'train'
                         and share_frames and any(self.episodes[eid]['disk_resize'] for eid in ranges))
        with ((disk.read_session() if disk is not None else nullcontext()) as lookup,
              (disk.buffered_writes() if cache_resizes else nullcontext()) as enqueue):
            samples = [
                self._sample(eid, tick, stack_images=tuple if share_frames else np.stack,
                             decoded_actions=decoded_actions, decoded_pen=decoded_pen,
                             signal_rows=chunk_rows[eid],
                             resized_frames=resized_by_episode.get(eid), disk_lookup=lookup,
                             verified_sequences=verified_sequences, cold_chunk_blocks=cold_chunk_blocks,
                             resized_enqueue=enqueue,
                             use_stack_plan=self.split == 'train' and self.assembler.frame_stack == 4)
                for eid, tick in requests
            ]
        return _share_frame_clips(samples) if share_frames else samples

    def _decode_action(self, row, episode_id, tick, decoded_actions, *, aligned_mask=None):
        key = (episode_id, tick)
        persistent = isinstance(decoded_actions, OrderedDict)
        decoded = decoded_actions.get(key) if decoded_actions is not None else None
        if decoded is not None:
            if persistent:
                decoded_actions.move_to_end(key)
            return decoded

        if aligned_mask is not None:
            decoded = self._decode_aligned_action(row, aligned_mask)
        else:
            payload = row.get('action_json')
            decoded = decode_training_label(payload, self.action_format)
            # Legacy step IDs can contain mutable JSON values. Keep those and
            # unusually large labels out of the cache that lives across chunks.
            if persistent and (len(payload) > _MAX_CACHED_ACTION_JSON_CHARS
                               or not isinstance(decoded[0].step_id, str)):
                return decoded
        if decoded_actions is not None:
            decoded_actions[key] = decoded
            if persistent and len(decoded_actions) > _TRAINING_ACTION_CACHE_ENTRIES:
                decoded_actions.popitem(last=False)
        return decoded

    def _sample(self, eid, tick, *, stack_images=np.stack, decoded_actions=None, decoded_pen=None, signal_rows=None, resized_frames=None, _include_images=True, disk_lookup=None, verified_sequences=None, cold_chunk_blocks=None, resized_enqueue=None, use_stack_plan=False):
        episode = self.episodes[eid]
        signals = episode['signals']
        cursor_index=episode['cursor_indices'][tick]
        frames=episode['frame_index']
        aligned = episode['aligned']
        packed_masks = episode['packed_masks']
        frame_anchor = int(frames.times[cursor_index]) if cursor_index >= 0 else None
        if aligned is not None and cursor_index >= 0:
            signals, packed_masks, times = aligned
            anchor = frame_anchor
            positions = [bisect_left(times, anchor + offset * FRAME_PERIOD_NS)
                         if anchor + offset * FRAME_PERIOD_NS >= times[0] else None
                         for offset in range(-1, self.horizon)]
            prior_index, *future_indices = positions
            row_index = future_indices[0]
            row = signals[row_index]
            future_labels = [signals[i] for i in future_indices]
            prior = signals[prior_index] if prior_index is not None else None
            prior_key = ('aligned', prior_index)
        else:
            start = tick - int(self.is_v2 and tick > 0)
            stop = tick + self.horizon
            if signal_rows is None:
                labels = signals[start:stop]
            else:
                labels = [signal_rows[position] for position in range(start, min(stop, len(signals)))]
            row_index = tick
            row = labels[tick-start]
            future_labels = labels[tick-start:]
            future_indices = range(tick, stop)
            prior = labels[0] if start < tick else None
            prior_key = tick - 1
            aligned = None
        decision = row['decision_ns']
        latest=episode['cursor_rows'][cursor_index] if cursor_index>=0 else None
        cursor_valid=bool(latest and latest.get('cursor_valid',True))
        cursor=(latest['cursor_u'],latest['cursor_v']) if cursor_valid else (0.,0.)
        held = tuple(row['held_before']) if packed_masks is None else _unpack_mask(packed_masks[0][row_index])
        window=episode['replay'].source_kind=='window_capture'
        replay_video=episode['replay'].source_kind in ('video_import','teacher_adapter','lumine2_import')+DISTILL_SOURCES
        known=window and row.get('labeler_version')==('window-labeled-v2' if self.is_v2 else 'window-labeled-v1') and row.get('input_state_known') is True
        # Recorded v2 capabilities are label metadata, not live actuator authority.
        if self.is_v2:
            state_supported = FALSE112
        elif replay_video or known:
            state_supported = tuple(row['supported'])
        elif window:
            state_supported = (False,) * len(CHANNELS)
        else:
            state_supported = (True,) + (False,) * (len(CHANNELS) - 1)
        state_type=ActionStateV2 if self.is_v2 else ActionState
        state=state_type(profile=episode['replay'].meta.profile,cursor_uv=cursor,cursor_position_valid=cursor_valid,cursor_visible=bool(latest and latest.get('cursor_visible',True)),
                          width=latest.get('client_width',256) if latest else 256,height=latest.get('client_height',256) if latest else 256,held=held,owned=FALSE112 if self.is_v2 else held,
                          supported=state_supported,
                          kind='SOURCE_MISSING' if window and not known else 'STATE',last_executed=(0.,0.,0.),dt=self.tick_dt[eid,tick]/1e9)
        committed=None
        if prior is not None:
            if prior['loss_mask'] and prior['decision_ns']+FRAME_PERIOD_NS<=decision and prior.get('input_epoch')==row.get('input_epoch') and prior.get('control_source')==row.get('control_source'):
                prior_mask = packed_masks[1][prior_index] if aligned is not None else None
                committed,_=self._decode_action(prior, eid, prior_key, decoded_actions, aligned_mask=prior_mask)
                state=replace(state,last_executed=(committed.dx,committed.dy,committed.wheel_y))
        # Live inference reads the clip published when the latest frame arrived.
        frame_decision_ns = frame_anchor if window and self.is_v2 and self.assembler.frame_stack == 4 else None
        cached_resize = episode.get('cached_resize') if resized_frames is not None else None

        def get_image(index):
            disk = self.frame_disk_cache
            disk_resize = resized_enqueue is not None and episode['disk_resize']
            disk_key = None
            if cached_resize is not None:
                key = (self._frame_cache_namespace, eid, index, cached_resize)
                resized = self.cache.get(key)
                if resized is not None:
                    return resized
                if disk_resize:
                    replay = episode['replay']
                    sequence, verified = (b'', True) if replay.indexed_video else self._sequence_status(
                        replay, disk_lookup, verified_sequences)
                    if verified:
                        disk_key = disk.resized_key(replay, index, cached_resize, sequence=sequence)
                        resized = disk.read_resized(disk_key, cached_resize, lookup=disk_lookup)
                        if resized is not None:
                            if self.cache.bytes_used + resized.nbytes <= self.cache.budget:
                                self.cache.put(key, resized)
                            self.cache.disk_hits += 1
                            return resized
            image = self._frame_image_at(eid, index, disk_lookup=disk_lookup,
                                         verified_sequences=verified_sequences, cold_chunk_blocks=cold_chunk_blocks)
            if cached_resize is None:
                return image
            if disk_resize and not replay.indexed_video:
                # A cold sequential read may have completed verification.
                sequence, verified = self._sequence_status(replay, disk_lookup, verified_sequences)
                disk_key = disk.resized_key(replay, index, cached_resize, sequence=sequence) if verified else None
            if disk_key is not None:
                # RAM frames can also be returned by frame_image(); pin the
                # committed pixels before publishing a persistent derivative.
                replay._check_image(image, replay.frames[index])
            resized = resize_frame(image, cached_resize)
            if disk_key is not None:
                disk.write_resized(disk_key, resized, enqueue=resized_enqueue)
            # A derivative can use free space in the shared LRU without
            # evicting an original frame to make room for a second copy.
            if resized.nbytes < image.nbytes and self.cache.bytes_used + resized.nbytes <= self.cache.budget:
                self.cache.put(key, resized)
            return resized

        selection = (self._training_frame_selection(eid, episode, tick, cursor_index, decision, frame_decision_ns)
                     if use_stack_plan else None)
        sample=self.assembler.assemble(eid,decision,frames,get_image if _include_images else None,
            goal_text=episode['goal_text'],state=state,frame_decision_ns=frame_decision_ns,
            _stack_images=stack_images,_resized_frames=resized_frames,_get_image_by_seq=True,_selection=selection)
        if self.deployment_contract is not None:
            from ..core.deployment import format_goal
            sample['goal_text'],sample['goal_source']=format_goal(sample['goal_text'])
            sample['deployment_contract']=self.deployment_contract.to_dict()
        steps=[]; mask=[];channel_masks=[];actuator_caps=[]
        action_range = self.train_action_range(eid, tick) if aligned is not None else range(self.horizon)
        for future in range(self.horizon):
            j=future_indices[future]
            label=future_labels[future] if future<len(future_labels) else None
            valid=bool(label is not None and label['decision_ns']<=episode['terminal_ns'] and label['loss_mask']
                       and future in action_range)
            if episode['replay'].source_kind in DISTILL_SOURCES:
                valid=bool(valid and row.get('input_state_known') and label.get('input_epoch')==row.get('input_epoch'))
            if window:valid=bool(valid and known and label.get('input_epoch')==row.get('input_epoch') and label.get('control_source')==row.get('control_source'))
            if valid:
                aligned_mask = packed_masks[1][j] if aligned is not None else None
                step,carrier=self._decode_action(label, eid, ('aligned', j) if aligned is not None else j,
                                                 decoded_actions, aligned_mask=aligned_mask)
                if self.is_v2:
                    if aligned is None:
                        supported = tuple(label['supported']) if packed_masks is None else _unpack_mask(packed_masks[1][j])
                        if carrier.motion!=self.motion or carrier.observed_label_mask!=supported:raise ValueError('v2 label metadata mismatch')
                if aligned is not None:
                    step = replace(step, offset_ms=future * (FRAME_PERIOD_NS // 1_000_000))
            else: step=(ActionStepV2 if self.is_v2 else ActionStep)(f'pad-{future}',future*50,kind='PAD')
            if self.is_v2:
                channel_masks.append(carrier.observed_label_mask if valid else (False,)*112)
                actuator_caps.append(carrier.actuator_capabilities if valid else None)
            steps.append(step); mask.append(valid)
        if self.is_v2:
            observed = tuple(row['supported']) if packed_masks is None else _unpack_mask(packed_masks[1][row_index])
            sample.update(action_format='action-v2',motion=self.motion,channel_table_hash=CHANNEL_TABLE_HASH,channel_label_mask=tuple(channel_masks),actuator_capabilities=tuple(actuator_caps),observation_supported=observed,ownership_observed=False)
        if self.is_v2 and 'pen_state_json' in row:
            if type(row.get('pen_state_available_ns')) is not int or not 0<=row['pen_state_available_ns']<=decision:raise ValueError('noncausal pen observation')
            sample['pen_state']=_pen_values(row['pen_state_json'], decoded_pen)
            sample['pen_observation_mask']=bits(tuple(row['pen_observation_mask']),8)
            sample['pen_target_steps'] = tuple(
                _pen_values(future_labels[i]['pen_target_json'], decoded_pen) if ok else PenValues().to_dict()
                for i, ok in enumerate(mask)
            )
            sample['pen_label_mask']=tuple(bits(tuple(future_labels[i]['pen_label_mask']),8) if ok else NO_PEN for i,ok in enumerate(mask))
        if aligned is not None:
            sample['action_anchor_ns'] = decision
            sample['first_executable_action'] = action_range.start
        if tick in episode['state_boundaries']:
            sample['discontinuity'] = True
        sample['committed_step']=committed
        sample['observation_capture_ns']=sample['frame_capture_ns'][-1] if 'frame_capture_ns' in sample else decision
        sample.update(control_source=row.get('control_source','demo'),input_epoch=row.get('input_epoch',0),target_steps=tuple(steps),action_loss_mask=np.array(mask,dtype=bool),split=self.split)
        return sample

    def compute_stats(self,destination=None):
        if self.split!='train': raise ValueError('normalization statistics require train split')
        from .episode_rgb_stats import episode_rgb_moments, episode_rgb_stats_cache

        sums, squared = [0] * 3, [0] * 3
        pixels = count = 0
        with episode_rgb_stats_cache(getattr(self, 'root', None)) as cache, file_sha256_read_session() as cached:
            for eid in self.episode_ids:
                replay = self.episodes[eid]['replay']
                moments = episode_rgb_moments(replay, cache, cached_digest=cached)
                for channel in range(3):
                    sums[channel] += moments[channel]
                    squared[channel] += moments[channel + 3]
                pixels += moments[6]
                count += moments[7]
        # Python integers keep dataset totals and the variance numerator exact.
        scale = 255 * pixels
        mean = [total / scale for total in sums]
        std = [math.sqrt((pixels * total_squared - total * total) / scale**2)
               for total, total_squared in zip(sums, squared, strict=True)]
        result=dict(split='train',episode_ids=self.episode_ids,frame_count=count,mean=mean,std=std,scale=255)
        if destination is not None:
            p=Path(destination); p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
        return result
