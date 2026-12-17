"""Compact episode-local plans for selecting verified training frames."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from struct import Struct
from typing import NamedTuple

import numpy as np
import pyarrow as pa

from ..core import frame_stack
from .aligned_label_cache import load_or_compile


MIN_STACK_ROWS = 256
MAX_STACK_ROWS = 262_144
_MISSING = 2**32 - 1
_ROW = Struct('<4IqqB')
_SCHEMA = pa.schema([('selection', pa.binary(_ROW.size))])


class _Frame(NamedTuple):
    frame_seq: int
    frame_id: str
    capture_ns: int
    available_ns: int
    target_version: str


class _FrameColumns:
    def __init__(self, frame_table):
        self.columns = tuple(frame_table[name] for name in _Frame._fields[1:])

    def __getitem__(self, position):
        return _Frame(position, *(column[position].as_py() for column in self.columns))


@lru_cache(maxsize=1)
def _recipe():
    return (sha256(Path(frame_stack.__file__).read_bytes()).digest()
            + sha256(Path(__file__).read_bytes()).digest()
            + repr((pa.__version__, np.__version__)).encode())


def _columnar_selections(index, frame_table, count, origin, publications, latest_tail):
    times = index.times
    starts = np.asarray(index.target_starts)
    captures_column = frame_table['capture_ns']
    period = frame_stack.FRAME_PERIOD_NS
    if (not len(times) or len(starts) != len(times)
            or captures_column.null_count or frame_table['frame_id'].null_count
            or times[0] < 0 or np.any(times[1:] < times[:-1])
            or np.any(starts < 0) or np.any(starts > np.arange(len(times)))
            or (publications and count > len(times))
            or (not publications and (type(origin) is not int or origin < 0
                                       or origin + max(0, count-1)*period >= 2**63))):
        return None

    captures = captures_column.to_numpy()
    frame_ids = frame_table['frame_id'].to_numpy(zero_copy_only=False)
    decisions = times[:count] if publications else origin + np.arange(count,dtype=np.int64)*period
    available = times.searchsorted(decisions, side='right')-1
    first = starts[available.clip(min=0)]
    initial = times[first]
    safe_decisions = np.maximum(decisions, initial)
    requested_start = initial + (safe_decisions-initial)//period*period - 3*period
    requested = requested_start[:, None] + np.arange(4,dtype=np.int64)*period
    targets = np.maximum(requested, initial[:, None])
    positions = times.searchsorted(targets, side='right')-1
    valid = ((available >= 0) & (positions >= first[:, None]).all(axis=1)
             & (captures[positions] <= targets).all(axis=1))

    ids = frame_ids[positions]
    flags = requested < initial[:, None]
    flags[:, 1:] |= ((requested[:, 1:] > initial[:, None])
                     & (ids[:, 1:] == ids[:, :-1]))
    if latest_tail:
        flags[:, 3] = (decisions > targets[:, 0]) & (ids[:, 2] == frame_ids[available])
        positions[:, 3] = available

    dtype = np.dtype([('positions','<u4',4),('start','<i8'),('clamp','<i8'),('mask','u1')])
    packed = np.zeros(count,dtype=dtype)
    packed['positions'][~valid,0] = _MISSING
    packed['positions'][valid] = positions[valid]
    packed['start'][valid] = requested_start[valid]
    packed['clamp'][valid] = targets[valid,0]
    packed['mask'][valid] = (flags[valid]*np.array([1,2,4,8],dtype=np.uint8)).sum(axis=1)
    return packed


class TrainingStackPlan:
    def __init__(self, root, frame_index, frame_table, *, sources, count, origin, publications, latest_tail):
        self.frames = _FrameColumns(frame_table)
        self.latest_tail = latest_tail
        key = sha256(_recipe() + repr((sources, count, origin, publications, latest_tail)).encode()).digest()

        def compile_table():
            index = frame_stack.FrameTimeIndex.from_validated_rows(
                frame_index.episode_id, self.frames, frame_index.times, frame_index.target_starts)
            packed = _columnar_selections(index, frame_table, count, origin, publications, latest_tail)
            if packed is not None:
                return pa.Table.from_arrays(
                    [pa.Array.from_buffers(_SCHEMA.types[0], count, [None, pa.py_buffer(packed)])],
                    schema=_SCHEMA,
                )
            buffer = bytearray(count * _ROW.size)
            for i in range(count):
                decision = int(index.times[i]) if publications else origin + i * frame_stack.FRAME_PERIOD_NS
                offset = i * _ROW.size
                try:
                    rows, requested, targets, pad = frame_stack.select_frame_stack(index, decision, latest_tail=latest_tail)
                except ValueError:
                    _ROW.pack_into(buffer, offset, _MISSING, 0, 0, 0, 0, 0, 0)
                    continue
                mask = sum(flag << bit for bit, flag in enumerate(pad))
                _ROW.pack_into(buffer, offset, *(row.frame_seq for row in rows), requested[0], targets[0], mask)
            return pa.Table.from_arrays([pa.Array.from_buffers(_SCHEMA.types[0], count, [None, pa.py_buffer(buffer)])],
                                        schema=_SCHEMA)

        table = load_or_compile(
            Path(root) / '.replay-frame-cache', f'{frame_index.episode_id}.training-stack',
            key, compile_table, validate=lambda value: (
                value.schema == _SCHEMA and value.num_rows == count and not value[0].null_count),
        )
        self.data = table[0].combine_chunks().buffers()[1]

    def select(self, position, decision_ns):
        first, second, third, fourth, start, clamp, mask = _ROW.unpack_from(self.data, position * _ROW.size)
        if first == _MISSING:
            return None  # The ordinary selector retains its original error.
        positions = first, second, third, fourth
        frames = {}
        for index in positions:
            if index not in frames:
                frames[index] = self.frames[index]
        rows = tuple(frames[index] for index in positions)
        requested = tuple(start + step * frame_stack.FRAME_PERIOD_NS for step in range(4))
        targets = tuple(max(clamp, stamp) for stamp in requested)
        if self.latest_tail:
            targets = (*targets[:3], decision_ns)
        return rows, requested, targets, tuple(bool(mask & (1 << bit)) for bit in range(4))
