"""Columnar raw events from a checksum-verified recording."""
from collections.abc import Sequence
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from ..core.schema import RawInputEvent


_SCHEMA = pa.schema([
    ('event_id', pa.string()), ('episode_id', pa.string()), ('sequence', pa.int64()),
    ('occurred_ns', pa.int64()), ('available_ns', pa.int64()),
    ('kind', pa.string()), ('channel', pa.string()), ('value_json', pa.string()), ('step_id', pa.string()),
])


def raw_event_table(events):
    return pa.Table.from_arrays([
        pa.array([getattr(e, field.name) for e in events], type=field.type)
        if field.name != 'value_json' else
        pa.array([json.dumps(e.value, separators=(',', ':')) for e in events], type=field.type)
        for field in _SCHEMA
    ], schema=_SCHEMA)


class RawEventIndex(Sequence):
    def __init__(self, table):
        self.table = table
        self.available = table['available_ns'].to_numpy()
        self._last_window = (0, 0, [])

    @staticmethod
    def _event(row):
        row['value'] = json.loads(row.pop('value_json'))
        return RawInputEvent(**row)

    def __len__(self):
        return self.table.num_rows

    def __iter__(self):
        for batch in self.table.to_batches(max_chunksize=1024):
            yield from (self._event(row) for row in batch.to_pylist())

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                return [self[i] for i in range(start, stop, step)]
            if start >= stop:
                return []
            return [self._event(row) for row in self.table.slice(start, stop - start).to_pylist()]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._event(self.table.slice(index, 1).to_pylist()[0])

    def recent_window(self, start_ns, end_ns, limit):
        first = int(self.available.searchsorted(start_ns))
        stop = int(self.available.searchsorted(end_ns, side='right'))
        start = max(first, stop - limit)
        old_start, old_stop, old_events = self._last_window
        shared_start = max(start, old_start)
        shared_stop = min(stop, old_stop)
        if shared_start < shared_stop:
            events = self[start:shared_start]
            events.extend(old_events[shared_start - old_start:shared_stop - old_start])
            events.extend(self[shared_stop:stop])
        else:
            events = self[start:stop]
        self._last_window = (start, stop, events)
        return events, stop - first

    def validate_order(self, episode_id, synthetic):
        rows = self.table
        if (not pc.all(pc.equal(rows['episode_id'], episode_id)).as_py()
            or pc.count_distinct(rows['event_id']).as_py() != len(self)
            or not np.array_equal(rows['sequence'].to_numpy(), np.arange(len(self)))
            or np.any(self.available[1:] < self.available[:-1])):
            raise ValueError('raw PK/order mismatch')
        if synthetic and np.any(rows['occurred_ns'].to_numpy() % 1_000_000):
            raise ValueError('synthetic replay expects exact codec milliseconds')
