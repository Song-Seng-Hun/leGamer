"""Optional evaluator-only feedback sidecars; original episode assets stay immutable."""
from dataclasses import dataclass,asdict
from hashlib import sha256
from pathlib import Path
import math
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ..core.episode_id import validate_episode_id
from .aligned_label_cache import load_or_compile
from .episode_sidecar import episode_sidecar_path, write_sidecar


@dataclass(frozen=True)
class FeedbackEvent:
    episode_id:str
    occurred_ns:int
    source:str
    reward:float
    score:float|None=None
    event_tag:str=''
    outcome:str|None=None
    window_ms:int=0
    def __post_init__(self):
        validate_episode_id(self.episode_id)
        if type(self.occurred_ns) is not int or not 0<=self.occurred_ns<2**63:raise ValueError('nonnegative int64 timestamp required')
        if self.source not in ('mod_bridge','hotkey','posthoc','auto_grade'):raise ValueError('unknown feedback source')
        for v in (self.reward,self.score):
            if v is not None and (type(v) not in (int,float) or not math.isfinite(v)):raise ValueError('finite feedback numbers required')
        if self.reward is None:raise ValueError('reward required')
        if not isinstance(self.event_tag,str) or len(self.event_tag)>128 or any(ord(c)<32 for c in self.event_tag):raise ValueError('invalid feedback tag')
        if self.outcome not in (None,'win','loss','neutral'):raise ValueError('invalid outcome')
        if type(self.window_ms) is not int or not 0<=self.window_ms<=2**31-1:raise ValueError('invalid retroactive window')


_SCHEMA=pa.schema([('episode_id',pa.string()),('occurred_ns',pa.int64()),('source',pa.string()),('reward',pa.float64()),('score',pa.float64()),('event_tag',pa.string()),('outcome',pa.string()),('window_ms',pa.int64())])


_RANGE_CACHE_MIN_BYTES = 8 * 1024
_RANGE_SCHEMA = pa.schema([('reward', pa.float64()), ('outcome', pa.string()),
                           ('start', pa.int64()), ('stop', pa.int64())])


def write_episode_feedback(dataset_root,episode_id,events,*,previous_auto=()):
    """Single-writer replacement of one optional sidecar; original manifest untouched."""
    path = episode_sidecar_path(dataset_root, episode_id, 'feedback', require_committed=True)
    rows=[]
    for e in events:
        event=e if isinstance(e,FeedbackEvent) else FeedbackEvent(**e)
        if event.episode_id!=episode_id:raise ValueError('cross-episode feedback')
        rows.append(asdict(event))
    if previous_auto:
        backup = episode_sidecar_path(Path(dataset_root).resolve(), episode_id, 'feedback-auto-previous',
                                      require_committed=True)
        if backup.parent.resolve() != backup.parent or backup.is_symlink():
            raise ValueError('linked automatic feedback backup')
        write_sidecar(backup, previous_auto, schema=_SCHEMA)
    return write_sidecar(path, rows, schema=_SCHEMA)


def _read_feedback_events(source, episode_id):
    for row in pq.read_table(source).to_pylist():
        event = FeedbackEvent(**row)
        if event.episode_id != episode_id:
            raise ValueError('cross-episode feedback')
        yield event


def read_episode_feedback(dataset_root,episode_id):
    path = episode_sidecar_path(dataset_root, episode_id, 'feedback')
    if not path.exists():
        return []
    return [asdict(event) for event in _read_feedback_events(path, episode_id)]


def feedback_tick_times(signal_rows):
    return np.array([row.get('decision_ns', row.get('occurred_ns')) for row in signal_rows], dtype=np.int64)


def feedback_with_manual_precedence(feedback_rows):
    """Apply the same episode-level precedence for training and distillation."""
    events = [row if isinstance(row, FeedbackEvent) else FeedbackEvent(**row) for row in feedback_rows]
    manual_priority = any(
        (event.source != 'auto_grade' and event.event_tag == 'episode_summary' and event.window_ms == 0)
        or (event.source == 'posthoc' and event.event_tag.startswith('auto:'))
        for event in events
    )
    return [event for event in events if not (manual_priority and event.source == 'auto_grade')]


def iter_feedback_tick_ranges(times, feedback_rows):
    """Yield each event and its inclusive window in the original tick order."""
    ordered = bool(np.all(times[:-1] <= times[1:]))
    for event in feedback_with_manual_precedence(feedback_rows):
        summary = event.event_tag == 'episode_summary' and event.window_ms == 0
        end = event.occurred_ns
        start = end - event.window_ms * 1_000_000
        if summary:
            hit = slice(None)
        elif ordered:
            hit = slice(times.searchsorted(start, side='left'), times.searchsorted(end, side='right'))
        else:
            hit = (times >= start) & (times <= end)
        yield event, summary, hit


def _weight_ranges(times, feedback_rows):
    for event, summary, hit in iter_feedback_tick_ranges(times, feedback_rows):
        yield event.reward, event.outcome if summary else None, hit


def _apply_tick_weights(count, ranges, *, exclude_negative=True, positive_gain=1., max_weight=3.,
                        outcome_win_boost=1.5, outcome_loss_weight=0.):
    for v in (positive_gain,max_weight,outcome_win_boost,outcome_loss_weight):
        if not math.isfinite(v) or v<0:raise ValueError('finite nonnegative quality settings required')
    if max_weight<1:raise ValueError('max weight must include neutral1')
    rewards = np.zeros(count, np.float64)
    boost = np.ones(count, np.float64)
    for reward, outcome, hit in ranges:
        rewards[hit] += reward
        if outcome == 'loss':
            boost[hit] = np.minimum(boost[hit], outcome_loss_weight)
        elif outcome == 'win':
            boost[hit] *= outcome_win_boost
    weights=(1+positive_gain*np.maximum(rewards,0))*boost
    if exclude_negative:weights[rewards<0]=0
    return np.clip(weights,0,max_weight).astype(np.float32)


def compute_tick_weights(signal_rows,feedback_rows,*,exclude_negative=True,positive_gain=1.,max_weight=3.,outcome_win_boost=1.5,outcome_loss_weight=0.):
    times = feedback_tick_times(signal_rows)
    return _apply_tick_weights(len(times), _weight_ranges(times, feedback_rows),
                               exclude_negative=exclude_negative, positive_gain=positive_gain,
                               max_weight=max_weight, outcome_win_boost=outcome_win_boost,
                               outcome_loss_weight=outcome_loss_weight)


def episode_tick_weights(root, episode_id, signals, *, times=None, **settings):
    path = episode_sidecar_path(root, episode_id, 'feedback')
    times = feedback_tick_times(signals) if times is None else np.asarray(times, dtype=np.int64)
    if not path.exists():
        return _apply_tick_weights(len(times), (), **settings)

    # Hash and parse the same snapshot. Never reuse ranges for a different tick grid.
    content = path.read_bytes()
    def ranges():
        return _weight_ranges(times, _read_feedback_events(pa.BufferReader(content), episode_id))

    if len(content) < _RANGE_CACHE_MIN_BYTES or np.any(times[:-1] > times[1:]):
        return _apply_tick_weights(len(times), ranges(), **settings)

    key = sha256(b'feedback-ranges-v2')
    key.update(sha256(content).digest())
    key.update(np.ascontiguousarray(times, dtype='<i8').view(np.uint8))

    def compile_table():
        return pa.Table.from_pylist(
            [dict(reward=reward, outcome=outcome, start=hit.start, stop=hit.stop)
             for reward, outcome, hit in ranges()], schema=_RANGE_SCHEMA,
        )

    table = load_or_compile(Path(root) / '.feedback-range-cache', episode_id, key.digest(), compile_table)
    columns = [table[name].to_pylist() for name in _RANGE_SCHEMA.names]
    cached = ((reward, outcome, slice(start, stop)) for reward, outcome, start, stop in zip(*columns, strict=True))
    return _apply_tick_weights(len(times), cached, **settings)


class RecordingFeedback:
    """Pure recorder helper. Timestamp in the capture session clock, not wall time."""
    def __init__(self):self.pending={}
    def add(self,event):self.pending.setdefault(event.episode_id,[]).append(event)
    def flush(self,root):
        for eid in tuple(self.pending):
            if (Path(root)/'meta/episodes'/f'{eid}.parquet').is_file():
                write_episode_feedback(root,eid,read_episode_feedback(root,eid)+self.pending[eid]);del self.pending[eid]
    def discard(self,eid):self.pending.pop(eid,None)
