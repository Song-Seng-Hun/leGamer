"""Optional evaluator-only feedback sidecars; original episode assets stay immutable."""
from dataclasses import dataclass,asdict
from pathlib import Path
from uuid import uuid4
import json,math,os,re
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _episode_id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',value):raise ValueError('unsafe episode ID')
    return value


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
        _episode_id(self.episode_id)
        if type(self.occurred_ns) is not int or not 0<=self.occurred_ns<2**63:raise ValueError('nonnegative int64 timestamp required')
        if self.source not in ('mod_bridge','hotkey','posthoc'):raise ValueError('unknown feedback source')
        for v in (self.reward,self.score):
            if v is not None and (type(v) not in (int,float) or not math.isfinite(v)):raise ValueError('finite feedback numbers required')
        if self.reward is None:raise ValueError('reward required')
        if not isinstance(self.event_tag,str) or len(self.event_tag)>128 or any(ord(c)<32 for c in self.event_tag):raise ValueError('invalid feedback tag')
        if self.outcome not in (None,'win','loss','neutral'):raise ValueError('invalid outcome')
        if type(self.window_ms) is not int or not 0<=self.window_ms<=2**31-1:raise ValueError('invalid retroactive window')


_SCHEMA=pa.schema([('episode_id',pa.string()),('occurred_ns',pa.int64()),('source',pa.string()),('reward',pa.float64()),('score',pa.float64()),('event_tag',pa.string()),('outcome',pa.string()),('window_ms',pa.int64())])


def write_episode_feedback(dataset_root,episode_id,events):
    """Single-writer replacement of one optional sidecar; original manifest untouched."""
    eid=_episode_id(episode_id);root=Path(dataset_root)
    if not (root/'meta/episodes'/f'{eid}.parquet').is_file():raise ValueError('feedback requires a committed episode')
    rows=[]
    for e in events:
        event=e if isinstance(e,FeedbackEvent) else FeedbackEvent(**e)
        if event.episode_id!=eid:raise ValueError('cross-episode feedback')
        rows.append(asdict(event))
    folder=root/'feedback';folder.mkdir(exist_ok=True);path=folder/f'{eid}.parquet';temp=folder/f'.{eid}-{uuid4().hex}.tmp'
    try:
        pq.write_table(pa.Table.from_pylist(rows,schema=_SCHEMA),temp,compression='zstd')
        with temp.open('r+b') as f:os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()
    return path


def read_episode_feedback(dataset_root,episode_id):
    path=Path(dataset_root)/'feedback'/f'{_episode_id(episode_id)}.parquet'
    if not path.exists():return []
    rows=pq.read_table(path).to_pylist()
    result=[]
    for row in rows:
        event=FeedbackEvent(**row)
        if event.episode_id!=episode_id:raise ValueError('cross-episode feedback')
        result.append(asdict(event))
    return result


def compute_tick_weights(signal_rows,feedback_rows,*,exclude_negative=True,positive_gain=1.,max_weight=3.,outcome_win_boost=1.5,outcome_loss_weight=0.):
    for v in (positive_gain,max_weight,outcome_win_boost,outcome_loss_weight):
        if not math.isfinite(v) or v<0:raise ValueError('finite nonnegative quality settings required')
    if max_weight<1:raise ValueError('max weight must include neutral1')
    times=np.array([r.get('decision_ns',r.get('occurred_ns')) for r in signal_rows],dtype=np.int64)
    rewards=np.zeros(len(times),np.float64);boost=np.ones(len(times),np.float64)
    for row in feedback_rows:
        e=row if isinstance(row,FeedbackEvent) else FeedbackEvent(**row)
        summary=e.event_tag=='episode_summary' and e.window_ms==0
        hit=np.ones(len(times),dtype=bool) if summary else (times>=e.occurred_ns-e.window_ms*1_000_000)&(times<=e.occurred_ns)
        rewards[hit]+=e.reward
        if summary and e.outcome=='loss':boost[hit]=np.minimum(boost[hit],outcome_loss_weight)
        elif summary and e.outcome=='win':boost[hit]*=outcome_win_boost
    weights=(1+positive_gain*np.maximum(rewards,0))*boost
    if exclude_negative:weights[rewards<0]=0
    return np.clip(weights,0,max_weight).astype(np.float32)


class RecordingFeedback:
    """Pure recorder helper. Timestamp in the capture session clock, not wall time."""
    def __init__(self):self.pending={}
    def add(self,event):self.pending.setdefault(event.episode_id,[]).append(event)
    def flush(self,root):
        for eid in tuple(self.pending):
            if (Path(root)/'meta/episodes'/f'{eid}.parquet').is_file():
                write_episode_feedback(root,eid,read_episode_feedback(root,eid)+self.pending[eid]);del self.pending[eid]
    def discard(self,eid):self.pending.pop(eid,None)
