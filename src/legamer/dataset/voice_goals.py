"""Optional evaluator-authored spoken goal timelines. No audio/ML resources on import."""
from dataclasses import dataclass,asdict
from pathlib import Path,PurePosixPath
from uuid import uuid4
import math,os
import pyarrow as pa
import pyarrow.parquet as pq
from .feedback import _episode_id


@dataclass(frozen=True)
class GoalSegment:
    episode_id:str
    start_ns:int
    end_ns:int
    goal_text:str
    source:str
    confidence:float|None=None
    audio_relpath:str|None=None
    speaker:str='user'
    def __post_init__(self):
        _episode_id(self.episode_id)
        if any(type(n) is not int or not 0<=n<2**63 for n in (self.start_ns,self.end_ns)) or self.start_ns>self.end_ns:raise ValueError('invalid goal span')
        if not isinstance(self.goal_text,str) or not self.goal_text.strip() or len(self.goal_text.strip())>512:raise ValueError('goal text must have1..512 characters')
        object.__setattr__(self,'goal_text',self.goal_text.strip())
        if self.source not in ('voice_whisper','voice_live','manual_timeline','lumine2_teacher'):raise ValueError('invalid goal source')
        if self.speaker not in ('user','assistant','self'):raise ValueError('invalid dialogue speaker')
        if self.confidence is not None and (type(self.confidence) not in (int,float) or not math.isfinite(self.confidence) or not 0<=self.confidence<=1):raise ValueError('confidence must lie in[0,1]')
        path=self.audio_relpath
        if path is not None and (not isinstance(path,str) or not path or len(path)>256 or '\\' in path or ':' in path or PurePosixPath(path).is_absolute() or any(p in ('.','..','') for p in path.split('/'))):raise ValueError('unsafe audio relative path')


_SCHEMA=pa.schema([('episode_id',pa.string()),('start_ns',pa.int64()),('end_ns',pa.int64()),('goal_text',pa.string()),('source',pa.string()),('confidence',pa.float64()),('audio_relpath',pa.string()),('speaker',pa.string())])


def _rows(eid,segments):
    rows=[s if isinstance(s,GoalSegment) else GoalSegment(**s) for s in segments]
    if any(s.episode_id!=eid for s in rows):raise ValueError('cross-episode goals')
    rows.sort(key=lambda s:(s.start_ns,s.end_ns))
    ends={}
    for row in rows:
        if row.start_ns<ends.get(row.speaker,-1):raise ValueError('overlapping goal spans within speaker')
        ends[row.speaker]=row.end_ns
    return [asdict(s) for s in rows]


def write_episode_goals(dataset_root,episode_id,segments):
    root=Path(dataset_root);eid=_episode_id(episode_id)
    if not (root/'meta/episodes'/f'{eid}.parquet').is_file():raise ValueError('goals require a committed episode')
    rows=_rows(eid,segments);folder=root/'goals';folder.mkdir(exist_ok=True);path=folder/f'{eid}.parquet';temp=folder/f'.{eid}-{uuid4().hex}.tmp'
    try:
        pq.write_table(pa.Table.from_pylist(rows,schema=_SCHEMA),temp,compression='zstd')
        with temp.open('r+b') as f:os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()
    return path


def read_episode_goals(dataset_root,episode_id):
    path=Path(dataset_root)/'goals'/f'{_episode_id(episode_id)}.parquet'
    return _rows(episode_id,pq.read_table(path).to_pylist()) if path.exists() else []


def transcript_fragments(data):
    if isinstance(data,dict):
        if 'segments' not in data and 'words' not in data:raise ValueError('timed segments or words required')
        data=data.get('segments',data.get('words'))
    if not isinstance(data,list):raise ValueError('transcript requires segment/word list')
    result=[]
    for row in data:
        if not isinstance(row,dict):raise ValueError('transcript fragment must be an object')
        start=row.get('start');end=row.get('end');text=row.get('text',row.get('word',''))
        if any(type(n) not in (int,float) or not math.isfinite(n) or n<0 for n in (start,end)) or end<start:raise ValueError('invalid transcript seconds')
        if not isinstance(text,str):raise ValueError('transcript text required')
        if text.strip():result.append((start,end,text.strip()))
    result.sort(key=lambda r:r[0]);return result


def align_transcript_to_goals(transcript_data,*,episode_id,episode_start_ns=0,hold_ms=15000,merge_gap_ms=1500,source='voice_whisper',audio_relpath=None):
    _episode_id(episode_id)
    if type(episode_start_ns) is not int or episode_start_ns<0 or any(type(n) is not int or n<0 for n in (hold_ms,merge_gap_ms)):raise ValueError('invalid alignment clock/window')
    utterances=[]
    for start,end,text in transcript_fragments(transcript_data):
        if utterances and start-utterances[-1][1]<=merge_gap_ms/1000 and len(utterances[-1][2])+1+len(text)<=512:
            previous=utterances[-1];utterances[-1]=(previous[0],max(previous[1],end),previous[2]+' '+text)
        else:utterances.append((start,end,text))
    result=[]
    for i,(start,end,text) in enumerate(utterances):
        begin=episode_start_ns+round(start*1e9);stop=episode_start_ns+round(end*1e9)+hold_ms*1_000_000
        if i+1<len(utterances):stop=min(stop,episode_start_ns+round(utterances[i+1][0]*1e9))
        result.append(GoalSegment(episode_id,begin,max(begin,stop),text,source,audio_relpath=audio_relpath))
    return result


def resolve_dialogue_for_tick(tick_ns,goal_rows,*,fallback_goal=''):
    """Half-open spans. Assistant has reply priority over simultaneous self text."""
    user = reply = None
    reply_priority = None
    for row in goal_rows:
        value = asdict(row) if isinstance(row, GoalSegment) else row
        start = value['start_ns']
        if not start <= tick_ns < value['end_ns']:
            continue
        speaker = value.get('speaker', 'user')
        if speaker == 'user':
            if user is None or start > user['start_ns']:
                user = value
        elif speaker in ('assistant', 'self'):
            priority = speaker == 'assistant', start
            if reply_priority is None or priority > reply_priority:
                reply = value
                reply_priority = priority
    return dict(
        user_goal=user['goal_text'] if user is not None else fallback_goal,
        reply_text=reply['goal_text'] if reply is not None else '',
        reply_speaker=reply['speaker'] if reply is not None else None,
    )


def resolve_goal_for_tick(tick_ns,goal_rows,fallback_goal=''):
    return resolve_dialogue_for_tick(tick_ns,goal_rows,fallback_goal=fallback_goal)['user_goal']

# Public event names requested by the offline teacher pipeline; same schema/implementation.
write_goal_events = write_episode_goals
read_goal_events = read_episode_goals
