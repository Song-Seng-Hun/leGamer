"""Optional evaluator-authored spoken goal timelines. No audio/ML resources on import."""
from bisect import bisect_right
from dataclasses import dataclass,asdict
from functools import lru_cache
from hashlib import sha256
from heapq import heappop, heappush
from pathlib import Path, PurePosixPath
import json
import math
import re
import pyarrow as pa
import pyarrow.parquet as pq
from ..core.episode_id import validate_episode_id
from .aligned_label_cache import load_or_compile
from .episode_sidecar import episode_sidecar_path, write_sidecar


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
    available_ns:int|None=None
    def __post_init__(self):
        validate_episode_id(self.episode_id)
        if any(type(n) is not int or not 0<=n<2**63 for n in (self.start_ns,self.end_ns)) or self.start_ns>self.end_ns:raise ValueError('invalid goal span')
        if self.available_ns is not None and (type(self.available_ns) is not int or not self.start_ns <= self.available_ns <= self.end_ns):
            raise ValueError('goal availability outside span')
        if not isinstance(self.goal_text,str) or not self.goal_text.strip() or len(self.goal_text.strip())>512:raise ValueError('goal text must have1..512 characters')
        object.__setattr__(self,'goal_text',self.goal_text.strip())
        if self.source not in ('voice_whisper','voice_live','manual_timeline','lumine2_teacher'):raise ValueError('invalid goal source')
        if self.speaker not in ('user','assistant','self'):raise ValueError('invalid dialogue speaker')
        if self.confidence is not None and (type(self.confidence) not in (int,float) or not math.isfinite(self.confidence) or not 0<=self.confidence<=1):raise ValueError('confidence must lie in[0,1]')
        path=self.audio_relpath
        if path is not None and (not isinstance(path,str) or not path or len(path)>256 or '\\' in path or ':' in path or PurePosixPath(path).is_absolute() or any(p in ('.','..','') for p in path.split('/'))):raise ValueError('unsafe audio relative path')


_SCHEMA=pa.schema([('episode_id',pa.string()),('start_ns',pa.int64()),('end_ns',pa.int64()),('goal_text',pa.string()),('source',pa.string()),('confidence',pa.float64()),('audio_relpath',pa.string()),('speaker',pa.string()),('available_ns',pa.int64())])


def _rows(eid,segments):
    rows=[s if isinstance(s,GoalSegment) else GoalSegment(**s) for s in segments]
    if any(s.episode_id!=eid for s in rows):raise ValueError('cross-episode goals')
    rows.sort(key=lambda s:(s.start_ns,s.end_ns))
    ends={}
    for row in sorted(rows, key=lambda row: row.start_ns if row.available_ns is None else row.available_ns):
        active_start = row.start_ns if row.available_ns is None else row.available_ns
        if active_start == row.end_ns:
            continue
        if active_start < ends.get(row.speaker, -1):
            raise ValueError('overlapping goal spans within speaker')
        ends[row.speaker] = row.end_ns
    return [asdict(s) for s in rows]


def write_episode_goals(dataset_root,episode_id,segments,*,model_sha256=None):
    path = episode_sidecar_path(dataset_root, episode_id, 'goals', require_committed=True)
    rows = _rows(episode_id, segments)
    schema = _SCHEMA
    if model_sha256 is not None:
        if not isinstance(model_sha256, str) or not re.fullmatch(r'[a-f0-9]{64}', model_sha256):
            raise ValueError('invalid goal model provenance digest')
        schema = schema.with_metadata({b'legamer.goal_model_sha256': model_sha256.encode('ascii')})
    return write_sidecar(path, rows, schema=schema)


def read_episode_goals(dataset_root, episode_id, *, content=None):
    path = episode_sidecar_path(dataset_root, episode_id, 'goals')
    if content is not None:
        return _rows(episode_id, pq.read_table(pa.BufferReader(content)).to_pylist())
    return _rows(episode_id, pq.read_table(path).to_pylist()) if path.exists() else []


def has_protected_goals(dataset_root, episode_id):
    return any(row['source'] != 'voice_whisper'
               for row in read_episode_goals(dataset_root, episode_id))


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


def align_transcript_to_goals(transcript_data,*,episode_id,episode_start_ns=0,hold_ms=15000,merge_gap_ms=1500,recognition_delay_ms=0,source='voice_whisper',audio_relpath=None):
    validate_episode_id(episode_id)
    if type(episode_start_ns) is not int or episode_start_ns<0 or any(type(n) is not int or n<0 for n in (hold_ms,merge_gap_ms,recognition_delay_ms)):raise ValueError('invalid alignment clock/window')
    utterances=[]
    for start,end,text in transcript_fragments(transcript_data):
        if utterances and start-utterances[-1][1]<=merge_gap_ms/1000 and len(utterances[-1][2])+1+len(text)<=512:
            previous=utterances[-1];utterances[-1]=(previous[0],max(previous[1],end),previous[2]+' '+text)
        else:utterances.append((start,end,text))
    ready = [episode_start_ns + round(end * 1e9) + recognition_delay_ms * 1_000_000
             for _, end, _ in utterances]
    result = []
    for i, (start, _, text) in enumerate(utterances):
        available = ready[i]
        if i + 1 < len(ready) and ready[i + 1] < available:
            # An overlapping fragment nested inside this speech cannot be
            # published as a later goal before this utterance has completed.
            ready[i + 1] = available
        stop = available + hold_ms * 1_000_000
        if i + 1 < len(ready):
            stop = min(stop, ready[i + 1])
        begin = episode_start_ns + round(start * 1e9)
        result.append(GoalSegment(episode_id, begin, stop, text, source,
                                  audio_relpath=audio_relpath, available_ns=available))
    return result


def _visible_from(row):
    available = row.get('available_ns')
    if available is not None:
        return available
    if row.get('speaker', 'user') == 'user' and row.get('source') == 'voice_whisper':
        # Older offline rows recorded speech onset and expiry only.
        return row['end_ns']
    return row['start_ns']


class DialogueTimeline:
    """Snapshot the winning goals between half-open episode time boundaries."""

    def __init__(self, rows):
        events = {}
        for rank, row in enumerate(rows):
            if isinstance(row, GoalSegment):
                row = asdict(row)
            start, end = _visible_from(row), row['end_ns']
            speaker = row.get('speaker', 'user')
            if start >= end or speaker not in ('user', 'assistant', 'self'):
                continue
            # Assistant wins over self. Within each speaker, prefer the
            # latest start and keep the first input row on ties.
            events.setdefault(start, []).append((speaker == 'self', -start, rank, end,
                                                 row['goal_text'], speaker))
            events.setdefault(end, [])
        active_users = []
        active_replies = []
        self._times = []
        self._winners = []
        for timestamp in sorted(events):
            for entry in events[timestamp]:
                heappush(active_users if entry[5] == 'user' else active_replies, entry)
            for heap in (active_users, active_replies):
                while heap and heap[0][3] <= timestamp:
                    heappop(heap)
            user = active_users[0][4] if active_users else None
            reply, speaker = active_replies[0][4:] if active_replies else ('', None)
            self._times.append(timestamp)
            self._winners.append((user, reply, speaker))

    def resolve(self, tick_ns, *, fallback_goal=''):
        index = bisect_right(self._times, tick_ns) - 1
        user, reply, speaker = self._winners[index] if index >= 0 else (None, '', None)
        return dict(user_goal=fallback_goal if user is None else user,
                    reply_text=reply, reply_speaker=speaker)


@lru_cache(maxsize=2)
def _timeline_code_key(has_overlay):
    paths = [Path(__file__)]
    if has_overlay:
        paths.append(paths[0].with_name('dialogue_augmentation.py'))
    return b''.join(sha256(path.read_bytes()).digest() for path in paths)


def _encode_dialogue(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf8')


def _load_dialogue_snapshot(dataset_root, episode_id, content_digest, *, approved_rows=(), compile_snapshot=None):
    key = sha256(b'episode-dialogue-v1' + _timeline_code_key(bool(approved_rows)))
    key.update(_encode_dialogue(episode_id))
    key.update(content_digest)
    key.update(_encode_dialogue(approved_rows))
    return load_or_compile(Path(dataset_root) / '.dialogue-timeline-cache', episode_id, key.digest(), compile_snapshot)


def _read_pinned_episode_goals(dataset_root, episode_id, *, content, checksum):
    """Use the digest of the same snapshot already verified by the caller."""
    table = _load_dialogue_snapshot(dataset_root, episode_id, bytes.fromhex(checksum))
    if table is None:
        return read_episode_goals(dataset_root, episode_id, content=content)
    return json.loads(table['snapshot'][0].as_py())[0]


def load_episode_dialogue(dataset_root, episode_id, *, approved_rows=(), read_only=False,
                          include_provenance=False):
    # The trainer passes only rows returned by the existing export verifier.
    path = episode_sidecar_path(dataset_root, episode_id, 'goals')
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        content = None
    if content is None and not approved_rows:
        empty = [], DialogueTimeline(())
        return (*empty, None) if include_provenance else empty

    content_digest = sha256(content).digest() if content is not None else b'\0' * 32
    original = None

    def compile_timeline():
        rows = [] if content is None else read_episode_goals(dataset_root, episode_id, content=content)
        if approved_rows:
            from .dialogue_augmentation import overlay_replies
            rows = overlay_replies(rows, list(approved_rows))
        return rows, DialogueTimeline(rows)

    def compile_snapshot():
        nonlocal original
        original = compile_timeline()
        rows, timeline = original
        snapshot = _encode_dialogue((rows, timeline._times, timeline._winners))
        return pa.table({'snapshot': pa.array([snapshot], type=pa.large_binary())})

    table = _load_dialogue_snapshot(dataset_root, episode_id, content_digest, approved_rows=approved_rows,
                                    compile_snapshot=None if read_only else compile_snapshot)
    if table is None:
        rows, timeline = compile_timeline()
    elif original is not None:
        rows, timeline = original
    else:
        rows, times, winners = json.loads(table['snapshot'][0].as_py())
        timeline = DialogueTimeline.__new__(DialogueTimeline)
        timeline._times, timeline._winners = times, winners
    if not include_provenance:
        return rows, timeline
    provenance = None
    if content is not None and any(row['source'] == 'voice_whisper' for row in rows):
        metadata = pq.ParquetFile(pa.BufferReader(content)).schema_arrow.metadata or {}
        pin = metadata.get(b'legamer.goal_model_sha256', b'')
        provenance = pin.decode('ascii') if re.fullmatch(rb'[a-f0-9]{64}', pin) else 'untracked'
    return rows, timeline, provenance


def resolve_dialogue_for_tick(tick_ns,goal_rows,*,fallback_goal=''):
    """Half-open spans. Assistant has reply priority over simultaneous self text."""
    if isinstance(goal_rows, DialogueTimeline):
        return goal_rows.resolve(tick_ns, fallback_goal=fallback_goal)
    user = reply = None
    user_start = reply_priority = None
    for row in goal_rows:
        value = asdict(row) if isinstance(row, GoalSegment) else row
        start = _visible_from(value)
        if not start <= tick_ns < value['end_ns']:
            continue
        speaker = value.get('speaker', 'user')
        if speaker == 'user':
            if user_start is None or start > user_start:
                user, user_start = value, start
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
