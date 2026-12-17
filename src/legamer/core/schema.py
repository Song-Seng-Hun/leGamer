"""CPU contracts. IDs bind records; ns timestamps select causal views, never identities."""
from dataclasses import dataclass, field
from typing import Optional, Tuple
from .profiles import ActionProfile, DataView, StreamSettings
from .action import ActionChunk, ActionState


def ns(value, *, nullable=False):
    if value is None and nullable: return
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError('session time must be nonnegative int64 ns')


def identity(*values):
    if any(not isinstance(v,str) or not v for v in values):
        raise ValueError('nonempty string IDs required')


@dataclass(frozen=True)
class FrameRecord:
    frame_id: str
    episode_id: str
    stream_id: str
    frame_seq: int
    capture_ns: int
    available_ns: int
    target_version: str
    width: int = 256
    height: int = 256
    profile: str = ActionProfile.UI_CLIENT_PX.value

    def __post_init__(self):
        identity(self.frame_id,self.episode_id,self.stream_id,self.target_version)
        ns(self.capture_ns); ns(self.available_ns)
        ActionProfile(self.profile)
        if self.available_ns < self.capture_ns or type(self.frame_seq) is not int or self.frame_seq<0:
            raise ValueError('invalid frame sequence/time')
        if any(type(v) is not int or v<2 for v in (self.width,self.height)):
            raise ValueError('invalid frame geometry')


RAW_INPUT_EVENT_KINDS = ('move', 'down', 'up', 'wheel', 'text', 'input_state', 'boundary', 'unsupported')


@dataclass(frozen=True)
class RawInputEvent:
    event_id: str
    episode_id: str
    sequence: int
    occurred_ns: int
    available_ns: int
    kind: str
    channel: str = ''
    value: object = None
    step_id: str = ''

    def __post_init__(self):
        identity(self.event_id,self.episode_id)
        ns(self.occurred_ns); ns(self.available_ns)
        if type(self.sequence) is not int or self.sequence<0 or self.available_ns<self.occurred_ns:
            raise ValueError('invalid raw sequence/time')
        if self.kind not in RAW_INPUT_EVENT_KINDS: raise ValueError('unknown event kind')


@dataclass(frozen=True)
class TextEvent:
    text_event_id: str
    episode_id: str
    utterance_id: str
    revision_seq: int
    origin: str
    status: str
    text: str
    content_start_ns: int
    content_end_ns: Optional[int]
    available_ns: Optional[int]
    supersedes_text_event_id: Optional[str] = None
    derivation_run_id: str = 'live'
    source_track_id: Optional[str] = None
    language: Optional[str] = None
    speaker: str = 'unknown'
    confidence: Optional[float] = None

    def __post_init__(self):
        identity(self.text_event_id,self.episode_id,self.utterance_id,self.derivation_run_id)
        if type(self.revision_seq) is not int or self.revision_seq<1: raise ValueError('invalid revision')
        if self.origin not in ('live_stt','offline_stt','manual_text','system_note') or self.status not in ('partial','final','corrected','retracted'):
            raise ValueError('unknown text origin/status')
        ns(self.content_start_ns); ns(self.content_end_ns,nullable=True); ns(self.available_ns,nullable=True)
        if self.content_end_ns is not None and self.content_end_ns<self.content_start_ns:
            raise ValueError('reversed content span')
        if not isinstance(self.text,str): raise ValueError('text required')
        if self.origin=='offline_stt' and self.available_ns is not None: raise ValueError('offline STT has no live availability')
        if self.origin!='offline_stt' and self.available_ns is None: raise ValueError('live availability required')
        if self.available_ns is not None and self.available_ns < (self.content_end_ns if self.content_end_ns is not None else self.content_start_ns):
            raise ValueError('text available before source content')


@dataclass(frozen=True)
class PlanEvent:
    plan_event_id: str
    episode_id: str
    plan_id: str
    revision_seq: int
    op: str
    text: str
    available_ns: int
    source_text_event_ids: Tuple[str,...] = ()
    supersedes_plan_event_id: Optional[str] = None
    declared_target_start_ns: Optional[int] = None
    declared_target_end_ns: Optional[int] = None

    def __post_init__(self):
        identity(self.plan_event_id,self.episode_id,self.plan_id)
        ns(self.available_ns); ns(self.declared_target_start_ns,nullable=True); ns(self.declared_target_end_ns,nullable=True)
        if type(self.revision_seq) is not int or self.revision_seq<1 or self.op not in ('create','revise','cancel'):
            raise ValueError('invalid plan revision/op')
        if not isinstance(self.text,str) or not isinstance(self.source_text_event_ids,tuple): raise ValueError('invalid plan payload')
        if self.declared_target_start_ns is not None and self.declared_target_end_ns is not None and self.declared_target_end_ns<self.declared_target_start_ns:
            raise ValueError('reversed declared span')

    def validate_sources(self, texts):
        by_id={t.text_event_id:t for t in texts}
        for ref in self.source_text_event_ids:
            t=by_id.get(ref)
            if t is None or t.episode_id!=self.episode_id: raise ValueError('missing/cross-episode text FK')
            if t.available_ns is None or t.available_ns>self.available_ns: raise ValueError('plan precedes its text source')


def _revisions(rows, id_field, group_fields, supersedes_field):
    ids={}
    groups={}
    for row in rows:
        rid=getattr(row,id_field)
        if rid in ids: raise ValueError('duplicate event PK')
        ids[rid]=row
        group=tuple(getattr(row,k) for k in group_fields)
        groups.setdefault(group,[]).append(row)
    for group,items in groups.items():
        ordered=sorted(items,key=lambda r:r.revision_seq)
        previous=None
        for row in ordered:
            if row.revision_seq != (1 if previous is None else previous.revision_seq+1): raise ValueError('missing/duplicate revision')
            ref=getattr(row,supersedes_field)
            if ref != (None if previous is None else getattr(previous,id_field)): raise ValueError('invalid supersedes FK')
            if previous is not None and row.available_ns is not None and previous.available_ns is not None and row.available_ns<previous.available_ns:
                raise ValueError('revision available out of order')
            previous=row
    return groups


def _text_revision_groups(rows):
    return _revisions(rows,'text_event_id',('episode_id','utterance_id','derivation_run_id'),'supersedes_text_event_id')


def asof_text(rows,episode_id,decision_ns,view=DataView.LIVE_ASOF):
    ns(decision_ns); view=DataView(view)
    groups=_text_revision_groups(tuple(rows))
    selected=[]
    for (ep,_,_),items in groups.items():
        if ep!=episode_id: continue
        allowed=[r for r in items if view!=DataView.LIVE_ASOF or (r.origin!='offline_stt' and r.available_ns is not None and r.available_ns<=decision_ns)]
        if allowed:
            latest=max(allowed,key=lambda r:r.revision_seq)
            if latest.status!='retracted': selected.append(latest)
    return tuple(sorted(selected,key=lambda r:r.text_event_id))


def asof_plans(rows,episode_id,decision_ns):
    ns(decision_ns)
    groups=_revisions(tuple(rows),'plan_event_id',('episode_id','plan_id'),'supersedes_plan_event_id')
    result=[]
    for (ep,_),items in groups.items():
        if ep!=episode_id: continue
        ordered=sorted(items,key=lambda r:r.revision_seq)
        if ordered[0].op!='create' or any(r.op=='create' for r in ordered[1:]): raise ValueError('plan lifecycle must begin with one create')
        eligible=[r for r in ordered if r.available_ns<=decision_ns]
        if eligible:
            current=max(eligible,key=lambda r:r.revision_seq)
            if current.op!='cancel': result.append(current)
    return tuple(sorted(result,key=lambda r:r.plan_event_id))


@dataclass(frozen=True)
class PlanActionLink:
    link_id: str
    episode_id: str
    plan_event_id: str
    raw_event_ids: Tuple[str,...]
    relation: str
    def __post_init__(self):
        identity(self.link_id,self.episode_id,self.plan_event_id)
        if self.relation not in ('attempted','completed','aborted','unmatched'): raise ValueError('invalid outcome relation')

    def validate_sources(self, plans, events):
        if not any(p.plan_event_id==self.plan_event_id and p.episode_id==self.episode_id for p in plans): raise ValueError('missing plan FK')
        valid={r.event_id for r in events if r.episode_id==self.episode_id}
        if not set(self.raw_event_ids)<=valid: raise ValueError('missing raw event FK')


@dataclass(frozen=True)
class ObservationBundle:
    episode_id: str
    session_epoch: str
    decision_ns: int
    frames: Tuple[FrameRecord,...]
    action_state: ActionState = field(default_factory=ActionState)
    texts: Tuple[TextEvent,...] = ()
    plans: Tuple[PlanEvent,...] = ()
    def __post_init__(self):
        identity(self.episode_id,self.session_epoch); ns(self.decision_ns)
        for r in (*self.frames,*self.texts,*self.plans):
            if r.episode_id!=self.episode_id or r.available_ns is None or r.available_ns>self.decision_ns:
                raise ValueError('cross-episode/future/nonlive observation')
        if any(t.origin=='offline_stt' for t in self.texts): raise ValueError('offline text in live observation')


@dataclass(frozen=True)
class ActionProposal:
    proposal_id: str
    episode_id: str
    session_epoch: str
    base_snapshot_id: str
    observation_frame_ids: Tuple[str,...]
    available_ns: int
    chunk: ActionChunk
    def __post_init__(self):
        identity(self.proposal_id,self.episode_id,self.session_epoch,self.base_snapshot_id)
        ns(self.available_ns)

    def validate_observation(self,observation):
        if (self.episode_id,self.session_epoch)!=(observation.episode_id,observation.session_epoch): raise ValueError('proposal observation binding')
        if self.available_ns<observation.decision_ns: raise ValueError('proposal before decision')
        if not set(self.observation_frame_ids)<={f.frame_id for f in observation.frames}: raise ValueError('unknown frame FK')
        if self.chunk.profile!=observation.action_state.profile: raise ValueError('profile mismatch')


@dataclass(frozen=True)
class ExecutionReceipt:
    receipt_id: str
    episode_id: str
    proposal_id: str
    status: str
    actual_ns: int
    executed_step_ids: Tuple[str,...] = ()
    reason: Optional[str] = None
    accepted: Optional[bool] = None
    driver_calls: Tuple[dict,...] = ()
    observed_effect: Optional[dict] = None
    driver_kind: str = ''
    def __post_init__(self):
        if self.accepted is not None and type(self.accepted) is not bool:raise ValueError('accepted must be bool or null')
        if self.status=='executed' and self.accepted is False:raise ValueError('rejected proposal cannot execute')
        if self.driver_calls and self.status!='executed':raise ValueError('driver calls require an executed receipt')
        identity(self.receipt_id,self.episode_id,self.proposal_id); ns(self.actual_ns)
        if self.status not in ('proposed','accepted','rejected','executed','effect','dropped'): raise ValueError('unknown receipt state')

    def validate_proposal(self,p):
        if (p.proposal_id,p.episode_id)!=(self.proposal_id,self.episode_id): raise ValueError('receipt proposal FK')
        if self.actual_ns<p.available_ns: raise ValueError('receipt before proposal')
        if not set(self.executed_step_ids)<={s.step_id for s in p.chunk.steps[:p.chunk.commit_prefix]}: raise ValueError('uncommitted step executed')
        if self.status!='executed' and self.executed_step_ids: raise ValueError('nonexecuted receipt has executed IDs')


OPTIONAL_STREAMS=('audio_system','audio_mic','video_webcam','text_events','plan_events','face_rig')

@dataclass(frozen=True)
class EpisodeMeta:
    dataset_id: str
    episode_id: str
    session_epoch: str
    task_id: str
    seed: int
    split: str
    task_type: str
    start_ns: int = 0
    end_ns: int = 0
    profile: str = ActionProfile.UI_CLIENT_PX.value
    optional_streams: dict = field(default_factory=lambda:{s:StreamSettings() for s in OPTIONAL_STREAMS})
    def __post_init__(self):
        identity(self.dataset_id,self.episode_id,self.session_epoch,self.task_id)
        ns(self.start_ns); ns(self.end_ns); ActionProfile(self.profile)
        if self.end_ns<self.start_ns or type(self.seed) is not int or self.split not in ('train','eval') or self.task_type not in ('click','toggle','drag','window_capture','video_import','teacher_adapter'):
            raise ValueError('invalid episode metadata')
        if set(self.optional_streams)!=set(OPTIONAL_STREAMS) or any(not isinstance(s,StreamSettings) for s in self.optional_streams.values()):
            raise ValueError('all optional stream settings required')
