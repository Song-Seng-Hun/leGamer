"""Optional offline pending speech opportunities; no ML or I/O on import.

Candidates are annotations, never observations, spoken text or positive/negative
speech labels. Consumers must use covered pieces, not a logical envelope's holes.
"""
from bisect import bisect_right
from dataclasses import asdict,fields
from pathlib import Path
import hashlib
import json

from ..core.atomic_json import write_json_atomic
from .mic_source import select_microphone_audio, read_microphone_clock
from .speech_fill_windows import FillPolicy,plan_windows

FORMAT='speech-fill-v1'

def _derive(root,seed,policy,*,episode_context=None):
    if type(seed) is not int or not 0<=seed<2**63:raise ValueError('nonnegative integer seed required')
    if not root.is_dir():raise ValueError('dataset root must exist')
    from ..tools.stt_batch import (
        _marker,_safe_folder,_sha,TIMESTAMP_GUARD,screen_stt_segments,VADConfig,
        context_recipe_from_manifest,validate_single_manifest,
    )
    from ..tools.stt_context import process_context_group
    from ..tools.stt_vad import VAD_CONFIRMATION
    audio=_safe_folder(root,'audio');goals=_safe_folder(root,'goals');pins={};records=[];groups={};inventory=[]
    def pin(path,required=True,*,read=False):
        rel=path.relative_to(root).as_posix()
        if path.is_symlink() or (path.exists() and not path.is_file()):raise ValueError('regular source files required')
        if not path.is_file():
            if required:raise ValueError('missing STT/source evidence: '+rel)
            pins[rel] = None
            return None
        if read:
            content = path.read_bytes()
            pins[rel] = hashlib.sha256(content).hexdigest()
            return content
        pins[rel] = _sha(path)
    for marker in sorted((root/'meta/episodes').glob('*.parquet')):
        eid=marker.stem;mic=select_microphone_audio(audio,eid)
        if mic is None:continue
        clock=mic.with_suffix('.json');out=audio/f'{eid}.stt.json'
        pin(marker);pin(mic)
        meta=_marker(root,eid);epoch=meta.get('session_epoch');end=meta.get('end_ns')
        if meta.get('task_type')!='window_capture' or not isinstance(epoch,str) or not epoch or type(end) is not int or not meta['start_ns']<=end<2**63:raise ValueError('finalized recorder session/end clock required')
        mic_clock=read_microphone_clock(clock,meta['start_ns'],content=pin(clock,read=True))
        if mic_clock is None or mic_clock[1] is None:raise ValueError('microphone evidence requires a recorded frame count')
        origin,size=mic_clock
        m=json.loads(pin(out,read=True).decode('utf8'))
        if not isinstance(m,dict) or m.get('schema_version') not in ('stt-batch-v2','stt-batch-v3') or m.get('episode_id')!=eid or m.get('audio_relpath')!=mic.relative_to(root).as_posix() or m.get('audio_sha256')!=pins[mic.relative_to(root).as_posix()] or m.get('audio_samples')!=size or m.get('sample_rate')!=16000:raise ValueError('STT source/hash mismatch')
        config=m.get('vad_config')
        if not isinstance(config,dict) or set(config)!={f.name for f in fields(VADConfig)} or m.get('vad_backend')!='silero' or m.get('vad_confirmation')!=VAD_CONFIRMATION or not config.get('confirm_core'):raise ValueError('current confirmed Silero STT evidence required')
        VADConfig(**config)
        rec=dict(eid=eid,epoch=epoch,origin=origin,samples=size,audio=mic,clock=clock,marker=marker,out=out,manifest=m,end=min(end,origin+size*62500))
        if rec['end']<origin:raise ValueError('microphone outside recorded episode coverage')
        if episode_context is not None:
            episode_context[eid] = (meta, origin, m)
        records.append(rec);groups.setdefault(epoch,[]).append(rec);inventory.append([eid,mic.name])
    if not records:raise ValueError('no finalized microphone STT evidence')
    for recs in groups.values():
        versions={r['manifest']['schema_version'] for r in recs}
        if len(versions)!=1:raise ValueError('inconsistent session STT evidence; rebuild STT cohort')
        if 'stt-batch-v3' in versions:
            recipe=context_recipe_from_manifest(recs[0]['manifest'])
            process_context_group(recs,recipe=recipe,overwrite=False,screen=screen_stt_segments,guard=TIMESTAMP_GUARD)
        else:
            for r in recs:
                m=r['manifest'];size=r['samples'];relative=r['audio'].relative_to(root).as_posix()
                spans,r['vad_review_spans']=validate_single_manifest(
                    m,eid=r['eid'],audio_relpath=relative,checksum=pins[relative],confirmation=VAD_CONFIRMATION,
                )
                r['spans']=[(min(size,s['start_ms']*16),min(size,s['end_ms']*16)) for s in spans]
    candidates=[]
    for epoch,recs in sorted(groups.items()):
        coverage=[];blocked=[]
        for r in recs:
            a=r['origin'];m=r['manifest'];size=r['samples']
            if r['end']>a:coverage.append(dict(episode_id=r['eid'],start_ns=a,end_ns=r['end']))
            blocked.extend((a+lo*62500,a+hi*62500) for lo,hi in r['spans'] if lo<hi)
            blocked.extend((a+s['start_sample']*62500,a+s['end_sample']*62500) for s in r['vad_review_spans'])
            # Block all actual STT inputs, irrespective of text/hallucination.
            base=m['context']['origin_ns'] if m['schema_version']=='stt-batch-v3' else a
            blocked.extend((base+c['start_sample']*62500,base+c['end_sample']*62500) for c in m['raw_windows'])
            goal = goals / f"{r['eid']}.parquet"
            content = pin(goal, False, read=True)
            if content is not None:
                from .voice_goals import read_episode_goals
                blocked.extend((g['start_ns'],g['end_ns']) for g in read_episode_goals(root,r['eid'],content=content) if g['speaker'] in ('assistant','self') and g['start_ns']<g['end_ns'])
        rows=plan_windows(coverage,blocked,epoch,seed,policy)
        candidates.extend(dict(row,kind='speech_fill_candidate',status='pending',speaker='self') for row in rows)
    for rel,checksum in pins.items():
        path=root/rel
        if path.is_symlink() or (_sha(path) if path.is_file() else None)!=checksum:raise ValueError('source changed during planning')
    return dict(format=FORMAT,policy=asdict(policy),seed=seed,inventory=inventory,source_pins=[dict(path=k,sha256=v) for k,v in sorted(pins.items())],session_epochs=sorted(groups),candidates=candidates)

def _path(root):
    folder=root/'speech_fill'
    if folder.resolve()!=folder:raise ValueError('speech_fill must not redirect outside dataset')
    p=folder/'plan.json'
    if p.is_symlink():raise ValueError('regular speech-fill plan required')
    return p

def build_speech_fill_plan(dataset_root,*,seed=0,policy=None,overwrite=False,dry_run=False):
    root=Path(dataset_root).resolve();p=_path(root);doc=_derive(root,seed,policy or FillPolicy())
    if dry_run:return doc
    if p.exists() and not overwrite:
        if json.loads(p.read_text('utf8'))!=doc:raise ValueError('speech-fill source/policy mismatch; use --overwrite')
        return doc
    p.parent.mkdir(exist_ok=True)
    write_json_atomic(p, doc, indent=2)
    return doc

def read_speech_fill_plan(dataset_root, *, episode_metadata=None, episode_context=None):
    """Expose accepted episode metadata, or (metadata, audio origin, manifest) tuples."""
    root=Path(dataset_root).resolve();p=_path(root)
    if not p.exists():return None
    doc=json.loads(p.read_text('utf8'));policy=doc.get('policy') if isinstance(doc,dict) else None
    if not isinstance(doc,dict) or doc.get('format')!=FORMAT or not isinstance(policy,dict) or set(policy)!={f.name for f in fields(FillPolicy)}:raise ValueError('invalid speech-fill plan')
    context = {} if episode_metadata is not None or episode_context is not None else None
    expected=_derive(root,doc.get('seed'),FillPolicy(**policy),episode_context=context)
    if expected!=doc:raise ValueError('stale speech-fill source/annotation mismatch; rebuild plan')
    if episode_metadata is not None:
        episode_metadata.update((eid, values[0]) for eid, values in context.items())
    if episode_context is not None:
        episode_context.update(context)
    return doc

class SpeechFillIndex:
    """Episode-local, half-open coverage for repeated loss-only lookups."""

    def __init__(self, plan):
        by_episode = {}
        for candidate in plan['candidates']:
            for part in candidate['pieces']:
                start, end = part['start_ns'], part['end_ns']
                if start < end:
                    by_episode.setdefault(part['episode_id'], []).append((start, end))

        self._intervals = {}
        for episode_id, spans in by_episode.items():
            starts, ends = [], []
            for start, end in sorted(spans):
                if ends and start <= ends[-1]:
                    ends[-1] = max(ends[-1], end)
                else:
                    starts.append(start)
                    ends.append(end)
            self._intervals[episode_id] = (starts, ends)

    def pending_at(self, episode_id, tick_ns):
        starts, ends = self._intervals.get(episode_id, ((), ()))
        position = bisect_right(starts, tick_ns) - 1
        return position >= 0 and tick_ns < ends[position]


def pending_at(plan,episode_id,tick_ns):
    """One-off loss-only lookup on a plan document; use SpeechFillIndex for batches."""
    return plan is not None and any(part['episode_id']==episode_id and part['start_ns']<=tick_ns<part['end_ns'] for row in plan['candidates'] for part in row['pieces'])
