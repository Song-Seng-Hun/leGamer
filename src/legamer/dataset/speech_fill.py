"""Optional offline pending speech opportunities; no ML or I/O on import.

Candidates are annotations, never observations, spoken text or positive/negative
speech labels. Consumers must use covered pieces, not a logical envelope's holes.
"""
from bisect import bisect_right
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict,fields
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import SpooledTemporaryFile
import hashlib
import json
import sqlite3
import sys

from ..core.atomic_json import write_json_atomic
from .mic_source import (microphone_archive, microphone_archive_hashes, microphone_clock_path,
                         read_microphone_clock, select_microphone_audio)
from .speech_fill_windows import FillPolicy,plan_windows

FORMAT='speech-fill-v1'
_MIN_CACHED_COVERAGE_NS = 300 * 10**9
_MAX_WINDOW_RECEIPT_BYTES = 2 * 1024**2
_MIN_CACHED_AUDIO_BYTES = 4 * 1024**2


def _microphone_inventory(root, audio):
    for marker in sorted((root/'meta/episodes').glob('*.parquet')):
        mic = select_microphone_audio(audio, marker.stem)
        if mic is not None:
            yield marker, mic


def _speech_fill_sources_match(root, plan, source_pins, *, audio_digest=None):
    from ..tools.stt_batch import _safe_folder, _sha

    audio = _safe_folder(root, 'audio')
    _safe_folder(root, 'goals')
    inventory = [[marker.stem, mic.name] for marker, mic in _microphone_inventory(root, audio)]
    if inventory != plan['inventory']:
        return False
    for pin in source_pins:
        path = root / pin['path']
        if not path.is_relative_to(root) or path.resolve() != path or (path.exists() and not path.is_file()):
            return False
        digest = (audio_digest if audio_digest is not None
                  and path.parent in (audio, root/'audio_sessions') and path.suffix in ('.wav', '.flac')
                  and path.is_file() and path.stat().st_size >= _MIN_CACHED_AUDIO_BYTES
                  else _sha)
        if (digest(path) if path.is_file() else None) != pin['sha256']:
            return False
    return True


def _derive(root,seed,policy,*,episode_metadata=None,episode_context=None,recorded_dialogue=None,
            context_receipts=None, window_db=None, window_updates=None):
    if type(seed) is not int or not 0<=seed<2**63:raise ValueError('nonnegative integer seed required')
    if not root.is_dir():raise ValueError('dataset root must exist')
    from ..tools.stt_batch import (
        _marker,_safe_folder,_sha,TIMESTAMP_GUARD,screen_stt_segments,VADConfig,
        context_recipe_from_manifest,validate_single_manifest,_CONTEXT_SPOOL_BYTES,_LONG_CONTEXT_SPOOL_SAMPLES,
    )
    from ..tools.stt_context import process_context_group,read_context_row,stage_context_row
    from ..tools.stt_vad import VAD_CONFIRMATION
    audio=_safe_folder(root,'audio');goals=_safe_folder(root,'goals');pins={};groups={};inventory=[]
    def pin(path,required=True,*,read=False):
        rel=path.relative_to(root).as_posix()
        if path.is_symlink() or (path.exists() and not path.is_file()):raise ValueError('regular source files required')
        if not path.is_file():
            if required:raise ValueError('missing STT/source evidence: '+rel)
            if pins.get(rel) is not None:
                raise ValueError('source changed during planning')
            pins[rel] = None
            return None
        content = path.read_bytes() if read else None
        checksum = hashlib.sha256(content).hexdigest() if read else _sha(path)
        if rel in pins and pins[rel] != checksum:
            raise ValueError('source changed during planning')
        pins[rel] = checksum
        return content
    with microphone_archive_hashes(root, read_only=True) as archive_cache:
        for marker, mic in _microphone_inventory(root, audio):
            eid = marker.stem
            clock=microphone_clock_path(mic);out=audio/f'{eid}.stt.json'
            pin(marker);pin(mic)
            archive = None
            if mic.suffix=='.micref':
                archive,_,_,checksum=microphone_archive(mic,cache=archive_cache)
                pins[archive.relative_to(root).as_posix()]=checksum
            meta=_marker(root,eid);epoch=meta.get('session_epoch');end=meta.get('end_ns')
            if meta.get('task_type')!='window_capture' or not isinstance(epoch,str) or not epoch or type(end) is not int or not meta['start_ns']<=end<2**63:raise ValueError('finalized recorder session/end clock required')
            mic_clock=read_microphone_clock(clock,meta['start_ns'],content=pin(clock,read=True))
            if mic_clock is None or mic_clock[1] is None:raise ValueError('microphone evidence requires a recorded frame count')
            origin,size=mic_clock
            rec=dict(eid=eid,epoch=epoch,origin=origin,samples=size,audio=mic,clock=clock,
                     marker=marker,out=out,archive=archive,end=min(end,origin+size*62500),meta=meta)
            if rec['end']<origin:raise ValueError('microphone outside recorded episode coverage')
            groups.setdefault(epoch,[]).append(rec);inventory.append([eid,mic.name])
    if not groups:raise ValueError('no finalized microphone STT evidence')

    def pinned_digest(path):
        return pins[path.relative_to(root).as_posix()]

    candidates=[]
    verified = {}
    if context_receipts is not None:
        tools = Path(__file__).parents[1]/'tools'
        validator = hashlib.sha256()
        for path in (Path(__file__), *(tools/name for name in ('stt_batch.py', 'stt_context.py', 'stt_vad.py'))):
            validator.update(hashlib.sha256(path.read_bytes()).digest())
    window_recipe = None
    eligible_epochs = set()
    if window_db is not None or window_updates is not None:
        eligible_epochs = {epoch for epoch, recs in groups.items()
                           if sum(r['end'] - r['origin'] for r in recs) >= _MIN_CACHED_COVERAGE_NS}
    if eligible_epochs:
        recipe = hashlib.sha256(b'speech-fill-windows-v1')
        dataset = Path(__file__).parent
        tools = dataset.parent/'tools'
        for path in (Path(__file__), *(dataset/name for name in ('speech_fill_windows.py', 'mic_source.py',
                                                               'voice_goals.py', 'episode_marker.py',
                                                               'episode_sidecar.py')),
                     *(tools/name for name in ('stt_batch.py', 'stt_context.py', 'stt_vad.py'))):
            recipe.update(hashlib.sha256(path.read_bytes()).digest())
        import sys
        import pyarrow

        recipe.update(json.dumps((seed, asdict(policy), list(sys.version_info[:3]), pyarrow.__version__),
                                 sort_keys=True).encode())
        window_recipe = recipe.digest()

    def window_key(epoch, recs):
        evidence = [
            (r['eid'], r['audio'].name, r['origin'], r['end'], r['samples'],
             *(pinned_digest(r[name]) for name in ('audio','clock','marker','out')),
             pinned_digest(r['archive']) if r['archive'] is not None else None,
             pinned_digest(goals/f"{r['eid']}.parquet"))
            for r in recs
        ]
        return hashlib.sha256(window_recipe + json.dumps((epoch, evidence), separators=(',', ':')).encode()).digest()

    for epoch,recs in sorted(groups.items()):
        eligible = epoch in eligible_epochs
        cached = _read_window_result(window_db, epoch) if eligible and window_db is not None else None
        if cached is not None and episode_context is None and recorded_dialogue is None:
            # Matching source bytes have passed the full validation already.
            # The final pin sweep below still guards changes during this read.
            for r in recs:
                pin(r['out'])
                pin(goals/f"{r['eid']}.parquet", False)
            if window_key(epoch, recs) == cached[0]:
                candidates.extend(dict(row,kind='speech_fill_candidate',status='pending',speaker='self') for row in cached[1])
                if episode_metadata is not None:
                    episode_metadata.update((r['eid'], r['meta']) for r in recs)
                if context_receipts is not None and epoch in context_receipts:
                    verified[epoch] = context_receipts[epoch]
                continue
        long_group=sum(r['samples'] for r in recs)>=_LONG_CONTEXT_SPOOL_SAMPLES
        # The planner also runs on read-only datasets. The temporary spool is private.
        store=(SpooledTemporaryFile(max_size=_CONTEXT_SPOOL_BYTES,mode='w+t',
                                    encoding='utf8',newline='\n') if long_group else nullcontext())
        with store as spool:
            versions=set();recipe=None
            for r in recs:
                eid=r['eid'];relative=r['audio'].relative_to(root).as_posix()
                m=json.loads(pin(r['out'],read=True).decode('utf8'))
                if not isinstance(m,dict) or m.get('schema_version') not in ('stt-batch-v2','stt-batch-v3') or m.get('episode_id')!=eid or m.get('audio_relpath')!=relative or m.get('audio_sha256')!=pins[relative] or m.get('audio_samples')!=r['samples'] or m.get('sample_rate')!=16000:raise ValueError('STT source/hash mismatch')
                config=m.get('vad_config')
                if not isinstance(config,dict) or set(config)!={f.name for f in fields(VADConfig)} or m.get('vad_backend')!='silero' or m.get('vad_confirmation')!=VAD_CONFIRMATION or not config.get('confirm_core'):raise ValueError('current confirmed Silero STT evidence required')
                VADConfig(**config)
                version=m['schema_version'];versions.add(version)
                if version=='stt-batch-v3' and recipe is None:recipe=context_recipe_from_manifest(m)
                if spool is None:
                    r['manifest']=m
                else:
                    r['manifest_offset']=stage_context_row(spool,m)
                del m
            if len(versions)!=1:raise ValueError('inconsistent session STT evidence; rebuild STT cohort')
            if 'stt-batch-v3' in versions:
                receipt = None
                if context_receipts is not None:
                    evidence = [tuple(pinned_digest(r[name]) for name in ('audio','clock','marker','out'))
                                for r in recs]
                    receipt = hashlib.sha256(validator.digest() + json.dumps(evidence).encode()).digest()
                    verified[epoch] = receipt
                if receipt is None or context_receipts.get(epoch) != receipt:
                    process_context_group(recs, recipe=recipe, overwrite=False, screen=screen_stt_segments,
                                          guard=TIMESTAMP_GUARD, _cache_source_digest=pinned_digest, _staged=spool)
            coverage=[];blocked=[]
            for r in recs:
                eid=r['eid'];a=r['origin'];size=r['samples']
                m=r.pop('manifest') if spool is None else read_context_row(spool,r.pop('manifest_offset'))
                if m['schema_version']=='stt-batch-v2':
                    relative=r['audio'].relative_to(root).as_posix()
                    spans,r['vad_review_spans']=validate_single_manifest(
                        m,eid=eid,audio_relpath=relative,checksum=pins[relative],confirmation=VAD_CONFIRMATION,
                    )
                    r['spans']=[(min(size,s['start_ms']*16),min(size,s['end_ms']*16)) for s in spans]
                elif 'spans' not in r:
                    # The exact manifest and its whole cohort already passed validation.
                    r['spans'] = m['speech_sample_spans']
                    r['vad_review_spans'] = m['vad_review_spans']
                if r['end']>a:coverage.append(dict(episode_id=eid,start_ns=a,end_ns=r['end']))
                blocked.extend((a+lo*62500,a+hi*62500) for lo,hi in r['spans'] if lo<hi)
                blocked.extend((a+s['start_sample']*62500,a+s['end_sample']*62500) for s in r['vad_review_spans'])
                # Block all actual STT inputs, irrespective of text/hallucination.
                base=m['context']['origin_ns'] if m['schema_version']=='stt-batch-v3' else a
                blocked.extend((base+c['start_sample']*62500,base+c['end_sample']*62500) for c in m['raw_windows'])
                goal=goals/f"{eid}.parquet"
                content=pin(goal,False,read=True)
                if content is not None:
                    from .voice_goals import _read_pinned_episode_goals
                    rows = _read_pinned_episode_goals(root, eid, content=content,
                                                     checksum=pins[goal.relative_to(root).as_posix()])
                    blocked.extend((g['start_ns'], g['end_ns']) for g in rows
                                   if g['speaker'] in ('assistant', 'self') and g['start_ns'] < g['end_ns'])
                if episode_metadata is not None:
                    episode_metadata[eid]=r['meta']
                if episode_context is not None:
                    episode_context[eid]=(r['meta'],a,m)
                if recorded_dialogue is not None:
                    dialogue_epoch=m['context']['session_epoch'] if m['schema_version']=='stt-batch-v3' else epoch
                    sentences=tuple((row['start'],row['end'],row['text']) for row in m['segments'])
                    recorded_dialogue[eid]=(r['meta'].get('split','unspecified'),a,dialogue_epoch,sentences)
                del m
            key = window_key(epoch, recs) if eligible else None
            if cached is not None and key == cached[0]:
                rows = cached[1]
            else:
                rows=plan_windows(coverage,blocked,epoch,seed,policy)
                if key is not None and window_updates is not None:
                    payload = json.dumps(rows, separators=(',', ':')).encode()
                    if len(payload) <= _MAX_WINDOW_RECEIPT_BYTES:
                        window_updates.append((epoch, key, payload, hashlib.sha256(key + payload).digest()))
            candidates.extend(dict(row,kind='speech_fill_candidate',status='pending',speaker='self') for row in rows)
    for rel,checksum in pins.items():
        path=root/rel
        if path.is_symlink() or (_sha(path) if path.is_file() else None)!=checksum:raise ValueError('source changed during planning')
    if context_receipts is not None:
        context_receipts.clear()
        context_receipts.update(verified)
    return dict(format=FORMAT,policy=asdict(policy),seed=seed,inventory=inventory,source_pins=[dict(path=k,sha256=v) for k,v in sorted(pins.items())],session_epochs=sorted(groups),candidates=candidates)

def _path(root):
    folder=root/'speech_fill'
    if folder.resolve()!=folder:raise ValueError('speech_fill must not redirect outside dataset')
    p=folder/'plan.json'
    if p.is_symlink():raise ValueError('regular speech-fill plan required')
    return p

def _read_context_receipts(path):
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=.1)) as db:
            return dict(db.execute('SELECT epoch, digest FROM context_receipts_v1'))
    except (OSError, sqlite3.Error):
        return {}


@contextmanager
def _window_receipt_reader(path):
    db = None
    try:
        if not path.is_symlink() and path.is_file():
            db = sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=.1)
    except (OSError, sqlite3.Error):
        pass
    try:
        yield db
    finally:
        if db is not None:
            db.close()


def _read_window_result(db, epoch):
    try:
        row = db.execute('SELECT key, payload, digest FROM window_receipts_v1 '
                         'WHERE epoch=? AND length(payload)<=?',
                         (epoch, _MAX_WINDOW_RECEIPT_BYTES)).fetchone()
        if row is not None:
            key, payload, digest = row
            if (isinstance(key, bytes) and isinstance(payload, bytes)
                    and hashlib.sha256(key + payload).digest() == digest):
                result = json.loads(payload)
                if isinstance(result, list):
                    return key, result
    except (OSError, sqlite3.Error, ValueError):
        pass
    return None


def _write_receipts(path, receipts=None, updates=(), *, active_epochs=None):
    if path.is_symlink() or (not path.is_file() and receipts is None and not updates):
        return
    try:
        with closing(sqlite3.connect(path, timeout=.1)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if receipts is not None:
                db.execute('CREATE TABLE IF NOT EXISTS context_receipts_v1 '
                           '(epoch TEXT PRIMARY KEY, digest BLOB NOT NULL)')
                current = dict(db.execute('SELECT epoch, digest FROM context_receipts_v1'))
                db.executemany('DELETE FROM context_receipts_v1 WHERE epoch=?',
                               ((epoch,) for epoch in current if epoch not in receipts))
                db.executemany('INSERT INTO context_receipts_v1 VALUES (?,?) '
                               'ON CONFLICT(epoch) DO UPDATE SET digest=excluded.digest',
                               ((epoch, digest) for epoch, digest in receipts.items() if current.get(epoch) != digest))
            if updates:
                db.execute('CREATE TABLE IF NOT EXISTS window_receipts_v1 '
                           '(epoch TEXT PRIMARY KEY, key BLOB, payload BLOB, digest BLOB)')
                db.executemany('INSERT OR REPLACE INTO window_receipts_v1 VALUES (?, ?, ?, ?)', updates)
            if active_epochs is not None and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='window_receipts_v1'").fetchone():
                active = set(active_epochs)
                with closing(db.execute('SELECT epoch FROM window_receipts_v1')) as rows:
                    stale = [(epoch,) for (epoch,) in rows if epoch not in active]
                if stale:
                    db.executemany('DELETE FROM window_receipts_v1 WHERE epoch=?', stale)
    except (OSError, sqlite3.Error):
        pass  # The plan is published independently and receipts can be rebuilt.


def build_speech_fill_plan(dataset_root,*,seed=0,policy=None,overwrite=False,dry_run=False):
    root=Path(dataset_root).resolve();p=_path(root)
    receipt_path = p.parent/'.context-evidence.sqlite3'
    if dry_run:
        return _derive(root,seed,policy or FillPolicy())
    previous = _read_context_receipts(receipt_path)
    receipts = previous.copy()
    updates = []
    with _window_receipt_reader(receipt_path) as db:
        doc=_derive(root,seed,policy or FillPolicy(),context_receipts=receipts,
                    window_db=db,window_updates=updates)
    if p.exists() and not overwrite:
        if json.loads(p.read_text('utf8'))!=doc:raise ValueError('speech-fill source/policy mismatch; use --overwrite')
    else:
        p.parent.mkdir(exist_ok=True)
        write_json_atomic(p, doc, indent=2)
    _write_receipts(receipt_path, receipts if receipts != previous else None, updates,
                    active_epochs=doc['session_epochs'])
    return doc

@lru_cache(maxsize=1)
def _training_plan_revision():
    dataset = Path(__file__).parent
    tools = dataset.parent/'tools'
    sources = (Path(__file__), *(dataset/name for name in (
        'speech_fill_windows.py', 'mic_source.py', 'voice_goals.py', 'episode_marker.py',
        'episode_sidecar.py', 'aligned_label_cache.py',
    )), *(tools/name for name in ('stt_batch.py', 'stt_context.py', 'stt_vad.py', 'stt_model_hash.py')),
        dataset.parent/'core'/'episode_id.py')
    stamp = hashlib.sha256(repr((sys.version_info[:3], version('pyarrow'))).encode())
    for source in sources:
        stamp.update(hashlib.sha256(source.read_bytes()).digest())
    return stamp.digest()


def _training_plan_matches(root, doc, plan_path, snapshot, *, source_pins=None, read_only=False):
    from ..tools.stt_model_hash import file_sha256_read_session

    with file_sha256_read_session(batch_writes=not read_only) as cached:
        def audio_digest(path):
            database = ('.mic-archive-hashes-v1.sqlite3' if path.parent.name == 'audio_sessions'
                        else '.episode-audio-hashes-v1.sqlite3')
            return cached(path, root, database_name=database, read_only=read_only)

        pins = doc['source_pins'] if source_pins is None else source_pins
        return (_speech_fill_sources_match(root, doc, pins, audio_digest=audio_digest)
                and _path(root) == plan_path and plan_path.read_bytes() == snapshot)


def read_speech_fill_plan(dataset_root, *, episode_metadata=None, episode_context=None,
                          recorded_dialogue=None, _training_cache=False):
    """Read the validated plan, optionally projecting metadata or dialogue rows."""
    root=Path(dataset_root).resolve();p=_path(root)
    if not p.exists():return None
    snapshot = p.read_bytes()
    doc=json.loads(snapshot.decode('utf8'));policy=doc.get('policy') if isinstance(doc,dict) else None
    if not isinstance(doc,dict) or doc.get('format')!=FORMAT or not isinstance(policy,dict) or set(policy)!={f.name for f in fields(FillPolicy)}:raise ValueError('invalid speech-fill plan')
    metadata={} if episode_metadata is not None else None
    context={} if episode_context is not None else None
    dialogue={} if recorded_dialogue is not None else None
    verification = None
    if _training_cache and metadata is None and context is None and dialogue is None:
        verification = p.parent/'.training-plan-verification.json'
        key = hashlib.sha256(_training_plan_revision() + snapshot).hexdigest()
        if not verification.is_symlink():
            try:
                with verification.open('rb') as stream:
                    hit = stream.read(67) == json.dumps(key).encode()
                if hit and _training_plan_matches(root, doc, p, snapshot):
                    return doc
            except (OSError, ValueError):
                pass  # Validate from source when a receipt or source check cannot be used.
    receipt_path = p.parent/'.context-evidence.sqlite3'
    receipts = _read_context_receipts(receipt_path)
    with _window_receipt_reader(receipt_path) as db:
        expected=_derive(root,doc.get('seed'),FillPolicy(**policy),
                         episode_metadata=metadata,episode_context=context,recorded_dialogue=dialogue,
                         context_receipts=receipts or None,window_db=db)
    if expected!=doc:raise ValueError('stale speech-fill source/annotation mismatch; rebuild plan')
    if verification is not None and not verification.is_symlink():
        try:
            write_json_atomic(verification, key)
        except OSError:
            pass  # Verification succeeded, including on a read-only dataset.
    for target,values in ((episode_metadata,metadata),(episode_context,context),(recorded_dialogue,dialogue)):
        if target is not None:
            target.update((eid,values[eid]) for eid,_ in doc['inventory'])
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
