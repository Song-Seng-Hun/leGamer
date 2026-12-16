"""Bounded recorder-session context and word ownership; no import-time ML/I/O."""
from bisect import bisect_left, bisect_right
from itertools import islice, pairwise
import hashlib,json
from .stt_vad import validate_reviews
from .stt_decode_index import SOURCE_RANGE_READ_BATCH

CONTEXT_RULE={'version':1,'join_gap_ms':700,'max_window_ms':30000,'routing':'greatest_speech_overlap_later_tie'}
_PCM_CACHE_BYTES=8*1024*1024
_RECENT_CONTEXT_ROW_MAX_CHARS = 16 * 1024

def context_windows(anchors):
    merged=[]
    for a,b in sorted(anchors):
        if merged and a-merged[-1][1]<=11200:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    return [(at,min(b,at+480000)) for a,b in merged for at in range(a,b,480000)]

def _context_overlaps(bounds, sources):
    """Index overlaps between sorted, nonoverlapping windows and source clips."""
    windows_by_episode = {source['eid']: [] for source in sources}
    sources_by_window = {}
    source_ends = [source['position'] + source['samples'] for source in sources]
    first = 0
    for start, end in bounds:
        while first < len(sources) and source_ends[first] <= start:
            first += 1
        window = (start, end)
        touched = []
        index = first
        while index < len(sources) and sources[index]['position'] < end:
            source = sources[index]
            touched.append(source)
            windows_by_episode[source['eid']].append(window)
            index += 1
        sources_by_window[window] = touched
    return windows_by_episode, sources_by_window


def _speech_bounds(source):
    position = source['position']
    starts, ends = [], []
    for lo, hi in source['spans']:
        starts.append(position + lo)
        ends.append(position + hi)
    ordered = all(a <= b for a, b in pairwise(starts)) and all(a <= b for a, b in pairwise(ends))
    return starts, ends, ordered


def _speech_overlap(bounds, start, end):
    starts, ends, ordered = bounds
    if ordered:
        first = bisect_right(ends, start)
        stop = bisect_left(starts, end)
    else:
        # Direct callers may supply unsorted spans. Preserve their overlap sum.
        first, stop = 0, len(starts)
    return sum(max(0., min(end, ends[i]) - max(start, starts[i])) for i in range(first, stop))


def route_context(windows,sources,screen,*,_sources_by_window=None,_speech_by_source=None):
    """Screen parents and words first, then assign a word once by speech overlap."""
    result={s['eid']:{'segments':[],'review_segments':[]} for s in sources}
    if _speech_by_source is None:
        _speech_by_source = {}
    for call in windows:
        start,end=call['start_sample'],call['end_sample']
        if _sources_by_window is None:
            touched = [s for s in sources if s['position'] < end and s['position']+s['samples'] > start]
        else:
            touched = _sources_by_window[start, end]
        speech_sources = []
        for source in touched:
            source_key = id(source)
            bounds = _speech_by_source.get(source_key)
            if bounds is None:
                bounds = _speech_by_source[source_key] = _speech_bounds(source)
            if bounds[0]:
                speech_sources.append((source, bounds))
        indexed = len(speech_sources) > 1 and all(bounds[2] for _, bounds in speech_sources)
        if indexed:
            speech_starts = [bounds[0][0] for _, bounds in speech_sources]
            speech_ends = [bounds[1][-1] for _, bounds in speech_sources]
            # Direct callers can supply unordered or nested sources. Keep
            # their original scan and tie order when binary search cannot narrow it.
            indexed = (all(a <= b for a, b in pairwise(speech_starts))
                       and all(a <= b for a, b in pairwise(speech_ends)))
        def hold(reason,row):
            entry=dict(window_start_sample=start,window_end_sample=end,reason=reason,raw_segment=dict(row))
            for source in touched:result[source['eid']]['review_segments'].append(entry)
        for row in call['segments']:
            good,bad=screen([row],start,end)
            if bad:
                for source in touched:result[source['eid']]['review_segments'].extend(bad)
                continue
            if not good:continue
            words=row.get('words')
            if not isinstance(words,list) or not words:
                hold('context_word_alignment_missing',row);continue
            if any(not isinstance(w,dict) or not isinstance(w.get('text'),str) for w in words):raise ValueError('invalid context word alignment')
            if ''.join(row['text'].split())!=''.join(''.join(w['text'].split()) for w in words):
                hold('context_word_alignment_mismatch',row);continue
            pending=[];problems=[]
            for word in words:
                timed=dict(start=word['start'],end=word['end'],text=word['text'],confidence=word.get('confidence'),tags=row.get('tags',[]))
                aligned,rejected=screen([timed],start,end)
                if rejected:
                    problems.append('context_word_timestamp_out_of_input')
                    continue
                if not aligned:
                    if word['text'].strip():problems.append('context_word_unaligned')
                    continue
                value=aligned[0];a=value['start']*16000;b=value['end']*16000
                candidates=[]
                nearby = speech_sources
                if indexed:
                    first = bisect_right(speech_ends, a)
                    stop = bisect_left(speech_starts, b, lo=first)
                    nearby = speech_sources[first:stop]
                for source, bounds in nearby:
                    overlap = _speech_overlap(bounds, a, b)
                    if overlap>0:candidates.append((overlap,source['position'],source))
                if not candidates:problems.append('context_word_outside_speech');continue
                owner=max(candidates,key=lambda item:item[:2])[2]
                value=dict(value,start=max(0.,value['start']-owner['position']/16000),end=min(owner['samples']/16000,value['end']-owner['position']/16000))
                if value['start']<value['end']:pending.append((owner['eid'],dict(value,text=word['text'])))
            # Never drop just an unaligned negation and publish the other words.
            if problems:hold(problems[0],row)
            else:
                # Reassemble consecutive words of the same parent/owner. Joining
                # stripped word rows with spaces would turn 0.05 into 0 .05.
                fragments=[]
                for eid,value in pending:
                    if fragments and fragments[-1][0]==eid:
                        last=fragments[-1][1];last['text']+=value['text'];last['end']=max(last['end'],value['end'])
                    else:fragments.append((eid,dict(value,confidence=row.get('confidence'))))
                for eid,value in fragments:
                    value['text']=row['text'].strip() if len(fragments)==1 else value['text'].strip()
                    result[eid]['segments'].append(value)
    return result

def stage_context_row(spool, value):
    spool.seek(0, 2)
    offset = spool.tell()
    spool.write(json.dumps(value, ensure_ascii=False, allow_nan=False))
    spool.write('\n')
    return offset


def read_context_row(spool, offset, *, recent=None):
    if recent is not None and offset in recent:
        return recent[offset]
    spool.seek(offset)
    line = spool.readline()
    row = json.loads(line)
    if recent is not None:
        recent.clear()
        if len(line) <= _RECENT_CONTEXT_ROW_MAX_CHARS:
            recent[offset] = row
    return row


def process_context_group(sources,*,recipe,overwrite,screen,guard,read_audio=None,detect=None,get_stt=None,
                          _cache_source_digest=None,detect_long=None,_staged=None,vad_cache=None,
                          source_range_archives=None,reused_audio_digest=None,_validation_receipt=None):
    """Return per-episode manifests; caller owns publication and model lifetime.

    Keep at most one <=30s window, a working source clip and a bounded PCM
    cache. Omit decoding callbacks to verify a complete cache without inference.
    A cache-only caller supplying pinned digests must recheck those files before
    accepting the result. With a private batch spool, return manifest offsets
    instead of keeping the group's full results in memory.
    """
    import numpy as np
    from .stt_batch import _sha as sha, context_recipe_from_manifest, _mic_source_recipe
    from .stt_decode_cache import _file_state
    from ..dataset.mic_source import microphone_archive
    if _cache_source_digest is not None and (overwrite or read_audio is not None):
        raise ValueError('pinned source digests require cache-only STT verification')
    initial_sha = sha if _cache_source_digest is None else _cache_source_digest
    reuse_audio = (reused_audio_digest is not None and not overwrite
                   and all(source['out'].is_file() for source in sources))
    initial_audio_sha = reused_audio_digest if reuse_audio else initial_sha
    sources=sorted(sources,key=lambda source:(source['origin'],source['eid']))
    origin=sources[0]['origin'];previous=0;pins=[]
    for source in sources:
        position=((source['origin']-origin)*16000+500_000_000)//1_000_000_000
        if position<previous:raise ValueError('overlapping recorder audio clocks; context refused')
        source['position']=position;previous=position+source['samples']
        pin=dict(episode_id=source['eid'],audio_relpath='audio/'+source['audio'].name,audio_sha256=initial_audio_sha(source['audio']),clock_sha256=initial_sha(source['clock']),marker_sha256=initial_sha(source['marker']),start_sample=position,samples=source['samples'])
        source['pin']=pin;pins.append(pin)
    context=dict(CONTEXT_RULE,session_epoch=sources[0]['epoch'],cohort_sha256=hashlib.sha256(json.dumps(dict(sources=pins,recipe=recipe,rule=CONTEXT_RULE),sort_keys=True).encode()).hexdigest(),origin_ns=origin)
    def remember(value):
        return stage_context_row(_staged,value) if _staged is not None else value

    def recall(value, *, recent=None):
        return read_context_row(_staged, value, recent=recent) if _staged is not None else value

    proof = [] if (_validation_receipt is not None and not overwrite
                   and all(source['out'].is_file() for source in sources)) else None

    def verify_pins(audio_digest):
        for source in sources:
            if audio_digest(source['audio']) != source['pin']['audio_sha256']:
                raise ValueError('context source changed during transcription')
            for path,key in [(source['clock'],'clock_sha256'),(source['marker'],'marker_sha256')]:
                if sha(path)!=source['pin'][key]:raise ValueError('context source changed during transcription')

    cached={}
    pcm={}
    ranged_sources=set()
    new_vad_sources=[]
    pcm_bytes=0

    def read_pcm(source, sample_range=None):
        if sample_range is None:
            audio=read_audio(source['audio'])
            count=source['samples']
        else:
            audio=read_audio(source['audio'],sample_range=sample_range)
            count=sample_range[1]-sample_range[0]
        if len(audio)!=count:raise ValueError('recorded audio frame count mismatch')
        return audio

    def retain(key,audio):
        nonlocal pcm_bytes
        if audio.nbytes>_PCM_CACHE_BYTES-pcm_bytes:
            return False
        pcm[key]=audio
        pcm_bytes+=audio.nbytes
        return True

    for source in sources:
        out=source['out'];size=source['samples']
        if out.exists() and not overwrite:
            offset=source.get('manifest_offset') if _staged is not None else None
            if proof is not None:
                content = out.read_bytes()
                proof.append(hashlib.sha256(content).hexdigest())
                m = json.loads(content.decode('utf8'))
                del content
                offset = None
            elif offset is not None:
                m=recall(offset)
            else:
                m=source['manifest'] if 'manifest' in source else json.loads(out.read_text(encoding='utf8'))
            if not isinstance(m,dict) or m.get('schema_version')!='stt-batch-v3' or m.get('context')!=context or m.get('episode_id')!=source['eid'] or m.get('audio_sha256')!=source['pin']['audio_sha256'] or m.get('audio_relpath')!='audio/'+source['audio'].name or m.get('audio_samples')!=size or m.get('timestamp_guard')!=guard or context_recipe_from_manifest(m)!=recipe:
                raise ValueError('context STT cache/source/recipe mismatch; use --overwrite')
            spans=m.get('speech_sample_spans')
            if not isinstance(spans,list) or any(not isinstance(p,list) or len(p)!=2 or any(type(v) is not int for v in p) or not 0<=p[0]<p[1]<=size for p in spans) or any(a[1]>=b[0] for a,b in zip(spans,spans[1:])):raise ValueError('invalid cached context speech spans')
            source['spans']=spans;source['vad_review_spans']=validate_reviews(m.get('vad_review_spans'),size,enabled=recipe.get('vad_confirmation') is not None);cached[source['eid']]=remember(m) if offset is None else offset
            del m
        else:
            if read_audio is None:raise ValueError('complete cached STT evidence required')
            if vad_cache is not None:
                cached_vad = vad_cache.load(source['audio'], source['pin']['audio_sha256'], size)
                if cached_vad is not None:
                    _, source['spans'], source['vad_review_spans'] = cached_vad
                    continue
                new_vad_sources.append(source)
            ranged=detect_long(source['audio'], source['pin']['audio_sha256'], size) if detect_long is not None else None
            if ranged is not None:
                _,source['spans'],source['vad_review_spans']=ranged
                ranged_sources.add(source['eid'])
                continue
            x=read_pcm(source)
            key=(source['eid'],source['pin']['audio_sha256'])
            # An injected VAD may transform its input in place; the stitcher
            # needs the decoded source samples rather than that working buffer.
            source['spans'],source['vad_review_spans']=detect(
                x.copy() if retain(key,x) else x, source['audio'], source['pin']['audio_sha256'])
            del x
    reuse_proof = proof is not None and len(proof) == len(sources)
    if reuse_proof:
        scope = f"context:{context['session_epoch']}"
        evidence = (context, guard, proof)
        if _validation_receipt(scope, evidence):
            verify_pins(initial_audio_sha)
            return {eid: (manifest, True) for eid, manifest in cached.items()}
    anchors=[(s['position']+a,s['position']+b) for s in sources for a,b in s['spans']]
    bounds=context_windows(anchors)
    windows_by_episode, sources_by_window = _context_overlaps(bounds, sources)
    provenance = {window: [source['pin'] for source in touched]
                  for window, touched in sources_by_window.items()}
    # Validate provenance and all duplicate windows before routing or decoding.
    calls_by_window = {}
    cached_checks = {}
    check_fields = ('segments', 'review_segments', 'status', 'sample_rate', 'duration_ms', 'speech_spans')
    recent_raw = {}
    recent_routed = {}

    def recall_window(rows, pair, recent):
        shared = len(sources_by_window[pair]) > 1
        return recall(rows[pair], recent=recent if shared else None)

    for source in sources:
        if source['eid'] not in cached:continue
        m=recall(cached[source['eid']]);calls=m.get('raw_windows')
        source_bounds = windows_by_episode[source['eid']]
        if not isinstance(calls,list) or len(calls)!=len(source_bounds):raise ValueError('context cache window mismatch; use --overwrite')
        for call,(a,b) in zip(calls,source_bounds):
            if not isinstance(call,dict) or call.get('start_sample')!=a or call.get('end_sample')!=b or call.get('sources')!=provenance[a,b] or not isinstance(call.get('segments'),list):raise ValueError('context cache window provenance mismatch; use --overwrite')
            if (a,b) in calls_by_window:
                if call!=recall_window(calls_by_window,(a,b),recent_raw):raise ValueError('conflicting cached context window; use --overwrite')
            else:
                calls_by_window[a,b]=remember(call)
        if _staged is not None:
            cached_checks[source['eid']] = remember([m.get(field) for field in check_fields])
        del m,calls

    routed = {}
    speech_by_source = {}

    def route_window(pair, call):
        routed[pair] = remember(route_context((call,), sources_by_window[pair], screen,
                                              _sources_by_window=sources_by_window,
                                              _speech_by_source=speech_by_source))

    def episode_routing(eid):
        result = dict(segments=[], review_segments=[])
        for pair in windows_by_episode[eid]:
            fragments = recall_window(routed, pair, recent_routed)[eid]
            result['segments'].extend(fragments['segments'])
            result['review_segments'].extend(fragments['review_segments'])
        return result

    for pair in calls_by_window:
        route_window(pair, recall_window(calls_by_window, pair, recent_raw))
    for source in sources:
        eid = source['eid']
        if eid not in cached:
            continue
        stored = (recall(cached_checks[eid]) if _staged is not None
                  else [cached[eid].get(field) for field in check_fields])
        derived=episode_routing(eid)
        status='needs_review' if derived['review_segments'] or source['vad_review_spans'] else 'ok' if source['spans'] else 'silent'
        expected = [derived['segments'], derived['review_segments'], status, 16000,
                    (source['samples'] + 15) // 16,
                    [dict(start_ms=a//16, end_ms=(b+15)//16) for a,b in source['spans']]]
        if stored != expected:
            raise ValueError('cached context screening/routing mismatch; use --overwrite')
        del stored,expected,derived
    fresh = [s['eid'] for s in sources if s['eid'] not in cached]
    needed = sorted({pair for eid in fresh for pair in windows_by_episode[eid]})
    source_recipes = {}
    file_states = {}
    raw_links = []

    def source_window_key(a, b):
        parts = []
        for source in sources_by_window[a, b]:
            position = source['position']
            lo, hi = max(a, position), min(b, position + source['samples'])
            if hi <= lo:
                continue
            path = source['audio']
            if path not in source_recipes:
                file_states[path] = _file_state(path)
                if path.suffix == '.micref':
                    archive, *_ = microphone_archive(path, cache=source_range_archives)
                    file_states.setdefault(archive, _file_state(archive))
                source_recipes[path] = _mic_source_recipe(
                    path, source['pin']['audio_sha256'], source['samples'], source_range_archives,
                )
            source_recipe = source_recipes[path]
            if source_recipe is None:
                return None
            parts.append((source_recipe, lo-position, hi-position, lo-a))
        return 'context-float32-assembly-v1', np.__version__, b-a, parts

    def release_pcm(key):
        nonlocal pcm_bytes
        previous = pcm.pop(key, None)
        if previous is not None:
            pcm_bytes -= previous.nbytes

    def assemble_window(a, b):
        x=np.zeros(b-a,dtype='f4')
        for source in sources_by_window[a,b]:
            lo=max(a,source['position']);hi=min(b,source['position']+source['samples'])
            if lo>=hi:continue
            key=(source['eid'],source['pin']['audio_sha256'])
            source_end=source['position']+source['samples']
            audio=pcm.get(key)
            begin,end=lo-source['position'],hi-source['position']
            if (audio is None and source['eid'] not in ranged_sources and b<source_end
                    and source['samples']*x.itemsize<=_PCM_CACHE_BYTES-pcm_bytes):
                audio=read_pcm(source)
                retain(key,audio)
            if audio is None:
                x[lo-a:hi-a]=read_pcm(source,(begin,end))
                continue
            if b>=source_end:
                release_pcm(key)
            x[lo-a:hi-a]=audio[begin:end]
            del audio
        return x

    def windows_with_cache():
        windows = (pair for pair in needed if pair not in calls_by_window)
        if source_range_archives is None:
            for pair in windows:
                yield pair, None, None
            return
        while batch := tuple(islice(windows, SOURCE_RANGE_READ_BATCH)):
            keys = {pair: key for pair in batch if (key := source_window_key(*pair)) is not None}
            backend = get_stt() if keys else None
            cache = backend.raw_whisper_cache if backend is not None else None
            identity = cache.identity if cache is not None else None
            prefetched = backend.cached_context_sources(keys) if backend is not None else {}
            for pair in batch:
                rows = prefetched.pop(pair, None)
                # A previous miss may have loaded Whisper and rebound its compute identity.
                if rows is not None and cache.identity != identity:
                    rows = None
                yield pair, keys.get(pair), rows

    for (a, b), key, rows in windows_with_cache():
        if rows is None:
            if key is None:
                x = assemble_window(a, b)
                backend = get_stt()
                if not callable(getattr(backend, 'transcribe_context', None)):
                    raise RuntimeError('Whisper context backend requires word timestamps')
                rows = backend.transcribe_context(x)
                del x
            else:
                backend = get_stt()
                rows = backend.transcribe_context_source(lambda: assemble_window(a, b), key, raw_links)
        if key is not None:
            # A cache hit does not enter assemble_window, but these clips are
            # past their last usable window and can release retained PCM.
            for source in sources_by_window[a, b]:
                if b >= source['position'] + source['samples']:
                    release_pcm((source['eid'], source['pin']['audio_sha256']))
        if not isinstance(rows,list):raise ValueError('invalid context STT rows')
        call = dict(start_sample=a,end_sample=b,sources=provenance[a,b],segments=rows)
        calls_by_window[a,b] = remember(call)
        route_window((a,b), call)
        del rows,call
    result = {}
    for source in sources:
        eid=source['eid']
        if eid in cached:result[eid]=(cached[eid],True);continue
        spans=source['spans'];value=episode_routing(eid)
        m=dict(schema_version='stt-batch-v3',episode_id=eid,audio_relpath='audio/'+source['audio'].name,audio_sha256=source['pin']['audio_sha256'],audio_samples=source['samples'],duration_ms=(source['samples']+15)//16,sample_rate=16000,**recipe,vad_review_spans=source['vad_review_spans'],status='needs_review' if value['review_segments'] or source['vad_review_spans'] else 'ok' if spans else 'silent',speech_spans=[dict(start_ms=a//16,end_ms=(b+15)//16) for a,b in spans],speech_sample_spans=spans,context=context,timestamp_guard=dict(guard),raw_windows=[recall_window(calls_by_window,pair,recent_raw) for pair in windows_by_episode[eid]],**value)
        result[eid]=(remember(m),False)
        del m,value
    final_audio_sha = reused_audio_digest if reuse_audio and not fresh else sha
    verify_pins(final_audio_sha)
    if reuse_proof:
        _validation_receipt(scope, evidence, remember=True)
    if any(_file_state(path) != state for path, state in file_states.items()):
        raise ValueError('context audio changed during transcription')
    if raw_links:
        backend.raw_whisper_cache.publish_source_ranges(raw_links)
    for source in new_vad_sources:
        vad_cache.store(source['audio'], source['pin']['audio_sha256'], source['samples'],
                        source['spans'], source['vad_review_spans'])
    return result
