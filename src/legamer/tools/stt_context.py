"""Bounded recorder-session context and word ownership; no import-time ML/I/O."""
import hashlib,json
from .stt_vad import validate_reviews

CONTEXT_RULE={'version':1,'join_gap_ms':700,'max_window_ms':30000,'routing':'greatest_speech_overlap_later_tie'}
_PCM_CACHE_BYTES=8*1024*1024

def context_windows(anchors):
    merged=[]
    for a,b in sorted(anchors):
        if merged and a-merged[-1][1]<=11200:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    return [(at,min(b,at+480000)) for a,b in merged for at in range(a,b,480000)]

def route_context(windows,sources,screen):
    """Screen parents and words first, then assign a word once by speech overlap."""
    result={s['eid']:{'segments':[],'review_segments':[]} for s in sources}
    for call in windows:
        start,end=call['start_sample'],call['end_sample']
        touched=[s for s in sources if s['position']<end and s['position']+s['samples']>start]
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
                for source in touched:
                    overlap=sum(max(0.,min(b,source['position']+y)-max(a,source['position']+x)) for x,y in source['spans'])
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

def process_context_group(sources,*,recipe,overwrite,screen,guard,read_audio=None,detect=None,get_stt=None):
    """Return per-episode manifests; caller owns publication and model lifetime.

    Keep at most one <=30s window, a working source clip and a bounded PCM
    cache. Omit decoding callbacks to verify a complete cache without inference.
    """
    import numpy as np
    from .stt_batch import _sha as sha,context_recipe_from_manifest
    sources=sorted(sources,key=lambda source:(source['origin'],source['eid']))
    origin=sources[0]['origin'];previous=0;pins=[]
    for source in sources:
        position=((source['origin']-origin)*16000+500_000_000)//1_000_000_000
        if position<previous:raise ValueError('overlapping recorder audio clocks; context refused')
        source['position']=position;previous=position+source['samples']
        pin=dict(episode_id=source['eid'],audio_relpath='audio/'+source['audio'].name,audio_sha256=sha(source['audio']),clock_sha256=sha(source['clock']),marker_sha256=sha(source['marker']),start_sample=position,samples=source['samples'])
        source['pin']=pin;pins.append(pin)
    context=dict(CONTEXT_RULE,session_epoch=sources[0]['epoch'],cohort_sha256=hashlib.sha256(json.dumps(dict(sources=pins,recipe=recipe,rule=CONTEXT_RULE),sort_keys=True).encode()).hexdigest(),origin_ns=origin)
    cached={}
    pcm={}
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
            m = source['manifest'] if 'manifest' in source else json.loads(out.read_text(encoding='utf8'))
            if not isinstance(m,dict) or m.get('schema_version')!='stt-batch-v3' or m.get('context')!=context or m.get('episode_id')!=source['eid'] or m.get('audio_sha256')!=source['pin']['audio_sha256'] or m.get('audio_relpath')!='audio/'+source['audio'].name or m.get('audio_samples')!=size or m.get('timestamp_guard')!=guard or context_recipe_from_manifest(m)!=recipe:
                raise ValueError('context STT cache/source/recipe mismatch; use --overwrite')
            spans=m.get('speech_sample_spans')
            if not isinstance(spans,list) or any(not isinstance(p,list) or len(p)!=2 or any(type(v) is not int for v in p) or not 0<=p[0]<p[1]<=size for p in spans) or any(a[1]>=b[0] for a,b in zip(spans,spans[1:])):raise ValueError('invalid cached context speech spans')
            source['spans']=spans;source['vad_review_spans']=validate_reviews(m.get('vad_review_spans'),size,enabled=recipe.get('vad_confirmation') is not None);cached[source['eid']]=m
        else:
            if read_audio is None:raise ValueError('complete cached STT evidence required')
            x=read_pcm(source)
            key=(source['eid'],source['pin']['audio_sha256'])
            # An injected VAD may transform its input in place; the stitcher
            # needs the decoded source samples rather than that working buffer.
            source['spans'],source['vad_review_spans']=detect(x.copy() if retain(key,x) else x)
            del x
    anchors=[(s['position']+a,s['position']+b) for s in sources for a,b in s['spans']]
    bounds=context_windows(anchors)
    def relevant(source):return [(a,b) for a,b in bounds if a<source['position']+source['samples'] and b>source['position']]
    def provenance(a,b):return [s['pin'] for s in sources if s['position']<b and s['position']+s['samples']>a]
    # Validate complete cache provenance and routing before any model/write.
    shared_calls={}
    for source in sources:
        if source['eid'] not in cached:continue
        m=cached[source['eid']];calls=m.get('raw_windows')
        if not isinstance(calls,list) or len(calls)!=len(relevant(source)):raise ValueError('context cache window mismatch; use --overwrite')
        for call,(a,b) in zip(calls,relevant(source)):
            if not isinstance(call,dict) or call.get('start_sample')!=a or call.get('end_sample')!=b or call.get('sources')!=provenance(a,b) or not isinstance(call.get('segments'),list):raise ValueError('context cache window provenance mismatch; use --overwrite')
            if (a,b) in shared_calls and call!=shared_calls[a,b]:raise ValueError('conflicting cached context window; use --overwrite')
            shared_calls[a,b]=call
        derived=route_context(calls,sources,screen)[source['eid']]
        status='needs_review' if derived['review_segments'] or source['vad_review_spans'] else 'ok' if source['spans'] else 'silent'
        if m.get('segments')!=derived['segments'] or m.get('review_segments')!=derived['review_segments'] or m.get('status')!=status or m.get('sample_rate')!=16000 or m.get('duration_ms')!=(source['samples']+15)//16 or m.get('speech_spans')!=[dict(start_ms=a//16,end_ms=(b+15)//16) for a,b in source['spans']]:raise ValueError('cached context screening/routing mismatch; use --overwrite')
    fresh=[s for s in sources if s['eid'] not in cached];needed=sorted(set(pair for s in fresh for pair in relevant(s)));calls=[]
    for a,b in needed:
        if (a,b) in shared_calls:
            calls.append(shared_calls[a,b]);continue
        x=np.zeros(b-a,dtype='f4')
        for source in sources:
            lo=max(a,source['position']);hi=min(b,source['position']+source['samples'])
            if lo>=hi:continue
            key=(source['eid'],source['pin']['audio_sha256'])
            source_end=source['position']+source['samples']
            audio=pcm.get(key)
            begin,end=lo-source['position'],hi-source['position']
            if audio is None and b<source_end and source['samples']*x.itemsize<=_PCM_CACHE_BYTES-pcm_bytes:
                audio=read_pcm(source)
                retain(key,audio)
            if audio is None:
                x[lo-a:hi-a]=read_pcm(source,(begin,end))
                continue
            if b>=source_end:
                pcm_bytes-=pcm.pop(key).nbytes
            x[lo-a:hi-a]=audio[begin:end]
            del audio
        backend=get_stt()
        if not callable(getattr(backend,'transcribe_context',None)):raise RuntimeError('Whisper context backend requires word timestamps')
        rows=backend.transcribe_context(x)
        if not isinstance(rows,list):raise ValueError('invalid context STT rows')
        calls.append(dict(start_sample=a,end_sample=b,sources=provenance(a,b),segments=rows))
    derived=route_context(calls,sources,screen);result={}
    for source in sources:
        eid=source['eid']
        if eid in cached:result[eid]=(cached[eid],True);continue
        spans=source['spans'];value=derived[eid]
        m=dict(schema_version='stt-batch-v3',episode_id=eid,audio_relpath='audio/'+source['audio'].name,audio_sha256=source['pin']['audio_sha256'],audio_samples=source['samples'],duration_ms=(source['samples']+15)//16,sample_rate=16000,**recipe,vad_review_spans=source['vad_review_spans'],status='needs_review' if value['review_segments'] or source['vad_review_spans'] else 'ok' if spans else 'silent',speech_spans=[dict(start_ms=a//16,end_ms=(b+15)//16) for a,b in spans],speech_sample_spans=spans,context=context,timestamp_guard=dict(guard),raw_windows=[c for c in calls if c['start_sample']<source['position']+source['samples'] and c['end_sample']>source['position']],**value)
        result[eid]=(m,False)
    for source in sources:
        for path,key in [(source['audio'],'audio_sha256'),(source['clock'],'clock_sha256'),(source['marker'],'marker_sha256')]:
            if sha(path)!=source['pin'][key]:raise ValueError('context source changed during transcription')
    return result
