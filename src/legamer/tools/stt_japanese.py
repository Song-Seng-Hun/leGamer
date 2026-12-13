"""Short language probes and timed Japanese patches for offline Whisper."""
import math
import re

RATE=16000
LANGUAGE='ko-en-ja'
RECIPE_VERSION=2
_KANA=re.compile(r'[ぁ-ゖァ-ヺ]')


def transcribe_mixed(samples,model,decode):
    from faster_whisper.vad import VadOptions,get_speech_timestamps

    base=decode(samples,language=None,words=True)
    spans=get_speech_timestamps(samples,VadOptions(threshold=.38,min_speech_duration_ms=120,
        min_silence_duration_ms=180,speech_pad_ms=40))
    if not spans:return base
    # Place probe boundaries in short pauses, without cutting the audio decoded later.
    cuts=[int(spans[0]['start'])]
    last=int(spans[-1]['end'])
    for left,right in zip(spans,spans[1:]):
        point=(left['end']+right['start'])//2
        if point-cuts[-1]>=13600 and last-point>=13600:cuts.append(int(point))
    cuts.append(last)
    groups=[];run=[]
    for start,end in zip(cuts,cuts[1:]):
        for at in range(start,end,48000):
            stop=min(at+48000,end)
            _,_,probabilities=model.detect_language(audio=samples[at:stop],language_detection_segments=1)
            ja=dict(probabilities).get('ja',0.)
            if ja>=.25:run.append((at,stop,ja))
            elif run:groups.append(run);run=[]
    if run:groups.append(run)
    if not any(max(row[2] for row in group)>=.60 for group in groups):return base

    patches=[]
    for i,group in enumerate(groups):
        if max(row[2] for row in group)<.60:continue
        # A detector may select Japanese only after hearing its second phrase.
        a=max(0,group[0][0]-36000);b=min(len(samples),group[-1][1]+5120)
        if i:a=max(a,(groups[i-1][-1][1]+group[0][0])//2)
        if i+1<len(groups):b=min(b,(group[-1][1]+groups[i+1][0][0])//2)
        rows=decode(samples[a:b],language='ja',words=True)
        # Decode pre-roll for context, but only replace text supported by the
        # language probes. A forced-Japanese decode can emit kana for KO/EN.
        patches.extend(_japanese_regions(rows,a/RATE,b/RATE,
                                        group[0][0]/RATE,group[-1][1]/RATE))
    if not patches:return base

    result=[]
    for row in base:
        touching=[(a,b) for a,b,_ in patches if a<row['end'] and b>row['start']]
        if not touching:
            result.append(row);continue
        words=row.get('words')
        if not _valid_words(row,words):return base
        replaced=[any(a<=(word['start']+word['end'])/2<b for a,b in touching) for word in words]
        if not any(replaced):
            result.append(row);continue
        keep=[]
        for word,remove in zip(words,replaced):
            if remove:
                if keep:result.append(_fragment(row,keep));keep=[]
            else:keep.append(word)
        if keep:result.append(_fragment(row,keep))
    result.extend(row for _,_,rows in patches for row in rows)
    return sorted(result,key=lambda row:row['start'])


def _valid_words(row,words):
    return (bool(words) and ''.join(row['text'].split())==''.join(''.join(w['text'].split()) for w in words)
        and all(math.isfinite(w['start']) and math.isfinite(w['end']) and w['start']<=w['end'] for w in words))


def _fragment(row,words):
    return dict(row,start=words[0]['start'],end=words[-1]['end'],text=''.join(w['text'] for w in words).strip(),words=words)


def _japanese_regions(rows,start,end,replace_start,replace_end):
    regions=[]
    for row in rows:
        if not _KANA.search(row['text']):continue
        words=row.get('words')
        if not _valid_words(row,words):return []
        if any(not 0<=w['start']<=w['end']<=end-start+.001 for w in words):return []
        aligned=[]
        for word in words:
            at=start+word['start'];until=start+word['end']
            if replace_start<=(at+until)/2<replace_end:
                aligned.append(dict(word,start=max(replace_start,at),end=min(replace_end,until)))
        if aligned:
            fragment=_fragment(row,aligned)
            if _KANA.search(fragment['text']):
                regions.append((fragment['start'],fragment['end'],[fragment]))
    return regions
