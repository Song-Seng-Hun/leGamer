"""Temporal VAD confirmation and its audit boundary; no ML imports or I/O."""
import math

VAD_CONFIRMATION={'version':1,'confirm_threshold':.65,'min_stable_ms':96,'min_core_fraction':.25}

def confirm_spans(probs,spans,threshold):
    """Keep dense weak or short strong speech; review sparse unstable spans.

    Frame size512 at16kHz matches Silero. No amplitude/phrase/confidence-of-STT
    cutoff, trimming or time compaction. Uncertain source audio remains intact.
    """
    if any(type(p) not in (int,float) or not math.isfinite(p) or not 0<=p<=1 for p in probs):raise ValueError('invalid VAD probabilities')
    confirm_threshold = max(threshold, VAD_CONFIRMATION['confirm_threshold'])
    stable_samples = VAD_CONFIRMATION['min_stable_ms'] * 16
    min_core_fraction = VAD_CONFIRMATION['min_core_fraction']
    kept=[];review=[]
    for a,b in spans:
        i=a//512;j=(b+511)//512;run=best=core=0
        length = b - a
        required_core = length * min_core_fraction
        can_stop_early = length > 0 and j <= len(probs)
        for k in range(i,j):
            p=probs[k];overlap=max(0,min(b,k*512+512)-max(a,k*512))
            run=run+overlap if p>=confirm_threshold else 0;best=max(best,run)
            if p>=threshold:core+=overlap
            # Both criteria can only increase; review evidence still requires the full scan.
            if can_stop_early and (best >= stable_samples or core >= required_core):
                break
        fraction=core/length
        if best<stable_samples and fraction<min_core_fraction:
            review.append(dict(start_sample=a,end_sample=b,reason='sparse_unconfirmed_voice',stable_ms=best//16,core_fraction=fraction,peak_probability=max(probs[i:j],default=0.)))
        else:kept.append((a,b))
    return kept,review

def validate_reviews(rows,size,*,enabled=True):
    """Validate serialized/injected audits once before accepting their status."""
    keys={'start_sample','end_sample','reason','stable_ms','core_fraction','peak_probability'}
    if not isinstance(rows,list):raise ValueError('invalid VAD review list')
    if rows and not enabled:raise ValueError('VAD review present with confirmation disabled')
    stop=0
    for r in rows:
        if not isinstance(r,dict) or set(r)!=keys:raise ValueError('invalid VAD review fields')
        a,b=r['start_sample'],r['end_sample'];ms=r['stable_ms']
        if type(a) is not int or type(b) is not int or not stop<=a<b<=size or type(ms) is not int or not 0<=ms<VAD_CONFIRMATION['min_stable_ms']:raise ValueError('invalid VAD review bounds/evidence')
        if r['reason']!='sparse_unconfirmed_voice' or any(type(r[k]) not in (float,int) or not math.isfinite(r[k]) for k in ('core_fraction','peak_probability')) or not 0<=r['core_fraction']<VAD_CONFIRMATION['min_core_fraction'] or not 0<=r['peak_probability']<=1:raise ValueError('invalid VAD review evidence')
        stop=b
    return rows
