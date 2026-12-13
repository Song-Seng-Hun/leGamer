"""Real batch/PCM/Parquet and fake word aligner; no model/device/network."""
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_stt_batch import episode
from legamer.tools.stt_batch import run_batch,screen_stt_segments
from legamer.tools.stt_context import route_context,context_windows

def source(root,eid,origin,epoch='session',samples=16000):
    p=episode(root,eid,np.full(samples,1000,dtype='<i2'))
    marker=root/'meta/episodes'/f'{eid}.parquet'
    pq.write_table(pa.Table.from_pylist([dict(episode_id=eid,finalized=True,meta_json=json.dumps(dict(start_ns=origin,session_epoch=epoch,task_type='window_capture')))]),marker)
    p.with_suffix('.json').write_text(json.dumps(dict(format='legamer-mic-v1',audio_start_ns=origin,video_start_ns=origin,sample_rate=16000,frames=samples)),encoding='utf8')
    return p
class VAD:
    def __call__(self,x,c):return [(0,len(x))]
    def close(self):pass
class STT:
    def __init__(self):self.context=[];self.single=[]
    def __call__(self,x):self.single.append(x.copy());return [dict(start=0.,end=len(x)/16000,text='멈춰',tags=[])]
    def transcribe_context(self,x):
        self.context.append(x.copy())
        return [dict(start=0.,end=len(x)/16000,text='왼쪽 오른쪽',tags=[],words=[dict(start=0.,end=.4,text='왼쪽',confidence=.9),dict(start=1.3,end=1.6,text=' 오른쪽',confidence=.9)])]
    def close(self):pass

def test_default_batch_joins_real_session_routes_words_and_goal_clocks(tmp_path):
    from legamer.dataset.voice_goals import read_episode_goals
    source(tmp_path,'a',1_000_000_000);source(tmp_path,'b',2_200_000_000)
    stt=STT();r=run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:stt,write_goals=True,hold_ms=0)
    assert len(stt.context)==1 and not stt.single and len(stt.context[0])==35200
    assert not stt.context[0][16000:19200].any()
    a=json.loads((tmp_path/'audio/a.stt.json').read_text('utf8'));b=json.loads((tmp_path/'audio/b.stt.json').read_text('utf8'))
    assert a['schema_version']==b['schema_version']=='stt-batch-v3'
    assert [s['text'] for s in a['segments']]==['왼쪽'] and [s['text'] for s in b['segments']]==['오른쪽']
    assert abs(b['segments'][0]['start']-.1)<1e-8
    assert read_episode_goals(tmp_path,'a')[0]['start_ns']==1_000_000_000
    assert read_episode_goals(tmp_path,'b')[0]['start_ns']==2_300_000_000
    assert all(x['status']=='ok' for x in r)

@pytest.mark.parametrize('budget,expected_reads', [(128000, 2), (64000, 3), (0, 4)])
def test_context_reuses_pristine_pcm_within_byte_budget(tmp_path,monkeypatch,budget,expected_reads):
    from legamer.tools import stt_batch as mod, stt_context

    source(tmp_path,'a',0)
    source(tmp_path,'b',1_200_000_000)
    reads=[]
    original=mod.read_mic_audio

    def read(path, *, sample_range=None):
        reads.append((path,sample_range))
        return original(path,sample_range=sample_range)

    class MutatingVAD(VAD):
        def __call__(self,x,c):
            x.fill(.75)
            return super().__call__(x,c)

    monkeypatch.setattr(stt_context,'_PCM_CACHE_BYTES',budget)
    monkeypatch.setattr(mod,'read_mic_audio',read)
    stt=STT()
    run_batch(tmp_path,vad_factory=MutatingVAD,stt_factory=lambda *a:stt)
    assert len(reads)==expected_reads
    assert sum(bounds is not None for _,bounds in reads)==expected_reads-2
    expected=np.r_[original(tmp_path/'audio/a.wav'),np.zeros(3200,dtype='f4'),
                   original(tmp_path/'audio/b.wav')]
    np.testing.assert_array_equal(stt.context[0],expected)


@pytest.mark.parametrize('suffix',['wav','flac'])
def test_context_reads_only_requested_pcm_for_oversized_source(tmp_path,monkeypatch,suffix):
    import wave
    from legamer.tools import stt_batch as mod, stt_context

    count=50000
    begin,end=17431,33641
    path=source(tmp_path,'a',0,samples=count)
    source(tmp_path,'b',10_000_000_000)
    raw=np.random.default_rng(42).integers(-32768,32768,size=count,dtype=np.int16)
    with wave.open(str(path),'rb') as wav:
        params=wav.getparams()
    if suffix=='wav':
        with wave.open(str(path),'wb') as wav:
            wav.setparams(params)
            wav.writeframes(raw.astype('<i2').tobytes())
    else:
        sf=pytest.importorskip('soundfile')
        sf.write(path.with_suffix('.flac'),raw,16000,subtype='PCM_16')
        path.unlink()  # This fixture models a completed WAV-to-FLAC conversion.

    reads=[]
    original=mod.read_mic_audio
    def read(path, *, sample_range=None):
        pcm=original(path,sample_range=sample_range)
        reads.append((path.stem,sample_range,len(pcm)))
        return pcm
    class SparseVAD(VAD):
        def __call__(self,x,c):
            return [(begin,end)] if len(x)==count else []

    monkeypatch.setattr(stt_context,'_PCM_CACHE_BYTES',128000)
    monkeypatch.setattr(mod,'read_mic_audio',read)
    stt=STT()
    run_batch(tmp_path,vad_factory=SparseVAD,stt_factory=lambda *a:stt)
    assert reads==[('a',None,count),('b',None,16000),('a',(begin,end),end-begin)]
    np.testing.assert_array_equal(stt.context[0],raw[begin:end].astype(np.float32)/32768.)


def test_full_cache_no_model_or_decode_and_partial_cache_keeps_neighbor(tmp_path,monkeypatch):
    from legamer.tools import stt_batch as mod
    source(tmp_path,'a',0);source(tmp_path,'b',1_200_000_000);stt=STT()
    run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:stt)
    original=mod.read_mic_audio
    def forbidden(*a):pytest.fail('full context cache loaded audio/model')
    monkeypatch.setattr(mod,'read_mic_audio',forbidden)
    assert all(r['status']=='skipped_existing' for r in run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden))
    monkeypatch.setattr(mod,'read_mic_audio',original)
    a=tmp_path/'audio/a.stt.json';before=a.read_bytes();(tmp_path/'audio/b.stt.json').unlink()
    second=STT();r=run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:second)
    assert not second.context and a.read_bytes()==before
    assert json.loads(a.read_text('utf8'))['raw_windows']==json.loads((tmp_path/'audio/b.stt.json').read_text('utf8'))['raw_windows']
    assert [x['status'] for x in r]==['skipped_existing','ok']

def test_neighbor_change_refuses_cache_before_model_or_output_write(tmp_path):
    source(tmp_path,'a',0);b=source(tmp_path,'b',1_200_000_000)
    run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT())
    before={p:p.read_bytes() for p in (tmp_path/'audio').glob('*.stt.json')};b.write_bytes(b.read_bytes()+b'changed')
    def forbidden(*a):pytest.fail('changed cohort reached model')
    with pytest.raises(ValueError,match='overwrite'):run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)
    assert all(p.read_bytes()==v for p,v in before.items())

@pytest.mark.parametrize('backend,epochs',[('faster-whisper',('one','two')),('sensevoice',('same','same'))])
def test_session_isolation_and_non_word_backend_keep_single_file_path(tmp_path,backend,epochs):
    source(tmp_path,'a',0,epoch=epochs[0]);source(tmp_path,'b',1_200_000_000,epoch=epochs[1]);stt=STT()
    run_batch(tmp_path,stt_backend=backend,vad_factory=VAD,stt_factory=lambda *a:stt)
    assert len(stt.single)==2 and not stt.context

def test_overlap_refused_and_large_gaps_do_not_allocate_full_session(tmp_path):
    source(tmp_path,'a',0);source(tmp_path,'b',500_000_000)
    def forbidden(*a):pytest.fail('overlap reached model')
    with pytest.raises(ValueError,match='overlapping'):run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)
    assert context_windows([(0,16000),(100000000,100016000)])==[(0,16000),(100000000,100016000)]
    assert context_windows([(0,600001)])==[(0,480000),(480000,600001)]

def test_boundary_word_owned_once_later_tie_and_raw_hallucination_held():
    sources=[dict(eid='a',position=0,samples=16000,spans=[(0,16000)]),dict(eid='b',position=16000,samples=16000,spans=[(0,16000)])]
    word=dict(start=.8,end=1.2,text='천천히',confidence=.9)
    rows=[dict(start=.8,end=1.2,text='천천히',words=[word],tags=[]),dict(start=0.,end=29.98,text='다음 영상에서 만나요.',tags=[])]
    r=route_context([dict(start_sample=0,end_sample=32000,segments=rows)],sources,screen_stt_segments)
    assert not r['a']['segments'] and [x['text'] for x in r['b']['segments']]==['천천히']
    assert r['b']['segments'][0]['start']==0 and abs(r['b']['segments'][0]['end']-.2)<1e-8
    assert all(x['review_segments'][0]['raw_segment']==rows[1] for x in r.values())

def test_missing_or_inconsistent_word_alignment_is_review_not_sentence_duplication():
    sources=[dict(eid='a',position=0,samples=16000,spans=[(0,16000)])]
    for words in [None,[dict(start=0.,end=.5,text='다른말')]]:
        row=dict(start=0.,end=.5,text='원래 문장',words=words,tags=[])
        r=route_context([dict(start_sample=0,end_sample=16000,segments=[row])],sources,screen_stt_segments)['a']
        assert not r['segments'] and r['review_segments'][0]['raw_segment']==row

@pytest.mark.parametrize('field',['accepted','provenance'])
def test_context_cache_tampering_refuses_before_models(tmp_path,field):
    source(tmp_path,'a',0);source(tmp_path,'b',1_200_000_000)
    run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT())
    p=tmp_path/'audio/a.stt.json';m=json.loads(p.read_text('utf8'))
    if field=='accepted':m['segments'][0]['text']='injected'
    else:m['raw_windows'][0]['sources'][0]['audio_sha256']='wrong'
    p.write_text(json.dumps(m),encoding='utf8')
    def forbidden(*a):pytest.fail('invalid context cache reached models')
    with pytest.raises(ValueError,match='context'):run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)

def test_silent_context_group_never_loads_speech_models(tmp_path):
    import wave
    for eid,t in [('a',0),('b',1_200_000_000)]:
        p=source(tmp_path,eid,t)
        with wave.open(str(p),'wb') as out:out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(b'\0\0'*16000)
    def forbidden(*a):pytest.fail('silent context loaded speech model')
    r=run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)
    assert all(x['status']=='silent' for x in r)
    assert all(x['status']=='skipped_existing' for x in run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden))

def test_unaligned_negation_holds_parent_instead_of_publishing_changed_meaning():
    sources=[dict(eid='a',position=0,samples=16000,spans=[(0,16000)])]
    row=dict(start=0.,end=.6,text='가지 마',tags=[],words=[dict(start=0.,end=.5,text='가지'),dict(start=.5,end=.5,text=' 마')])
    r=route_context([dict(start_sample=0,end_sample=16000,segments=[row])],sources,screen_stt_segments)['a']
    assert not r['segments'] and r['review_segments'][0]['raw_segment']==row

def test_production_whisper_context_requests_words_and_serializable_scalars():
    from types import SimpleNamespace
    from legamer.tools.stt_batch import FasterWhisperSTT
    seen={}
    def transcribe(samples,**kwargs):
        seen.update(kwargs)
        word=SimpleNamespace(start=np.float32(0),end=np.float32(.5),word='멈춰',probability=np.float32(.9))
        return iter([SimpleNamespace(start=np.float64(0),end=np.float64(.5),text='멈춰',avg_logprob=-.1,words=[word])]),None
    backend=FasterWhisperSTT.__new__(FasterWhisperSTT);backend.model=SimpleNamespace(transcribe=transcribe);backend.language='ko'
    rows=backend.transcribe_context(np.zeros(16000,dtype='f4'))
    assert seen['word_timestamps'] is True and seen['vad_filter'] is False and seen['condition_on_previous_text'] is False
    assert type(rows[0]['start']) is float and type(rows[0]['end']) is float
    assert screen_stt_segments(rows,0,16000)[0]
    assert type(rows[0]['words'][0]['confidence']) is float and json.loads(json.dumps(rows))==rows


def test_context_keeps_decimal_and_punctuation_in_parent_fragment():
    sources=[dict(eid='a',position=0,samples=16000,spans=[(0,16000)])]
    row=dict(start=0.,end=.9,text='0.05초, 기다려.',confidence=.8,tags=[],words=[dict(start=0.,end=.1,text='0'),dict(start=.1,end=.3,text='.05초,'),dict(start=.4,end=.9,text=' 기다려.')])
    value=route_context([dict(start_sample=0,end_sample=16000,segments=[row])],sources,screen_stt_segments)['a']
    assert [s['text'] for s in value['segments']]==['0.05초, 기다려.']
    assert value['segments'][0]['start']==0. and value['segments'][0]['end']==.9


def test_conflicting_cached_shared_calls_refused_before_models_or_writes(tmp_path):
    source(tmp_path,'a',0);source(tmp_path,'b',1_200_000_000)
    run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT())
    p=tmp_path/'audio/b.stt.json';m=json.loads(p.read_text('utf8'))
    # Each old per-episode manifest remains internally consistent, but these
    # shared call outputs came from different decodes and must not mix.
    m['raw_windows'][0]['segments'][0]['text']='왼쪽 다른쪽'
    m['raw_windows'][0]['segments'][0]['words'][1]['text']=' 다른쪽'
    m['segments'][0]['text']='다른쪽'
    p.write_text(json.dumps(m,ensure_ascii=False),encoding='utf8')
    before={p:p.read_bytes() for p in (tmp_path/'audio').glob('*.stt.json')}
    def forbidden(*a):pytest.fail('conflicting cache reached model')
    with pytest.raises(ValueError,match='conflicting cached context'):run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)
    assert all(p.read_bytes()==content for p,content in before.items())
