"""Temporal evidence and actual batch audits; no audio device/network."""
import json
import numpy as np
import pytest
from legamer.tools.stt_vad import confirm_spans,validate_reviews
from legamer.tools.stt_batch import run_batch,VADConfig
from test_stt_batch import episode

def test_sparse_bursts_review_but_dense_weak_and_short_strong_speech_survive():
    p=[.01]*32;p[10:12]=[.7,.7]
    kept,review=confirm_spans(p,[(0,16384)],.38)
    assert not kept and review[0]['reason']=='sparse_unconfirmed_voice'
    assert review[0]['stable_ms']==64 and review[0]['core_fraction']==.0625
    assert confirm_spans([.4]*32,[(0,16384)],.38)==([(0,16384)],[])
    p[12]=.9
    assert confirm_spans(p,[(0,16384)],.38)==([(0,16384)],[])
    assert confirm_spans([],[],.38)==([],[])

def test_fraction_uses_exact_intersections_and_boundary_is_kept():
    p=[.01,.4,.01,.01,.01]
    kept,review=confirm_spans(p,[(128,2176)],.38)
    assert kept==[(128,2176)] and not review  #512/2048==.25

def test_audit_validation_rejects_invalid_bounds_or_unjustified_hold():
    _,review=confirm_spans([.01]*32,[(0,16384)],.38)
    assert validate_reviews(review,16384)==review
    for change in [dict(end_sample=16385),dict(stable_ms=96),dict(core_fraction=.25),dict(peak_probability=float('nan'))]:
        with pytest.raises(ValueError,match='VAD review'):validate_reviews([dict(review[0],**change)],16384)

def test_uncertain_only_audio_is_review_not_silent_and_does_not_reach_stt(tmp_path):
    episode(tmp_path,'a',np.full(16000,1000,dtype='<i2'))
    _,review=confirm_spans([.01]*32,[(0,16000)],.38)
    class VAD:
        last_review_spans=review
        def __call__(self,x,c):return []
        def close(self):pass
    def forbidden(*a):pytest.fail('uncertain-only audio reached STT')
    r=run_batch(tmp_path,vad_factory=VAD,stt_factory=forbidden)
    m=json.loads((tmp_path/'audio/a.stt.json').read_text('utf8'))
    assert r[0]['status']=='needs_review' and r[0]['review_count']==1
    assert m['vad_review_spans']==review and not m['segments'] and not m['raw_windows']
    assert run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)[0]['status']=='skipped_existing'
    m['vad_review_spans'][0]['stable_ms']=96
    (tmp_path/'audio/a.stt.json').write_text(json.dumps(m),encoding='utf8')
    with pytest.raises(ValueError,match='VAD review'):run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)

def test_context_uncertain_audit_and_cache_goal_exclusion(tmp_path):
    from test_stt_context import source
    from legamer.dataset.voice_goals import read_episode_goals
    source(tmp_path,'a',0);source(tmp_path,'b',1_200_000_000)
    _,review=confirm_spans([.01]*32,[(0,16000)],.38)
    class VAD:
        last_review_spans=review
        def __call__(self,x,c):return []
        def close(self):pass
    def forbidden(*a):pytest.fail('uncertain context reached STT')
    result=run_batch(tmp_path,vad_factory=VAD,stt_factory=forbidden,write_goals=True)
    assert all(r['status']=='needs_review' and r['review_count']==1 for r in result)
    assert not read_episode_goals(tmp_path,'a') and not read_episode_goals(tmp_path,'b')
    assert all(r['status']=='skipped_existing' for r in run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden,write_goals=True))

def test_raw_mode_ignores_uncertainty_attribute_from_injected_backend(tmp_path):
    episode(tmp_path,'a',np.full(16000,1000,dtype='<i2'))
    class VAD:
        last_review_spans=[{'invalid':'ignored when confirmation explicitly disabled'}]
        def __call__(self,x,c):return []
        def close(self):pass
    r=run_batch(tmp_path,vad_factory=VAD,vad_config=VADConfig(confirm_core=False))
    assert r[0]['status']=='silent' and r[0]['review_count']==0


def test_partial_first_frame_is_not_counted_as_32ms_of_observed_audio():
    p=[.01]*20;p[:3]=[.7,.7,.7]
    kept,review=confirm_spans(p,[(511,10240)],.38)
    assert not kept and review[0]['stable_ms']==64


def test_disabled_policy_cannot_reuse_active_review_audit():
    _,review=confirm_spans([.01]*32,[(0,16000)],.38)
    with pytest.raises(ValueError,match='confirmation disabled'):validate_reviews(review,16000,enabled=False)
    assert validate_reviews([],16000,enabled=False)==[]


def test_context_bridge_retains_audio_but_unconfirmed_negation_holds_parent(tmp_path):
    from test_stt_context import source
    from legamer.dataset.voice_goals import read_episode_goals
    source(tmp_path,'a',0);source(tmp_path,'b',1_200_000_000)
    _,review=confirm_spans([.01]*32,[(4000,8000)],.38)
    class VAD:
        last_review_spans=review
        def __call__(self,x,c):return [(0,4000),(8000,12000)]
        def close(self):pass
    class STT:
        def transcribe_context(self,x):
            assert x[4800:6400].any() # contextual bridge is original audio
            return [dict(start=0.,end=.4,text='가지 마',words=[dict(start=0.,end=.2,text='가지'),dict(start=.3,end=.4,text=' 마')],tags=[])]
        def close(self):pass
    result=run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT(),write_goals=True)
    assert all(r['status']=='needs_review' for r in result)
    m=json.loads((tmp_path/'audio/a.stt.json').read_text('utf8'))
    assert not m['segments'] and m['review_segments'][0]['reason']=='context_word_outside_speech'
    assert m['review_segments'][0]['raw_segment']['text']=='가지 마'
    assert not read_episode_goals(tmp_path,'a') and not read_episode_goals(tmp_path,'b')


@pytest.mark.parametrize('calls',[0,2,4])
def test_silero_changed_frame_count_fails_before_using_evidence(calls):
    import torch
    from legamer.tools.stt_batch import SileroVAD
    class Model:
        def reset_states(self):pass
        def __call__(self,chunk,rate):return torch.tensor(.5)
    def timestamps(samples,model,**kwargs):
        model.reset_states()
        for _ in range(calls):model(torch.zeros(512),16000)
        return []
    vad=SileroVAD.__new__(SileroVAD);vad.model=Model();vad.timestamps=timestamps
    with pytest.raises(RuntimeError,match='VAD frame layout'):
        vad(np.zeros(1025,dtype='f4'),VADConfig()) # ceil(1025/512)==3


def test_silero_partial_final_frame_uses_ceiling_count():
    import torch
    from legamer.tools.stt_batch import SileroVAD
    class Model:
        def reset_states(self):pass
        def __call__(self,chunk,rate):return torch.tensor(.5)
    def timestamps(samples,model,**kwargs):
        model.reset_states()
        for _ in range(3):model(torch.zeros(512),16000)
        return []
    vad=SileroVAD.__new__(SileroVAD);vad.model=Model();vad.timestamps=timestamps
    assert vad(np.zeros(1025,dtype='f4'),VADConfig())==[]
    assert vad.last_review_spans==[]
