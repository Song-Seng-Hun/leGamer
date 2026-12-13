"""Source-time integrity, not a vocabulary blacklist. No model/network/device."""
import json
import numpy as np
import pytest
from legamer.tools import stt_batch as mod
from test_stt_batch import episode

def test_large_overrun_review_and_small_rounding_clamp_without_blacklist():
    rows=[dict(start=0.,end=29.98,text='다음 영상에서 만나요.',confidence=.9,tags=[]),
          dict(start=-.02,end=1.26,text='감사합니다',confidence=.8,tags=[]),
          dict(start=.1,end=.4,text='멈춰',tags=[])]
    good,bad=mod.screen_stt_segments(rows,16000,36000)
    assert [r['text'] for r in good]==['감사합니다','멈춰']
    assert good[0]['start']==1. and good[0]['end']==2.25
    assert bad[0]['raw_segment']==rows[0] and rows[0]['end']==29.98
    assert bad[0]['reason']=='timestamp_out_of_input'

class VAD:
    def __call__(self,x,c):return [(0,len(x))]
    def close(self):pass
class STT:
    def __call__(self,x):return [dict(start=.0,end=.4,text='멈춰',tags=[]),dict(start=0.,end=29.98,text='다음 영상에서 만나요.',tags=[])]
    def close(self):pass

def test_real_pipeline_preserves_raw_quarantines_and_excludes_from_goals(tmp_path):
    from legamer.dataset.voice_goals import read_episode_goals
    episode(tmp_path,samples=np.ones(20000,dtype='<i2'))
    r=mod.run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT(),write_goals=True)
    m=json.loads((tmp_path/'audio/e.stt.json').read_text('utf8'))
    assert r[0]['status']=='needs_review' and m['status']=='needs_review'
    assert [s['text'] for s in m['segments']]==['멈춰']
    assert m['raw_windows'][0]['segments'][1]['end']==29.98
    assert m['review_segments'][0]['raw_segment']['text']=='다음 영상에서 만나요.'
    assert [s['goal_text'] for s in read_episode_goals(tmp_path,'e')]==['멈춰']
    def forbidden(*a):pytest.fail('cache reuse reran a speech model')
    cached=mod.run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)[0]
    assert cached['status']=='skipped_existing' and cached['review_count']==1

def test_legacy_clipped_cache_refuses_goal_export_without_source_timing(tmp_path):
    episode(tmp_path,samples=np.ones(20000,dtype='<i2'))
    mod.run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT())
    p=tmp_path/'audio/e.stt.json';m=json.loads(p.read_text('utf8'));m['schema_version']='stt-batch-v1'
    for k in ['timestamp_guard','raw_windows','review_segments','audio_samples']:m.pop(k,None)
    p.write_text(json.dumps(m),encoding='utf8');before=p.read_bytes()
    with pytest.raises(ValueError,match='overwrite'):mod.run_batch(tmp_path,write_goals=True)
    assert p.read_bytes()==before and not (tmp_path/'goals').exists()

def test_cache_rejects_accepted_text_that_disagrees_with_preserved_raw(tmp_path):
    episode(tmp_path,samples=np.ones(20000,dtype='<i2'))
    mod.run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT())
    p=tmp_path/'audio/e.stt.json';m=json.loads(p.read_text('utf8'));m['segments'][0]['text']='injected';p.write_text(json.dumps(m),encoding='utf8')
    with pytest.raises(ValueError,match='screening'):mod.run_batch(tmp_path,write_goals=True)
    assert not (tmp_path/'goals').exists()
