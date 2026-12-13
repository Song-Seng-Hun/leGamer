import numpy as np
from faster_whisper import vad

from legamer.tools.stt_japanese import transcribe_mixed


def test_japanese_patch_uses_preroll_but_does_not_replace_it(monkeypatch):
    monkeypatch.setattr(vad,'get_speech_timestamps',lambda *_:[
        dict(start=0,end=25000),dict(start=39000,end=63000),dict(start=65000,end=99000)])
    samples=np.arange(112000,dtype='f4')
    ja=iter((.01,.8,.65))

    class Model:
        def detect_language(self,**_):
            return 'ja',.8,[('ja',next(ja))]

    def row(parts):
        words=[dict(start=a,end=b,text=t,confidence=.8) for a,b,t in parts]
        return dict(start=words[0]['start'],end=words[-1]['end'],text=''.join(w['text'] for w in words),words=words,confidence=.8,tags=[])

    english=row([(0.9,1.2,' Five, not fifteen.')])
    korean_lead=row([(1.3,1.8,' 오른쪽 문은 열지 마.')])
    korean=row([(5.9,6.2,' 누르지 마.')])

    def decode(part,*,language,words):
        assert words
        if language is None:return [english,korean_lead,row([(2.1,2.8,' 미기니와'),(3.,4.,' 이까나이데')]),korean]
        assert language=='ja' and part[0]<32000
        offset=part[0]/16000
        return [row([(.9-offset,1.2-offset,'ファイブ。')]),
                row([(1.3-offset,1.8-offset,'開けて。'),(2.1-offset,2.8-offset,'右には行かないで。'),
                     (3.-offset,4.7-offset,'左のドアを開けて。')])]

    out=transcribe_mixed(samples,Model(),decode)
    assert out[0] is english and out[1] is korean_lead and out[-1] is korean
    assert out[2]['text']=='右には行かないで。左のドアを開けて。'
    assert abs(out[2]['words'][0]['start']-2.1)<1e-9


def test_low_confidence_japanese_does_not_trigger_patch(monkeypatch):
    monkeypatch.setattr(vad,'get_speech_timestamps',lambda *_:[dict(start=0,end=32000)])
    class Model:
        def detect_language(self,**_):return 'ko',.62,[('ko',.62),('ja',.38)]
    base=[]
    def decode(samples,*,language,words):
        assert language is None and words
        return base
    assert transcribe_mixed(np.zeros(32000,dtype='f4'),Model(),decode) is base
