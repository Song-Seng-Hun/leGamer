from contextlib import closing
import sqlite3

import numpy as np
import pytest
from faster_whisper import vad

from legamer.tools.stt_japanese import JapaneseProbeCache, transcribe_mixed


def test_japanese_patch_uses_preroll_but_does_not_replace_it(monkeypatch, tmp_path):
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
    cache = JapaneseProbeCache(tmp_path/'probe.sqlite3', 'fixed-model')
    ja = iter((.01,.8,.65))
    assert transcribe_mixed(samples,Model(),decode,probe_cache=cache) == out
    ja = iter(())
    with cache.session():
        assert transcribe_mixed(samples,Model(),decode,probe_cache=cache) == out
    assert out[0] is english and out[1] is korean_lead and out[-1] is korean
    assert out[2]['text']=='右には行かないで。左のドアを開けて。'
    assert abs(out[2]['words'][0]['start']-2.1)<1e-9


def test_probe_window_reuse_preserves_offsets_and_detects_only_changed_pcm(tmp_path):
    path = tmp_path/'probe.sqlite3'
    first = JapaneseProbeCache(path, 'fixed-model')
    original = np.concatenate((np.full(16000, .2, dtype='f4'), np.full(16000, .8, dtype='f4')))
    recorded = []
    def detect(audio):
        recorded.append(audio.copy())
        return float(audio[0])

    expected = first.scores(original, [(0,16000),(16000,32000)], detect)
    assert len(recorded) == 2
    shifted = np.concatenate((np.zeros(500, dtype='f4'), original))
    shifted[500] = .1
    moved = [(500,16500),(16500,32500)]
    direct = [float(shifted[a]) for a, _ in moved]
    recorded.clear()
    second = JapaneseProbeCache(path, 'fixed-model')
    assert second.scores(shifted, moved, detect) == direct
    assert len(recorded) == 1 and direct[1] == expected[1]
    recorded.clear()
    assert second.scores(shifted, [(16500,32500),(500,16500),(16500,32500)], detect) == [direct[1],direct[0],direct[1]]
    assert not recorded
    assert JapaneseProbeCache(path, 'changed-model').scores(shifted, moved, detect) == direct
    assert len(recorded) == 2


def test_probe_read_session_batches_queries_and_sees_repairs(tmp_path, monkeypatch):
    path = tmp_path/'probe.sqlite3'
    cache = JapaneseProbeCache(path, 'fixed-model')
    samples = np.linspace(0., 1., 260, dtype='f4')
    windows = [(i, i+1) for i in range(len(samples))]
    expected = cache.scores(samples, windows, lambda audio: float(audio[0]))
    corrupt = cache._key(samples[-1:])
    connect = sqlite3.connect
    with closing(connect(path)) as db, db:
        db.execute("UPDATE japanese_scores SET checksum=x'00' WHERE key=?", (corrupt,))
    readers, queries, detected = [], [], []

    def trace(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if str(path).endswith('?mode=ro'):
            readers.append(db)
            db.set_trace_callback(queries.append)
        return db

    def detect(audio):
        detected.append(float(audio[0]))
        return detected[-1]

    monkeypatch.setattr(sqlite3, 'connect', trace)
    with cache.session():
        assert cache.scores(samples, windows, detect) == expected
        assert cache.scores(samples, windows[::-1], detect) == expected[::-1]
    assert detected == [expected[-1]]
    assert len(readers) == 1
    assert sum(query.startswith('SELECT key, score') for query in queries) == 4
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        readers[0].execute('SELECT 1')


def test_probe_session_publishes_bounded_groups_and_flushes_tail(tmp_path):
    from legamer.tools.stt_japanese import _WRITE_BATCH

    path = tmp_path / 'probe.sqlite3'
    cache = JapaneseProbeCache(path, 'fixed-model')
    samples = np.linspace(.1, .9, _WRITE_BATCH + 1, dtype='f4')
    tail = [(_WRITE_BATCH, _WRITE_BATCH + 1)]
    with cache.session():
        for index in range(_WRITE_BATCH):
            assert cache.scores(samples, [(index, index + 1)], lambda x: float(x[0])) == [samples[index]]
        assert cache.scores(samples, tail, lambda x: float(x[0])) == [samples[-1]]
        assert cache.scores(samples, tail, lambda _: pytest.fail('missed pending score')) == [samples[-1]]
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT COUNT(*) FROM japanese_scores').fetchone() == (_WRITE_BATCH,)

    windows = [(i, i + 1) for i in range(len(samples))]
    reopened = JapaneseProbeCache(path, 'fixed-model')
    assert reopened.scores(samples, windows, lambda _: pytest.fail('missing score on disk')) == samples.tolist()


def test_low_confidence_japanese_does_not_trigger_patch(monkeypatch):
    monkeypatch.setattr(vad,'get_speech_timestamps',lambda *_:[dict(start=0,end=32000)])
    class Model:
        def detect_language(self,**_):return 'ko',.62,[('ko',.62),('ja',.38)]
    base=[]
    def decode(samples,*,language,words):
        assert language is None and words
        return base
    assert transcribe_mixed(np.zeros(32000,dtype='f4'),Model(),decode) is base
