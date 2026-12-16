"""Real batch/PCM/Parquet and fake word aligner; no model/device/network."""
from contextlib import closing
import json
import sqlite3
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
    def read(path, *, sample_range=None, **kwargs):
        pcm=original(path,sample_range=sample_range, **kwargs)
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


@pytest.mark.parametrize('indexed', [False, True])
def test_context_source_window_hit_skips_pcm_and_reroutes(tmp_path, monkeypatch, indexed):
    import sys
    from types import ModuleType, SimpleNamespace
    from legamer.tools import stt_batch, stt_decode_cache

    a = source(tmp_path, 'a', 0)
    b = source(tmp_path, 'b', 1_200_000_000)
    monkeypatch.setattr(stt_decode_cache, 'version', lambda package: 'test-version')
    monkeypatch.setattr(stt_batch, '_silero_cache_recipe', lambda cfg: {'test-vad': 1})
    monkeypatch.setattr(stt_batch, 'SileroVAD', VAD)
    reads, loads, decoded = [], [], []
    original = stt_batch.read_mic_audio

    if indexed:
        import hashlib
        sf = pytest.importorskip('soundfile')
        session = 'cafecafe' * 4
        folder = tmp_path/'audio_sessions'
        folder.mkdir()
        archive = folder/f'{session}.flac'
        sf.write(archive, np.full(35200, 1000, dtype=np.int16), 16000, subtype='PCM_16')
        checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
        for wav, first in ((a, 0), (b, 19200)):
            index = wav.with_suffix('.micref')
            index.write_text(json.dumps(dict(
                format='legamer-mic-v1', codec='flac-range', file=index.name,
                sample_rate=16000, audio_start_ns=first*62500, video_start_ns=first*62500, first_sample=first,
                frames=16000, archive_origin_ns=0, archive_episode_count=2,
                continuous_recording_id=session, archive_sha256=checksum,
            )), encoding='utf8')
            wav.unlink()
            wav.with_suffix('.json').unlink()

    def tracked_read(path, **kwargs):
        reads.append((path.name, kwargs.get('sample_range')))
        return original(path, **kwargs)

    class Model:
        model = SimpleNamespace(device='cpu', device_index=[0], compute_type='float32')

        def __init__(self, *args, **kwargs):
            loads.append(1)

        def transcribe(self, samples, **options):
            assert options['word_timestamps']
            decoded.append(samples.copy())
            second = (len(samples)-16000)/16000
            words = [SimpleNamespace(start=0., end=.4, word=' 왼쪽', probability=.99),
                     SimpleNamespace(start=second+.1, end=second+.4, word=' 오른쪽', probability=.99)]
            return [SimpleNamespace(start=0., end=second+.4, text=' 왼쪽 오른쪽',
                                    avg_logprob=-.15, words=words)], None

    monkeypatch.setattr(stt_batch, 'read_mic_audio', tracked_read)
    for name, attributes in (
        ('faster_whisper', {'WhisperModel': Model}),
        ('faster_whisper.utils', {'download_model': lambda *a, **k: pytest.fail('no downloads')}),
        ('ctranslate2', {}),
    ):
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    model = tmp_path/'model'
    model.mkdir()
    for filename in ('model.bin', 'config.json', 'tokenizer.json'):
        (model/filename).write_text(filename, encoding='utf8')
    cache = tmp_path/'raw'
    options = dict(model=str(model), device='cpu', overwrite=True, cache_dir=tmp_path/'models',
                   raw_whisper_cache=cache)
    outputs = [tmp_path/'audio'/f'{eid}.stt.json' for eid in ('a', 'b')]
    run_batch(tmp_path, **options)
    expected = [path.read_bytes() for path in outputs]
    assert len(reads) == 2 and len(loads) == len(decoded) == 1
    assert not decoded[0][16000:19200].any()
    assert [[row['text'] for row in json.loads(item)['segments']] for item in expected] == [['왼쪽'], ['오른쪽']]
    loads.clear()
    reads.clear()
    decoded.clear()
    run_batch(tmp_path, **options)
    assert (reads, loads, decoded) == ([], [], [])
    assert [path.read_bytes() for path in outputs] == expected

    database = cache/'raw-decoding-v1.sqlite3'
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE source_ranges SET checksum=x'00'")
    run_batch(tmp_path, **options)
    assert len(reads) == 2 and not loads and not decoded
    assert [path.read_bytes() for path in outputs] == expected
    with closing(sqlite3.connect(database)) as db:
        checksum, = db.execute('SELECT checksum FROM source_ranges').fetchone()
        assert len(checksum) == 32

    if indexed:
        with archive.open('ab') as stream:
            stream.write(b'damaged')
        with pytest.raises(ValueError, match='archive checksum mismatch'):
            run_batch(tmp_path, **options)
    else:
        clock = b.with_suffix('.json')
        metadata = json.loads(clock.read_bytes())
        metadata['audio_start_ns'] += 100_000_000
        clock.write_text(json.dumps(metadata), encoding='utf8')
        reads.clear()
        run_batch(tmp_path, **options)
        assert len(reads) == 2 and len(decoded) == 1
        manifest = json.loads(outputs[1].read_bytes())
        assert manifest['raw_windows'][0]['end_sample'] == 36800


@pytest.mark.parametrize('within_session_spool',[False,True])
def test_full_cache_no_model_or_decode_and_partial_cache_keeps_neighbor(tmp_path,monkeypatch,within_session_spool):
    from legamer.tools import stt_batch as mod, stt_context
    if within_session_spool:
        monkeypatch.setattr(mod,'_LONG_CONTEXT_SPOOL_SAMPLES',0)
    source(tmp_path,'a',0);source(tmp_path,'b',1_200_000_000);stt=STT()
    run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:stt)
    original=mod.read_mic_audio
    route = stt_context.route_context
    routed = []

    def track(calls, sources, screen, **kwargs):
        calls = tuple(calls)
        routed.extend((c['start_sample'],c['end_sample']) for c in calls)
        return route(calls,sources,screen,**kwargs)

    monkeypatch.setattr(stt_context,'route_context',track)
    def forbidden(*a):pytest.fail('full context cache loaded audio/model')
    monkeypatch.setattr(mod,'read_mic_audio',forbidden)
    from legamer.tools import stt_model_hash
    paths = [tmp_path/'audio'/f'{eid}.wav' for eid in ('a', 'b')]
    uses_ntfs = stt_model_hash._on_local_ntfs(paths[0].resolve())
    reads = []
    direct = stt_model_hash.file_sha256

    def traced(path):
        reads.append(path)
        return direct(path)

    monkeypatch.setattr(stt_model_hash,'file_sha256',traced)
    assert all(r['status']=='skipped_existing' for r in run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden))
    assert routed == [(0, 35200)]
    if uses_ntfs:
        import os
        import sqlite3

        assert reads == [path.resolve() for path in paths]
        reads.clear()
        db_uri = (tmp_path/'.episode-audio-hashes-v1.sqlite3').as_uri()+'?mode=ro'
        connect = sqlite3.connect
        opened = []

        def count_readers(path, *args, **kwargs):
            db = connect(path, *args, **kwargs)
            if path == db_uri:
                opened.append(db)
            return db

        with monkeypatch.context() as scope:
            scope.setattr(sqlite3, 'connect', count_readers)
            assert all(r['status']=='skipped_existing' for r in run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden))
            assert not reads and len(opened) == 1
            with pytest.raises(sqlite3.ProgrammingError, match='closed'):
                opened[0].execute('SELECT 1')

            path = paths[-1]
            original_pcm = path.read_bytes()
            stat = path.stat()
            try:
                path.write_bytes(bytes([original_pcm[0] ^ 1])+original_pcm[1:])
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                assert (path.stat().st_size, path.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
                with pytest.raises(ValueError, match='context STT cache/source/recipe mismatch'):
                    run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)
                assert reads == [path.resolve()] and len(opened) == 2
                with pytest.raises(sqlite3.ProgrammingError, match='closed'):
                    opened[1].execute('SELECT 1')
            finally:
                path.write_bytes(original_pcm)
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    routed.clear()
    monkeypatch.setattr(mod,'read_mic_audio',original)
    a=tmp_path/'audio/a.stt.json';before=a.read_bytes();(tmp_path/'audio/b.stt.json').unlink()
    second=STT();r=run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:second)
    assert routed == [(0, 35200)]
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

def test_context_overlap_index_respects_touching_edges_and_gaps():
    from legamer.tools.stt_context import _context_overlaps

    sources = [
        dict(eid='a', position=0, samples=10),
        dict(eid='empty', position=10, samples=0),
        dict(eid='b', position=10, samples=5),
        dict(eid='c', position=20, samples=4),
    ]
    bounds = [(0, 5), (5, 12), (12, 15), (15, 20), (20, 24)]
    by_episode, by_window = _context_overlaps(bounds, sources)
    assert {pair: [source['eid'] for source in touched] for pair, touched in by_window.items()} == {
        (0, 5): ['a'],
        (5, 12): ['a', 'empty', 'b'],  # Preserve provenance for an interior zero-frame clip.
        (12, 15): ['b'],
        (15, 20): [],
        (20, 24): ['c'],
    }
    assert by_episode == {
        'a': [(0, 5), (5, 12)], 'empty': [(5, 12)], 'b': [(5, 12), (12, 15)],
        'c': [(20, 24)],
    }


def test_speech_overlap_index_reuses_bounds_and_preserves_gap_review(monkeypatch):
    from legamer.tools import stt_context

    sources = [dict(eid='a', position=16000, samples=32000,
                    spans=[(0, 8000), (12000, 24000)])]
    screen = screen_stt_segments
    checks = {}
    original = stt_context._speech_bounds
    builds = []

    def count(item):
        builds.append(item['eid'])
        return original(item)

    monkeypatch.setattr(stt_context, '_speech_bounds', count)
    for start, end, text in ((.5, .75, '하지 마'), (.75, 1.2, '삼 시 방향')):
        row = dict(start=start, end=end, text=text, tags=[],
                   words=[dict(start=start, end=end, text=text)])
        call = dict(start_sample=16000, end_sample=48000, segments=[row])
        result = route_context([call], sources, screen, _speech_by_source=checks)['a']
        if start == .5:
            assert not result['segments']
            assert result['review_segments'][0]['reason'] == 'context_word_outside_speech'
        else:
            assert result['segments'][0]['text'] == text
            assert not result['review_segments']
    assert builds == ['a']

    for spans in ([(0, 8000), (12000, 24000)], [(12000, 24000), (0, 8000)]):
        source = dict(sources[0], spans=spans)
        bounds = original(source)
        a, b = 23000.25, 36000.75
        expected = sum(max(0., min(b, 16000+y) - max(a, 16000+x)) for x, y in spans)
        assert stt_context._speech_overlap(bounds, a, b) == expected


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
    run_batch(tmp_path, stt_factory=lambda *a: STT())  # Populate the receipt.
    p=tmp_path/'audio/a.stt.json';m=json.loads(p.read_text('utf8'))
    from legamer.tools import stt_context

    with pytest.MonkeyPatch.context() as patch:
        def no_route(*_args, **_kwargs):
            pytest.fail('verified context was routed again')
        patch.setattr(stt_context, 'route_context', no_route)
        assert all(row['status'] == 'skipped_existing'
                   for row in run_batch(tmp_path, stt_factory=lambda *a: STT()))
    with closing(sqlite3.connect(tmp_path/'audio/.stt-validation.sqlite3')) as db, db:
        db.execute('UPDATE validated_stt_v1 SET checksum=?', (b'corrupt',))
    routing = stt_context.route_context
    routed = []

    def count_routing(*args, **kwargs):
        routed.append(1)
        return routing(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stt_context, 'route_context', count_routing)
        assert all(row['status'] == 'skipped_existing'
                   for row in run_batch(tmp_path, stt_factory=lambda *a: STT()))
        assert routed
    if field=='accepted':m['segments'][0]['text']='injected'
    else:m['raw_windows'][0]['sources'][0]['audio_sha256']='wrong'
    p.write_text(json.dumps(m),encoding='utf8')
    def forbidden(*a):pytest.fail('invalid context cache reached models')
    with pytest.raises(ValueError,match='context'):run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)

def test_context_receipt_batch_commits_verified_groups_and_tail(tmp_path, monkeypatch):
    from legamer.tools import stt_batch, stt_context

    monkeypatch.setattr(stt_batch, '_STT_VALIDATION_WRITE_BATCH', 2)
    for number in range(3):
        epoch = f'group-{number}'
        source(tmp_path, f'{epoch}-a', 0, epoch=epoch)
        source(tmp_path, f'{epoch}-b', 1_200_000_000, epoch=epoch)
    options = dict(vad_factory=VAD, stt_factory=lambda *_: STT(), cache_dir=tmp_path/'models')
    run_batch(tmp_path, **options)
    manifests = sorted((tmp_path/'audio').glob('*.stt.json'))
    expected = [path.read_bytes() for path in manifests]
    connection = sqlite3.connect
    statements = []

    def track(path, *args, **kwargs):
        db = connection(path, *args, **kwargs)
        if str(path).endswith('.stt-validation.sqlite3'):
            db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, 'connect', track)
    assert all(row['status'] == 'skipped_existing' for row in run_batch(tmp_path, **options))
    assert statements.count('COMMIT') == 2

    def no_route(*args, **kwargs):
        pytest.fail('a verified group was routed again')

    monkeypatch.setattr(stt_context, 'route_context', no_route)
    assert all(row['status'] == 'skipped_existing' for row in run_batch(tmp_path, **options))
    assert statements.count('COMMIT') == 2
    assert [path.read_bytes() for path in manifests] == expected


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


@pytest.mark.parametrize('within_session_spool',[False,True])
def test_conflicting_cached_shared_calls_refused_before_models_or_writes(tmp_path,monkeypatch,within_session_spool):
    from legamer.tools import stt_context
    from legamer.tools import stt_batch as mod
    if within_session_spool:
        monkeypatch.setattr(mod,'_LONG_CONTEXT_SPOOL_SAMPLES',0)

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
    def forbidden(*a, **kwargs):pytest.fail('conflicting cache reached routing or model')
    monkeypatch.setattr(stt_context, 'route_context', forbidden)
    with pytest.raises(ValueError,match='conflicting cached context'):run_batch(tmp_path,vad_factory=forbidden,stt_factory=forbidden)
    assert all(p.read_bytes()==content for p,content in before.items())


@pytest.mark.parametrize('overlap',[False,True])
@pytest.mark.parametrize('within_session_spool',[False,True])
def test_context_spool_preserves_publication_order_and_validation_barrier(tmp_path,monkeypatch,overlap,within_session_spool):
    from legamer.dataset.voice_goals import read_episode_goals
    from legamer.tools import stt_batch as mod
    if within_session_spool:
        monkeypatch.setattr(mod,'_LONG_CONTEXT_SPOOL_SAMPLES',0)

    source(tmp_path,'a',0,epoch='one')
    source(tmp_path,'b',1_200_000_000,epoch='one')
    source(tmp_path,'c',0,epoch='two')
    source(tmp_path,'d',500_000_000 if overlap else 1_200_000_000,epoch='two')
    spools=[]
    open_spool=mod.SpooledTemporaryFile

    def track_spool(*args,**kwargs):
        spool=open_spool(*args,**kwargs)
        spools.append(spool)
        return spool

    monkeypatch.setattr(mod,'_CONTEXT_SPOOL_BYTES',1)
    monkeypatch.setattr(mod,'SpooledTemporaryFile',track_spool)
    order=['a','c','b','d']
    options=dict(episodes=order,write_goals=True,hold_ms=0)
    stt=STT()
    if overlap:
        with pytest.raises(ValueError,match='overlapping'):
            run_batch(tmp_path,**options,vad_factory=VAD,stt_factory=lambda *_:stt)
        assert len(stt.context)==1
        assert not list((tmp_path/'audio').glob('*.stt.json'))
        assert not list((tmp_path/'goals').glob('*.parquet'))
    else:
        writes=[]
        write=mod.write_json_atomic

        def track_write(path,value):
            writes.append(value['episode_id'])
            return write(path,value)

        monkeypatch.setattr(mod,'write_json_atomic',track_write)
        rows=run_batch(tmp_path,**options,vad_factory=VAD,stt_factory=lambda *_:stt)
        assert len(stt.context)==2 and not stt.single
        assert writes==order==[row['episode_id'] for row in rows]
        assert all(read_episode_goals(tmp_path,eid)[0]['goal_text']=='오른쪽' for eid in ('b','d'))
        before={p:p.read_bytes() for p in (tmp_path/'audio').glob('*.stt.json')}

        def forbidden(*args):
            pytest.fail('cache-only batch initialized a model')

        rows=run_batch(tmp_path,**options,vad_factory=forbidden,stt_factory=forbidden)
        assert [row['episode_id'] for row in rows]==order
        assert all(row['status']=='skipped_existing' for row in rows)
        assert all(p.read_bytes()==data for p,data in before.items())
        assert writes==order
    assert spools and all(spool.closed and spool._rolled for spool in spools)


@pytest.mark.parametrize('joined,suffix', [(False, '.wav'), (True, '.flac')])
def test_long_silero_reads_bounded_pcm_and_preserves_manifests(tmp_path, monkeypatch, joined, suffix):
    import hashlib
    import wave

    from legamer.tools import stt_batch as mod

    count = 5 * 512 + 19
    pcm = np.zeros(count, dtype='<i2')
    pcm[512:1800] = np.arange(1, 1289, dtype='<i2')
    pcm[-20:] = 42
    if joined:
        path = source(tmp_path, 'a', 0, samples=count)
        source(tmp_path, 'b', count * 62500, samples=768)
    else:
        path = episode(tmp_path, 'a', pcm)
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        stream.writeframes(pcm.tobytes())
    if suffix == '.flac':
        sf = pytest.importorskip('soundfile')
        sf.write(path.with_suffix(suffix), pcm, 16000, subtype='PCM_16')
        path.unlink()
        path = path.with_suffix(suffix)

    reads = []
    original = mod.read_mic_audio

    def read(path, **kwargs):
        reads.append((path.name, kwargs.get('sample_range')))
        return original(path, **kwargs)

    class FakeSilero:
        timestamps_from_probs = object()
        last_review_spans = []

        def __call__(self, samples, cfg):
            return [(512, min(1800, len(samples)))]

        def detect_blocks(self, blocks, size, cfg):
            blocks = list(blocks)
            assert size == count
            assert [len(block) for block in blocks] == [512] * 5 + [19]
            np.testing.assert_array_equal(np.concatenate(blocks), pcm.astype('f4') / 32768)
            return [(512, 1800)]

        def close(self):
            pass

    monkeypatch.setattr(mod, 'SileroVAD', FakeSilero)
    monkeypatch.setattr(mod, 'read_mic_audio', read)
    ids = ['a', 'b'] if joined else ['a']

    def digests():
        return [hashlib.sha256((tmp_path/f'audio/{eid}.stt.json').read_bytes()).hexdigest()
                for eid in ids]

    base = STT()
    kwargs = dict(episodes=ids, overwrite=True)
    run_batch(tmp_path, stt_factory=lambda *args: base, **kwargs)
    expected = digests()
    assert (path.name, None) in reads
    reads.clear()

    monkeypatch.setattr(mod, '_LONG_VAD_SAMPLES', 1024)
    monkeypatch.setattr(mod, '_VAD_BLOCK_SAMPLES', 512)
    candidate = STT()
    run_batch(tmp_path, stt_factory=lambda *args: candidate, **kwargs)
    assert digests() == expected
    assert (path.name, None) not in reads
    assert (path.name, (count - 19, count)) in reads
    expected_clips = base.context if joined else base.single
    actual_clips = candidate.context if joined else candidate.single
    assert len(actual_clips) == len(expected_clips) > 0
    for actual, previous in zip(actual_clips, expected_clips, strict=True):
        np.testing.assert_array_equal(actual, previous)


@pytest.mark.parametrize('joined', [False, True], ids=['standalone', 'context'])
def test_mixed_source_hit_preserves_word_timing_and_pins_detector(tmp_path, monkeypatch, joined):
    import importlib.metadata
    import sys
    from types import ModuleType, SimpleNamespace
    from legamer.tools import stt_batch, stt_context, stt_decode_cache

    if joined:
        source(tmp_path, 'a', 0)
        source(tmp_path, 'b', 1_200_000_000)
    else:
        import wave

        audio = source(tmp_path, 'a', 0, samples=35200)
        samples = np.full(35200, 1000, dtype='<i2')
        samples[16000:19200] = 0
        with wave.open(str(audio), 'wb') as output:
            output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            output.writeframes(samples.tobytes())
    source_reads = 2 if joined else 1
    main = tmp_path/'main-model'
    probe = tmp_path/'models/whisper-tiny-live'
    for model in (main, probe):
        model.mkdir(parents=True)
        for name in ('model.bin', 'config.json', 'tokenizer.json'):
            (model/name).write_text(name, encoding='utf8')

    reads, loads, decoded, scans = [], [], [], []
    original_read = stt_batch.read_mic_audio
    original_group = stt_context.process_context_group

    def read(*args, **kwargs):
        reads.append(args[0])
        return original_read(*args, **kwargs)

    def scan(audio, _):
        scans.append(len(audio))
        return [dict(start=0, end=16000), dict(start=19200, end=len(audio))]

    def eager_group(*args, **kwargs):
        kwargs['source_range_archives'] = None
        return original_group(*args, **kwargs)

    class Model:
        model = SimpleNamespace(device='cpu', device_index=[0], compute_type='float32', is_multilingual=True)

        def __init__(self, path, **kwargs):
            loads.append(path)
            self.probes = 0

        def detect_language(self, **kwargs):
            self.probes += 1
            return 'ja', .8, [('ja', .1 if self.probes == 1 else .9)]

        def transcribe(self, audio, **options):
            language = options['language']
            decoded.append(language)
            assert options['word_timestamps']
            parts = ([(.1, .35, ' Five, not fifteen.'), (.4, .8, ' 열지 마.'),
                      (1.3, 1.6, ' 미기니와'), (1.7, 2.0, ' 히다리')]
                     if language is None else
                     [(.1, .35, ' ファイブ。'), (1.3, 1.6, '右には行かないで。'),
                      (1.7, 2.0, '左のドアを開けて。')])
            words = [SimpleNamespace(start=a, end=b, word=t, probability=.99) for a, b, t in parts]
            return [SimpleNamespace(start=a, end=b, text=t, avg_logprob=-.15, words=[word])
                    for (a, b, t), word in zip(parts, words, strict=True)], None

    for name, attrs in (
        ('faster_whisper', {'WhisperModel': Model}),
        ('faster_whisper.utils', {'download_model': lambda *a, **k: pytest.fail('no downloads')}),
        ('faster_whisper.vad', {'get_speech_timestamps': scan, 'VadOptions': SimpleNamespace}),
        ('ctranslate2', {}),
    ):
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(importlib.metadata, 'version', lambda package: 'fixture')
    monkeypatch.setattr(stt_decode_cache, 'version', lambda package: 'fixture')
    monkeypatch.setattr(stt_batch, 'read_mic_audio', read)
    monkeypatch.setattr(stt_batch, '_silero_cache_recipe', lambda cfg: {'fixture-vad': 1})
    monkeypatch.setattr(stt_batch, 'SileroVAD', VAD)
    raw = tmp_path/'raw'
    options = dict(model=str(main), device='cpu', cache_dir=probe.parent, raw_whisper_cache=raw,
                   overwrite=True, language='ko-en-ja')
    outputs = [tmp_path/'audio'/f'{eid}.stt.json' for eid in (('a', 'b') if joined else ('a',))]

    def run():
        reads.clear()
        loads.clear()
        decoded.clear()
        scans.clear()
        run_batch(tmp_path, **options)
        return [path.read_bytes() for path in outputs]

    with monkeypatch.context() as scope:
        if joined:
            scope.setattr(stt_context, 'process_context_group', eager_group)
        else:
            scope.setattr(stt_batch.FasterWhisperSTT, 'transcribe_source',
                          lambda backend, read, *_: backend(read()))
        expected = run()
    assert decoded == [None, 'ja']
    spoken = [[row['text'] for row in json.loads(item)['segments']] for item in expected]
    phrases = [['Five, not fifteen.', '열지 마.'], ['右には行かないで。', '左のドアを開けて。']]
    assert spoken == (phrases if joined else [phrases[0] + phrases[1]])

    assert run() == expected
    assert len(reads) == source_reads and scans == [35200] and not decoded
    database = raw/'raw-decoding-v1.sqlite3'
    assert run() == expected
    assert not reads and not loads and not scans and not decoded

    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE source_ranges SET checksum=x'00'")
    assert run() == expected
    assert len(reads) == source_reads and not scans and not decoded
    with closing(sqlite3.connect(database)) as db:
        checksum, = db.execute('SELECT checksum FROM source_ranges').fetchone()
        assert len(checksum) == 32

    (probe/'model.bin').write_text('changed detector', encoding='utf8')
    changed = run()
    assert len(reads) == source_reads and scans == [35200] and not decoded
    assert [json.loads(item)['segments'] for item in changed] == [
        json.loads(item)['segments'] for item in expected
    ]
