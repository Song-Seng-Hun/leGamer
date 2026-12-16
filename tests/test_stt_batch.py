"""Real PCM/Parquet paths with fake speech models; never network or GPU."""
from contextlib import closing
from pathlib import Path
import sqlite3
from types import SimpleNamespace,ModuleType
import builtins,json,os,subprocess,sys,wave
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from legamer.tools.stt_batch import run_batch,VADConfig,EnergyVAD,read_mic_wav,main,DEFAULT_CACHE

def episode(root,eid='e',samples=None,rate=16000):
    folder=root/'meta/episodes';folder.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pylist([dict(episode_id=eid,finalized=True,meta_json=json.dumps(dict(start_ns=1_000_000_000)))]),folder/f'{eid}.parquet')
    folder=root/'audio';folder.mkdir(exist_ok=True)
    with wave.open(str(folder/f'{eid}.wav'),'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate);f.writeframes((np.zeros(32000,dtype='<i2') if samples is None else samples).tobytes())
    (folder/f'{eid}.json').write_text(json.dumps(dict(format='legamer-mic-v1',video_start_ns=1_000_000_000,audio_start_ns=1_000_000_000)))
    return folder/f'{eid}.wav'

class VAD:
    def __init__(self):self.calls=0;self.closed=False
    def __call__(self,samples,cfg):self.calls+=1;return [(-20,8000),(16000,999999)]
    def close(self):self.closed=True
class STT:
    def __init__(self):self.clips=[];self.closed=False
    # Valid speech with small decoder rounding; large overruns are review cases.
    def __call__(self,samples):self.clips.append(samples.copy());return [dict(start=-.02,end=len(samples)/16000+.02,text=' 가자 ',confidence=.8,tags=['ko'])]
    def close(self):self.closed=True



def test_raw_decode_buffer_reuses_pending_rows_and_flushes_before_aliases(tmp_path, monkeypatch):
    from legamer.tools import stt_decode_index

    monkeypatch.setattr(stt_decode_index, '_MAX_PENDING_ROWS', 3)
    monkeypatch.setattr(stt_decode_index, '_MAX_PENDING_BYTES', 14)
    index = stt_decode_index.DecodeIndex(tmp_path)
    other_reader = stt_decode_index.DecodeIndex(tmp_path)
    key = bytes(range(32))
    other = bytes(reversed(range(32)))
    alias = b'a' * 32
    with index.session():
        assert index.store(key, b'["first"]')
        assert index.read(key=key) == ['first']
        assert other_reader.read(key=key) is None
        assert index.store(other, b'["next"]')
        assert other_reader.read(key=key) == ['first']  # The two payloads exceed the byte budget.
        assert other_reader.read(key=other) is None
        index.publish([(alias, other)])
        assert other_reader.read(alias=alias) == ['next']
        assert index.store(key, b'["tail"]')
        assert index.read(key=key) == ['tail']
        assert other_reader.read(key=key) == ['first']
    assert other_reader.read(key=key) == ['tail']
    assert index.pending_bytes == 0 and not index.pending


def test_raw_alias_prefetch_skips_only_invalid_and_oversized_rows(tmp_path, monkeypatch):
    from legamer.tools import stt_decode_index

    monkeypatch.setattr(stt_decode_index, '_MAX_PREFETCH_PAYLOAD_BYTES', 35)
    cache = stt_decode_index.DecodeIndex(tmp_path)
    keys = [bytes([i]) * 32 for i in range(4)]
    aliases = [bytes([i+4]) * 32 for i in range(4)]
    payloads = [b'["keep"]', b'not json', b'["damaged alias"]', json.dumps(['large'*10]).encode()]
    with cache.session():
        for key, payload in zip(keys, payloads, strict=True):
            cache.store(key, payload)
        cache.publish(list(zip(aliases, keys, strict=True)))
    with closing(sqlite3.connect(cache.path)) as db, db:
        db.execute("UPDATE source_ranges SET checksum=x'00' WHERE alias=?", (aliases[2],))
    assert cache.read_aliases([*aliases, aliases[0]]) == {aliases[0]: ['keep']}
    assert cache.read(alias=aliases[3]) == ['large'*10]


def test_silero_score_cache_resegments_across_settings_and_rejects_damage(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing
    from legamer.tools import stt_batch

    torch = pytest.importorskip('torch')
    silero = pytest.importorskip('silero_vad')
    if not hasattr(silero.utils_vad, 'get_speech_timestamps_from_probs'):
        pytest.skip('installed Silero has no probability reducer')
    calls = []
    revision = [1]

    class Model:
        def reset_states(self):
            self.position = 0

        def __call__(self, samples, rate):
            calls.append(rate)
            self.position += 1
            return torch.tensor(.8 if 5 <= self.position <= 24 else .2)

    monkeypatch.setattr(silero, 'load_silero_vad', Model)
    fingerprints = []

    def fingerprint(cfg):
        fingerprints.append(cfg)
        return {'revision': revision[0], 'config': stt_batch.asdict(cfg)}

    monkeypatch.setattr(stt_batch, '_silero_cache_recipe', fingerprint)
    ids = ('e', 'second')
    for eid in ids:
        episode(tmp_path, eid=eid, samples=np.full(32001, 1200, dtype='<i2'))

    def run(cache, cfg):
        fingerprints.clear()
        run_batch(tmp_path, episodes=ids, device='cpu', cache_dir=cache, overwrite=True,
                  vad_config=cfg, stt_factory=lambda *args: STT())
        assert fingerprints == [cfg]
        return [(tmp_path/'audio'/f'{eid}.stt.json').read_bytes() for eid in ids]

    first = VADConfig(speech_pad_ms=100)
    second = VADConfig(threshold=.52, speech_pad_ms=22, min_silence_ms=180, confirm_core=False)
    cache = tmp_path/'models'
    reference = run(tmp_path/'reference', second)
    calls.clear()
    opened, writers, statements = [], [], []
    connect = sqlite3.connect
    database = cache/'vad-frame-scores-v1.sqlite3'

    def track_connection(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if str(path).endswith('vad-frame-scores-v1.sqlite3?mode=ro'):
            opened.append(db)
        elif path == database:
            writers.append(db)
            db.set_trace_callback(statements.append)
        return db

    with monkeypatch.context() as scoped:
        scoped.setattr(sqlite3, 'connect', track_connection)
        cold = run(cache, first)
        assert len(calls) == 126
        assert statements.count('COMMIT') == len(ids)
        writer, = writers
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            writer.execute('SELECT 1')
        calls.clear()
        opened.clear()
        assert run(cache, first) == cold and not calls
        assert writers == [writer]
        reader, = opened
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            reader.execute('SELECT 1')
        opened.clear()
        assert run(cache, second) == reference and not calls
        assert len(writers) == 2

    with closing(sqlite3.connect(cache/'vad-frame-scores-v1.sqlite3')) as db, db:
        db.execute("UPDATE scores_v1 SET scores = zeroblob(length(scores))")
    third = VADConfig(threshold=.59, speech_pad_ms=160)
    run(cache, third)
    assert len(calls) == 126
    calls.clear()
    revision[0] += 1
    run(cache, second)
    assert len(calls) == 126
    calls.clear()
    episode(tmp_path, samples=np.full(32001, 1250, dtype='<i2'))
    run(cache, second)
    assert len(calls) == 63


def test_silero_disk_cache_reuses_exact_spans_across_stt_recipes(tmp_path, monkeypatch):
    from legamer.tools import stt_batch
    calls = []

    class BuiltinVad(VAD):
        def __call__(self, samples, config):
            calls.append(config.threshold)
            self.last_review_spans = [dict(
                start_sample=8000, end_sample=16000, reason='sparse_unconfirmed_voice',
                stable_ms=0, core_fraction=0., peak_probability=.2,
            )]
            return super().__call__(samples, config)

    monkeypatch.setattr(stt_batch, 'SileroVAD', BuiltinVad)
    monkeypatch.setattr(stt_batch, '_silero_cache_recipe', lambda cfg: {'threshold': cfg.threshold})
    episode(tmp_path, samples=np.full(32000, 1200, dtype='<i2'))
    manifests = []
    clips = []

    def transcribe(model, threshold=.38, language='ko'):
        backend = STT()
        run_batch(tmp_path, episodes=['e'], device='cpu', cache_dir=tmp_path/'models',
                  overwrite=True, model=model, language=language, vad_config=VADConfig(threshold=threshold),
                  stt_factory=lambda *args: backend)
        manifests.append(json.loads((tmp_path/'audio/e.stt.json').read_text('utf-8')))
        clips.append(backend.clips)

    transcribe('first')
    transcribe('second', language='en')
    assert calls == [.38]
    for field in ('speech_spans', 'vad_review_spans', 'raw_windows'):
        assert manifests[0][field] == manifests[1][field]
    assert len(clips[0]) == len(clips[1]) == 2
    for first, second in zip(*clips):
        np.testing.assert_array_equal(first, second)
    transcribe('new-threshold', .5)
    assert calls == [.38, .5]

    database = tmp_path/'models/vad-frame-scores-v1.sqlite3'
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE spans_v1 SET payload=x'00'")
    transcribe('corrupt-cache', .5)
    assert calls == [.38, .5, .5]

    from hashlib import sha256
    from legamer.tools.stt_vad_cache import _encoded

    with closing(sqlite3.connect(database)) as db, db:
        source, payload_bytes = db.execute('SELECT source, payload FROM spans_v1').fetchone()
        db.execute('DELETE FROM spans_v1')
    legacy_folder = tmp_path/'models/vad-spans-v1'
    legacy_folder.mkdir()
    payload = dict(json.loads(payload_bytes), recipe=sha256(_encoded({'threshold': .5})).hexdigest(),
                   audio_sha256=manifests[-1]['audio_sha256'])
    legacy = legacy_folder / (sha256(source.encode()).hexdigest() + '.json')
    legacy.write_text(json.dumps(dict(payload=payload, sha256=sha256(_encoded(payload)).hexdigest())),
                      encoding='utf-8')
    original = (tmp_path/'audio/e.stt.json').read_bytes()
    transcribe('corrupt-cache', .5)
    assert calls == [.38, .5, .5]
    assert (tmp_path/'audio/e.stt.json').read_bytes() == original
    legacy.unlink()
    transcribe('corrupt-cache', .5)
    assert calls == [.38, .5, .5]
    assert (tmp_path/'audio/e.stt.json').read_bytes() == original
    episode(tmp_path, samples=np.full(32000, 2400, dtype='<i2'))
    transcribe('changed-audio', .5)
    assert calls == [.38, .5, .5, .5]


@pytest.mark.parametrize('suffix', ['.wav', '.flac'])
def test_standalone_audio_digest_reuses_existing_manifest_and_detects_rewrite(tmp_path, monkeypatch, suffix):
    from legamer.tools import stt_batch, stt_model_hash

    pcm = np.full(32000, 1600, dtype='<i2')
    wav = episode(tmp_path, samples=pcm)
    audio = wav.with_suffix(suffix)
    if suffix == '.flac':
        soundfile = pytest.importorskip('soundfile')
        soundfile.write(audio, pcm, 16000, subtype='PCM_16')
        wav.unlink()
    options = dict(vad_factory=VAD, stt_factory=lambda *args: STT(), cache_dir=tmp_path/'models')
    run_batch(tmp_path, **options)
    manifest = tmp_path/'audio/e.stt.json'
    original = manifest.read_bytes()
    database = tmp_path/'.episode-audio-hashes-v1.sqlite3'
    assert not database.exists()

    reads = []
    direct = stt_model_hash.file_sha256
    uses_ntfs = stt_model_hash._on_local_ntfs(audio.resolve())

    def traced(path):
        if path == audio.resolve():
            reads.append(path)
        return direct(path)

    def forbidden(*args, **kwargs):
        pytest.fail('existing manifest must not decode or instantiate a model')

    monkeypatch.setattr(stt_model_hash, 'file_sha256', traced)
    with monkeypatch.context() as patch:
        patch.setattr(stt_batch, 'read_mic_audio', forbidden)
        existing = dict(options, vad_factory=forbidden, stt_factory=forbidden)
        for _ in range(2):
            assert run_batch(tmp_path, **existing)[0]['status'] == 'skipped_existing'
            assert manifest.read_bytes() == original
    assert len(reads) == (1 if uses_ntfs else 2)

    reads.clear()
    final_reads = []
    direct_sha = stt_batch._sha

    def trace_final(path):
        if path == audio:
            final_reads.append(path)
        return direct_sha(path)

    monkeypatch.setattr(stt_batch, '_sha', trace_final)
    assert run_batch(tmp_path, overwrite=True, **options)[0]['status'] == 'ok'
    assert final_reads == [audio] and len(reads) == (0 if uses_ntfs else 1)
    assert manifest.read_bytes() == original

    before = audio.stat()
    with audio.open('r+b') as handle:
        first = handle.read(1)
        handle.seek(0)
        handle.write(bytes([first[0] ^ 1]))
    os.utime(audio, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = audio.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    reads.clear()
    with pytest.raises(ValueError, match='existing STT manifest/audio mismatch'):
        run_batch(tmp_path, **options)
    assert reads == [audio.resolve()] and manifest.read_bytes() == original


def test_japanese_context_preset_cannot_reuse_legacy_stt_manifest(tmp_path):
    episode(tmp_path,samples=np.full(32000,2000,dtype='<i2'))
    run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *_:STT())
    def backend(*args):
        assert args[-1]=='ko-en-ja'
        return STT()
    with pytest.raises(ValueError,match='Japanese context mode mismatch'):
        run_batch(tmp_path,language='ko-en-ja',vad_factory=VAD,stt_factory=backend)
    run_batch(tmp_path,language='ko-en-ja',vad_factory=VAD,stt_factory=backend,overwrite=True)
    path=tmp_path/'audio/e.stt.json'
    manifest=json.loads(path.read_text(encoding='utf-8'))
    assert manifest['language']=='ko-en-ja'
    assert manifest.pop('japanese_context_version')==2
    path.write_text(json.dumps(manifest),encoding='utf-8')
    with pytest.raises(ValueError,match='Japanese context recipe mismatch'):
        run_batch(tmp_path,language='ko-en-ja',vad_factory=VAD,stt_factory=backend)

def test_file_hash_session_reuses_writers_and_closes_on_error(tmp_path, monkeypatch):
    from legamer.tools import stt_model_hash

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent digest writes require fixed Windows NTFS')
    media = []
    for i in range(3):
        path = tmp_path/f'{i}.mp4'
        path.write_bytes(bytes([i])*1024)
        media.append(path)
    expected = [stt_model_hash.file_sha256(path) for path in media]
    connect = sqlite3.connect
    writers = []
    cache = tmp_path/'cache'
    main = 'main.sqlite3'

    def track(database, *args, **kwargs):
        connection = connect(database, *args, **kwargs)
        if isinstance(database, Path):
            writers.append((database.name, connection))
        return connection

    monkeypatch.setattr(sqlite3, 'connect', track)
    with pytest.raises(RuntimeError, match='interrupt batch'):
        with stt_model_hash.file_sha256_read_session() as cached:
            assert cached(media[0], cache, database_name='readonly.sqlite3', read_only=True) == expected[0]
            assert not writers and not cache.exists()
            for name in [main, *(f'other-{i}.sqlite3' for i in range(8))]:
                for path, sha in zip(media, expected, strict=True):
                    assert cached(path, cache, database_name=name) == sha
                    with closing(connect(cache/name)) as reader:
                        assert reader.execute('SELECT sha FROM weight_hashes_v1 WHERE path=?',
                                              (str(path),)).fetchone() == (sha,)
            assert [name for name, _ in writers].count(main) == 1
            assert len(writers) == 8 + len(media)
            with pytest.raises(sqlite3.ProgrammingError, match='closed'):
                writers[-1][1].execute('SELECT 1')
            raise RuntimeError('interrupt batch')
    for _, db in writers:
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            db.execute('SELECT 1')

    assert cached(media[0], cache, database_name='escaped.sqlite3') == expected[0]
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        writers[-1][1].execute('SELECT 1')


def test_batched_file_hash_hits_validated_pending_rows_and_drains_tail(tmp_path, monkeypatch):
    from legamer.tools import stt_model_hash as hashes

    if not hashes._on_local_ntfs(tmp_path):
        pytest.skip('persistent digest writes require fixed Windows NTFS')
    monkeypatch.setattr(hashes, '_HASH_WRITE_BATCH', 2)
    paths = [tmp_path/f'{i}.mp4' for i in range(3)]
    for i, path in enumerate(paths):
        path.write_bytes(bytes([i])*1024)
    direct = hashes.file_sha256
    checksums = [direct(path) for path in paths]
    full_reads = []

    def traced(path):
        full_reads.append(path)
        return direct(path)

    monkeypatch.setattr(hashes, 'file_sha256', traced)
    database = tmp_path/'digests.sqlite3'
    with pytest.raises(RuntimeError, match='stop session'):
        with hashes.cached_file_sha256_session(
            tmp_path, database_name=database.name, batch_writes=True
        ) as cached:
            assert cached(paths[0]) == cached(paths[0]) == checksums[0]
            assert full_reads == [paths[0]]
            old = paths[0].stat()
            paths[0].write_bytes(b'X'*1024)
            os.utime(paths[0], ns=(old.st_atime_ns, old.st_mtime_ns))
            checksums[0] = direct(paths[0])
            assert cached(paths[0]) == checksums[0]
            assert cached(paths[1]) == checksums[1]
            assert cached(paths[2]) == checksums[2]
            with closing(sqlite3.connect(database)) as db:
                assert db.execute('SELECT sha FROM weight_hashes_v1 ORDER BY path').fetchall() == [
                    (value,) for value in checksums[:2]
                ]
            raise RuntimeError('stop session')
    with closing(sqlite3.connect(database)) as db:
        assert db.execute('SELECT sha FROM weight_hashes_v1 ORDER BY path').fetchall() == [
            (value,) for value in checksums
        ]
    assert full_reads == [paths[0], *paths]


def test_mixed_language_batch_binds_tiny_to_probes_and_cache(tmp_path,monkeypatch):
    import os
    from legamer.tools import stt_model_hash

    episode(tmp_path,samples=np.full(32000,2000,dtype='<i2'))
    cache=tmp_path/'models'
    turbo=cache/'large-v3-turbo'
    tiny=cache/'whisper-tiny-live'
    for root in (turbo,tiny):
        root.mkdir(parents=True)
        for name in ('model.bin','config.json','tokenizer.json'):
            (root/name).write_text(root.name+name)
    calls=[]

    class Model:
        model=SimpleNamespace(is_multilingual=True, device='cpu', device_index=[0], compute_type='float32')

        def __init__(self,path,**opts):
            self.path=Path(path)
            calls.append(('load',self.path.name,opts['device']))

        def detect_language(self,**kwargs):
            calls.append(('detect',self.path.name))
            return 'ko',1.,[('ko',1.)]

        def transcribe(self,samples,**kwargs):
            calls.append(('transcribe',self.path.name))
            return [],None

    fake=ModuleType('faster_whisper')
    fake.WhisperModel=Model
    utils=ModuleType('faster_whisper.utils')
    utils.download_model=lambda *a,**k:pytest.fail('local checkpoints must not download')
    vad=ModuleType('faster_whisper.vad')
    vad.VadOptions=lambda **kw:kw
    vad.get_speech_timestamps=lambda samples,*a:[dict(start=0,end=len(samples))]
    monkeypatch.setitem(sys.modules,'faster_whisper',fake)
    monkeypatch.setitem(sys.modules,'faster_whisper.utils',utils)
    monkeypatch.setitem(sys.modules,'faster_whisper.vad',vad)
    monkeypatch.setitem(sys.modules,'ctranslate2',ModuleType('ctranslate2'))
    options=dict(model=str(turbo),cache_dir=cache,language='ko-en-ja',device='cpu',vad_factory=VAD)
    weight = tiny/'model.bin'
    ntfs = stt_model_hash._on_local_ntfs(weight.resolve())
    hashed = []
    original_hash = stt_model_hash.file_sha256

    def trace_hash(path):
        if path == weight.resolve():
            hashed.append(path)
        return original_hash(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', trace_hash)
    run_batch(tmp_path,**options)
    assert len(hashed) == 1
    assert [call for call in calls if call[0]=='detect']==[('detect',tiny.name)]*2
    assert [call for call in calls if call[0]=='transcribe']==[('transcribe',turbo.name)]*2
    manifest=json.loads((tmp_path/'audio/e.stt.json').read_text(encoding='utf8'))
    assert manifest['japanese_context_version']==3
    assert manifest['japanese_probe_sha256'] == {p.name: original_hash(p) for p in tiny.iterdir()}
    calls.clear()
    run_batch(tmp_path,**options)
    assert len(hashed) == (1 if ntfs else 2)
    assert calls==[]
    out = tmp_path/'audio/e.stt.json'
    run_batch(tmp_path, overwrite=True, **options)
    assert not any(call[0]=='detect' for call in calls)
    assert [call for call in calls if call[0]=='transcribe']==[('transcribe',turbo.name)]*2
    assert json.loads(out.read_text(encoding='utf8')) == manifest

    raw = tmp_path/'raw-whisper'
    calls.clear()
    run_batch(tmp_path, overwrite=True, raw_whisper_cache=raw, **options)
    assert [call for call in calls if call[0]=='load']==[('load',turbo.name,'cpu')]
    calls.clear()
    run_batch(tmp_path, overwrite=True, raw_whisper_cache=raw, **options)
    assert calls==[] and json.loads(out.read_text(encoding='utf8')) == manifest

    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(cache/'japanese-probe-v2.sqlite3')) as db, db:
        key, = db.execute('SELECT key FROM japanese_scores ORDER BY rowid LIMIT 1').fetchone()
        db.execute('DELETE FROM japanese_scores WHERE key=?', (key,))
    run_batch(tmp_path, overwrite=True, raw_whisper_cache=raw, **options)
    assert calls==[('load',tiny.name,'cpu'),('detect',tiny.name)]
    assert json.loads(out.read_text(encoding='utf8')) == manifest
    with closing(sqlite3.connect(cache/'japanese-probe-v2.sqlite3')) as db, db:
        db.execute('UPDATE japanese_scores SET score=? WHERE key=?', (b'corrupt', key))
    calls.clear()
    run_batch(tmp_path, overwrite=True, **options)
    assert [call for call in calls if call[0]=='detect']==[('detect',tiny.name)]
    assert json.loads(out.read_text(encoding='utf8')) == manifest

    calls.clear()
    hashed.clear()
    before = weight.stat()
    weight.write_bytes(b'x' * before.st_size)
    os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = weight.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    with pytest.raises(ValueError,match='Japanese context recipe mismatch'):
        run_batch(tmp_path,**options)
    assert len(hashed) == 1
    assert calls==[]
    run_batch(tmp_path, overwrite=True, **options)
    assert [call for call in calls if call[0]=='detect']==[('detect',tiny.name)]*2

    calls.clear()
    pcm = np.full(32000,2000,dtype='<i2')
    pcm[20000:] = 2001
    episode(tmp_path,samples=pcm)
    run_batch(tmp_path, overwrite=True, **options)
    assert [call for call in calls if call[0]=='detect']==[('detect',tiny.name)]

    saved = out.read_bytes()
    def replace_probe_during_decode(self, samples, **kwargs):
        before = weight.stat()
        weight.write_bytes(b'z' * before.st_size)
        os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
        return [], None

    monkeypatch.setattr(Model, 'transcribe', replace_probe_during_decode)
    with pytest.raises(ValueError, match='STT model changed during batch'):
        run_batch(tmp_path, overwrite=True, **options)
    assert out.read_bytes() == saved


def test_whisper_raw_cache_reprocesses_with_exact_rows_and_invalidation(tmp_path, monkeypatch):
    original = np.full(32000, 2000, dtype='<i2')
    episode(tmp_path, samples=original)
    model = tmp_path/'model'
    model.mkdir()
    for name in ('model.bin', 'config.json', 'tokenizer.json'):
        (model/name).write_text(name)
    private = tmp_path/'private'
    calls = []
    loads = []

    class Model:
        model = SimpleNamespace(device='cpu', device_index=[0], compute_type='float32')

        def __init__(self, *args, **kwargs):
            loads.append('decoder')

        def transcribe(self, samples, **options):
            calls.append((samples.tobytes(), options))
            return [SimpleNamespace(start=0., end=len(samples)/16000, text=' 아직 누르지 마',
                                    avg_logprob=-.2, words=[])], None

    fake = ModuleType('faster_whisper')
    fake.WhisperModel = Model
    utils = ModuleType('faster_whisper.utils')
    utils.download_model = lambda *a,**k: pytest.fail('must use the local model')
    monkeypatch.setitem(sys.modules, 'faster_whisper', fake)
    monkeypatch.setitem(sys.modules, 'faster_whisper.utils', utils)
    monkeypatch.setitem(sys.modules, 'ctranslate2', ModuleType('ctranslate2'))
    options = dict(model=str(model), cache_dir=tmp_path/'models', device='cpu', vad_factory=VAD, overwrite=True)
    run_batch(tmp_path, **options)
    assert len(calls) == 2 and not private.exists()
    manifest = (tmp_path/'audio/e.stt.json').read_bytes()

    from legamer.tools import stt_batch
    original_screen = stt_batch.screen_stt_segments
    screened = []

    def screen(*args, **kwargs):
        screened.append(True)
        return original_screen(*args, **kwargs)

    monkeypatch.setattr(stt_batch, 'screen_stt_segments', screen)
    options['raw_whisper_cache'] = private
    for expected_calls in (2, 0):
        calls.clear()
        loads.clear()
        screened.clear()
        run_batch(tmp_path, **options)
        assert len(calls) == expected_calls and screened
        assert len(loads) == int(bool(expected_calls))
        assert (tmp_path/'audio/e.stt.json').read_bytes() == manifest

    receipt, = (private/'cpu-runtime-v1').glob('*.json')
    receipt.write_text('[]')
    loads.clear()
    run_batch(tmp_path, **options)
    assert loads == ['decoder'] and calls == []
    assert (tmp_path/'audio/e.stt.json').read_bytes() == manifest

    with closing(sqlite3.connect(private/'raw-decoding-v1.sqlite3')) as db, db:
        db.execute("UPDATE decode_rows SET payload=x'00' WHERE key=(SELECT min(key) FROM decode_rows)")
    calls.clear()
    run_batch(tmp_path, **options)
    assert len(calls) == 1
    assert (tmp_path/'audio/e.stt.json').read_bytes() == manifest

    calls.clear()
    run_batch(tmp_path, language='en', **options)
    assert len(calls) == 2 and all(opts['language']=='en' for _,opts in calls)

    calls.clear()
    new_audio = original.copy()
    new_audio[20000:] = 2001
    episode(tmp_path, samples=new_audio)
    run_batch(tmp_path, **options)
    assert len(calls) == 1

    calls.clear()
    (model/'model.bin').write_text('replacement')
    run_batch(tmp_path, **options)
    assert len(calls) == 2


def test_whisper_weight_digest_reuses_only_a_matching_native_stamp(tmp_path, monkeypatch):
    from contextlib import closing
    from hashlib import sha256
    import os
    import sqlite3
    import time
    from legamer.tools import stt_model_hash
    from legamer.tools.stt_decode_cache import WhisperDecodeCache

    model = tmp_path/'model.bin'
    for name in ('config.json', 'tokenizer.json'):
        (tmp_path / name).write_text('{}')
    model.write_bytes(b'abcd' * 4096)
    if not stt_model_hash._on_local_ntfs(model):
        pytest.skip('requires local fixed NTFS')
    folder = tmp_path/'private'
    actual_hash = stt_model_hash.file_sha256
    calls = []

    def hash_file(path):
        calls.append(path)
        return actual_hash(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', hash_file)
    first = stt_model_hash.cached_weight_sha256(model, folder)
    assert first == sha256(model.read_bytes()).hexdigest()
    assert stt_model_hash.cached_weight_sha256(model, folder) == first
    assert WhisperDecodeCache(folder, tmp_path, lazy_cpu=False).pins['model.bin'] == first
    assert len(calls) == 1

    before = model.stat()
    time.sleep(.03)
    with model.open('r+b') as stream:
        stream.write(b'dcba')
    os.utime(model, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert model.stat().st_size == before.st_size and model.stat().st_mtime_ns == before.st_mtime_ns
    second = WhisperDecodeCache(folder, tmp_path, lazy_cpu=False).pins['model.bin']
    assert second == sha256(model.read_bytes()).hexdigest() and second != first
    assert len(calls) == 2

    replacement = tmp_path/'replacement'
    replacement.write_bytes(b'wxyz' * 4096)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, model)
    third = stt_model_hash.cached_weight_sha256(model, folder)
    assert third == sha256(model.read_bytes()).hexdigest() and third != second
    assert len(calls) == 3

    with closing(sqlite3.connect(folder/'model-hashes-v1.sqlite3')) as db, db:
        db.execute('UPDATE weight_hashes_v1 SET sha=?', ('0'*64,))
    assert stt_model_hash.cached_weight_sha256(model, folder) == third
    assert stt_model_hash.cached_weight_sha256(model, folder) == third
    assert len(calls) == 4

    monkeypatch.setattr(stt_model_hash, '_on_local_ntfs', lambda path: False)
    assert stt_model_hash.cached_weight_sha256(model, folder) == third
    assert len(calls) == 5


def test_real_pcm_offset_clamp_goals_and_single_load(tmp_path):
    from legamer.dataset.voice_goals import read_episode_goals
    data=np.full(32000,6000,dtype='<i2');episode(tmp_path,samples=data);episode(tmp_path,'two',data)
    (tmp_path/'audio/e.json').write_text(json.dumps(dict(format='legamer-mic-v1',video_start_ns=1_000_000_000,audio_start_ns=1_200_000_000)))
    vad=VAD();stt=STT();loads=[]
    def load(*args):loads.append(args);return stt
    result=run_batch(tmp_path,vad_factory=lambda:vad,stt_factory=load,write_goals=True,merge_gap_ms=0,hold_ms=0,recognition_delay_ms=80)
    assert len(result)==2 and vad.calls==2 and len(loads)==1 and vad.closed and stt.closed
    m=json.loads((tmp_path/'audio/e.stt.json').read_text(encoding='utf8'))
    assert m['speech_spans']==[dict(start_ms=0,end_ms=500),dict(start_ms=1000,end_ms=2000)]
    assert [(x['start'],x['end']) for x in m['segments']]==[(0.,.5),(1.,2.)]
    assert [len(x) for x in stt.clips]==[8000,16000,8000,16000]
    rows=read_episode_goals(tmp_path,'e');assert rows[0]['start_ns']==1_200_000_000 and rows[1]['start_ns']==2_200_000_000
    assert [row['available_ns'] for row in rows] == [1_780_000_000, 3_280_000_000]

@pytest.mark.parametrize('length',[0,16000])
def test_silent_no_optional_model_import_or_factory(tmp_path,length):
    episode(tmp_path,samples=np.zeros(length,dtype='<i2'))
    def fail(*a):raise AssertionError('silent WAV must not load a model')
    run_batch(tmp_path,vad_factory=fail,stt_factory=fail)
    m=json.loads((tmp_path/'audio/e.stt.json').read_text(encoding='utf8'));assert m['status']=='silent' and m['segments']==m['speech_spans']==[]

def test_skip_overwrite_and_manual_goals_protection(tmp_path):
    from legamer.dataset.voice_goals import GoalSegment,write_episode_goals,read_episode_goals
    episode(tmp_path,samples=np.ones(32000,dtype='<i2'));vad=VAD();stt=STT()
    run_batch(tmp_path,vad_factory=lambda:vad,stt_factory=lambda *a:stt)
    write_episode_goals(tmp_path,'e',[GoalSegment('e',0,10,'manual','manual_timeline')]);before=(tmp_path/'goals/e.parquet').read_bytes()
    def fail(*a):raise AssertionError('existing manifests must not transcribe')
    result=run_batch(tmp_path,write_goals=True,vad_factory=fail,stt_factory=fail)
    assert result[0]['status']=='skipped_existing' and result[0]['goals']=='skipped_existing' and (tmp_path/'goals/e.parquet').read_bytes()==before
    run_batch(tmp_path,write_goals=True,overwrite=True,vad_factory=VAD,stt_factory=lambda *a:STT())
    assert read_episode_goals(tmp_path,'e')[0]['source']=='manual_timeline' and (tmp_path/'goals/e.parquet').read_bytes()==before

def test_dry_run_cli_and_import_boundary(tmp_path,capsys):
    episode(tmp_path);before=set(tmp_path.rglob('*'));assert main(['--dataset-root',str(tmp_path),'--dry-run'])==0
    assert json.loads(capsys.readouterr().out)[0]['status']=='planned' and set(tmp_path.rglob('*'))==before
    assert str(DEFAULT_CACHE).replace('\\','/')=='E:/AI-Assets/stt_models'
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.tools.stt_batch;assert not any(x in sys.modules for x in ('torch','funasr','faster_whisper','silero_vad','numpy','pyarrow'))"
    p=subprocess.run([sys.executable,'-I','-B','-c',code,str(Path(__file__).resolve().parents[1]/'src')],capture_output=True,text=True)
    assert p.returncode==0,p.stderr

def test_game_audio_ignored_even_when_broken(tmp_path):
    episode(tmp_path);folder=tmp_path/'game_audio';folder.mkdir();(folder/'e.wav').write_bytes(b'not audio');(folder/'only_game.wav').write_bytes(b'bad')
    assert len(run_batch(tmp_path))==1 and (folder/'e.wav').read_bytes()==b'not audio'

@pytest.mark.parametrize('bad',[dict(threshold=float('nan')),dict(min_speech_ms=0),dict(min_silence_ms=True),dict(speech_pad_ms=6000)])
def test_vad_bounds(bad):
    with pytest.raises(ValueError):VADConfig(**bad)

def test_wav_invalid_rate_and_truncation(tmp_path):
    wav=episode(tmp_path,rate=8000)
    with pytest.raises(ValueError,match='16kHz'):read_mic_wav(wav)
    wav=episode(tmp_path);raw=wav.read_bytes();wav.write_bytes(raw[:-30])
    with pytest.raises(ValueError,match='truncated'):read_mic_wav(wav)

def test_energy_rejects_short_sound_and_detects_speech():
    vad=EnergyVAD();cfg=VADConfig()
    audio=np.r_[np.zeros(16000),np.full(4000,.1),np.zeros(16000)].astype(np.float32)
    assert vad(audio,cfg)==[(11600,24560)]  # The half-filled20ms frame ends at1.26s, then275ms pad.
    assert vad(np.full(1600,.1,dtype=np.float32),cfg)==[]

def test_energy_keeps_state_across_batches_and_uses_actual_tail_length():
    vad=EnergyVAD()
    start=1023*320
    audio=np.zeros(start+637,dtype=np.float32)
    audio[start:]=.015
    cfg=VADConfig(min_speech_ms=39,min_silence_ms=1,speech_pad_ms=0)
    assert vad(audio,cfg)==[(start,len(audio))]
    tiny=np.full(17,.015,dtype=np.float32)
    assert vad(tiny,VADConfig(min_speech_ms=1,speech_pad_ms=0))==[(0,17)]
    assert vad(tiny[:0],cfg)==[]


def test_failure_atomicity_cleanup_and_env_restore(tmp_path,monkeypatch):
    import legamer.tools.stt_batch as mod
    episode(tmp_path,samples=np.ones(32000,dtype='<i2'));vad=VAD();stt=STT();before=os.environ.get('HF_HOME')
    def fail(*a):raise OSError('replace failed')
    monkeypatch.setattr(mod.os,'replace',fail)
    with pytest.raises(OSError):run_batch(tmp_path,vad_factory=lambda:vad,stt_factory=lambda *a:stt)
    assert vad.closed and stt.closed and not list((tmp_path/'audio').glob('*.tmp')) and not (tmp_path/'audio/e.stt.json').exists()
    assert os.environ.get('HF_HOME')==before

@pytest.mark.parametrize('overwrite', [False, True])
def test_audio_replaced_during_transcription_refuses_publication(tmp_path, overwrite):
    wav = episode(tmp_path, samples=np.ones(32000, dtype='<i2'))
    manifest = tmp_path/'audio/e.stt.json'
    original = None
    if overwrite:
        run_batch(tmp_path, overwrite=True, vad_factory=VAD, stt_factory=lambda *args: STT())
        original = manifest.read_bytes()

    class ReplacedAudio(STT):
        def __call__(self, samples):
            if not self.clips:
                before = wav.stat()
                with wav.open('r+b') as stream:
                    stream.seek(-1, os.SEEK_END)
                    byte = stream.read(1)
                    stream.seek(-1, os.SEEK_END)
                    stream.write(bytes([byte[0] ^ 1]))
                os.utime(wav, ns=(before.st_atime_ns, before.st_mtime_ns))
            return super().__call__(samples)

    with pytest.raises(ValueError, match='source changed during transcription'):
        run_batch(tmp_path, overwrite=overwrite, vad_factory=VAD, stt_factory=lambda *args: ReplacedAudio())
    assert (manifest.read_bytes() if manifest.exists() else None) == original


def test_missing_dependency_actionable(tmp_path,monkeypatch):
    from legamer.tools.stt_batch import SileroVAD,FasterWhisperSTT,SenseVoiceSTT
    original=builtins.__import__
    def blocked(name,*a,**kw):
        if name in ('silero_vad','faster_whisper','funasr'):raise ImportError(name)
        return original(name,*a,**kw)
    monkeypatch.setattr(builtins,'__import__',blocked)
    for invoke in (SileroVAD,lambda:FasterWhisperSTT('m','cpu',tmp_path,'ko'),lambda:SenseVoiceSTT('m','cpu',tmp_path,'ko')):
        with pytest.raises(RuntimeError,match='pip install'):invoke()

def test_existing_stt_requires_matching_model_settings_and_weight_bytes(tmp_path, monkeypatch):
    from legamer.tools import stt_batch

    episode(tmp_path, samples=np.full(32000, 1600, dtype='<i2'))
    first = tmp_path/'first-model'
    first.mkdir()
    for name in ('model.bin', 'config.json', 'tokenizer.json'):
        (first/name).write_bytes(b'initial')
    monkeypatch.setattr(stt_batch, 'FasterWhisperSTT', lambda *args, **kwargs: STT())
    options = dict(model=str(first), vad_factory=VAD, cache_dir=tmp_path/'models', device='cpu')
    run_batch(tmp_path, **options)
    manifest = tmp_path/'audio/e.stt.json'
    saved = manifest.read_bytes()
    assert len(json.loads(saved)['stt_model_sha256']) == 64
    assert run_batch(tmp_path, **options)[0]['status'] == 'skipped_existing'
    with pytest.raises(ValueError, match='recipe mismatch'):
        run_batch(tmp_path, language='en', **options)
    (first/'model.bin').write_bytes(b'updated')
    with pytest.raises(ValueError, match='recipe mismatch'):
        run_batch(tmp_path, **options)
    assert manifest.read_bytes() == saved

    def replace_during_load(*args, **kwargs):
        (first/'model.bin').write_bytes(b'changed during model construction')
        return STT()

    monkeypatch.setattr(stt_batch, 'FasterWhisperSTT', replace_during_load)
    with pytest.raises(ValueError, match='STT model changed during batch'):
        run_batch(tmp_path, overwrite=True, **options)
    assert manifest.read_bytes() == saved


def test_cached_audio_change_and_bad_clock_fail_before_models(tmp_path):
    wav=episode(tmp_path);run_batch(tmp_path);wav.write_bytes(wav.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='mismatch'):run_batch(tmp_path)
    (tmp_path/'audio/e.json').write_text(json.dumps(dict(format='wrong',audio_start_ns=0)))
    with pytest.raises(ValueError,match='mismatch'):run_batch(tmp_path,write_goals=True,overwrite=True)

def test_backend_adapters_only_local_and_tag_parsing(tmp_path,monkeypatch):
    from legamer.tools.stt_batch import FasterWhisperSTT,SenseVoiceSTT
    fw=ModuleType('faster_whisper');utils=ModuleType('faster_whisper.utils');fun=ModuleType('funasr');calls=[]
    def make_fw(model,**kw):
        calls.append((model,kw));return SimpleNamespace(transcribe=lambda *a,**kw:([SimpleNamespace(start=0.,end=.2,text='yes',avg_logprob=-.5)],None))
    fw.WhisperModel=make_fw;utils.download_model=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('download must not run for explicit local model'))
    fun.AutoModel=lambda **kw:(calls.append(kw) or SimpleNamespace(generate=lambda **kw:[dict(text='<|ko|><|HAPPY|>안녕')]))
    monkeypatch.setitem(sys.modules,'faster_whisper',fw);monkeypatch.setitem(sys.modules,'faster_whisper.utils',utils);monkeypatch.setitem(sys.modules,'funasr',fun)
    # Official SenseVoiceSmall uses SentencePiece + CMVN assets, not tokens.json.
    for name in ('model.bin','config.json','tokenizer.json','model.pt','config.yaml','configuration.json','am.mvn','chn_jpn_yue_eng_ko_spectok.bpe.model'):(tmp_path/name).touch()
    a=FasterWhisperSTT(str(tmp_path),'cpu',tmp_path,'ko');assert a(np.ones(1600))[0]['confidence']==pytest.approx(np.exp(-.5))
    b=SenseVoiceSTT(str(tmp_path),'cpu',tmp_path,'ko');assert b(np.ones(1600))[0]['tags']==['ko','HAPPY']
    assert calls[0][1]['local_files_only'] is True and calls[1]['trust_remote_code'] is False and calls[1]['disable_update'] is True
    a.close();b.close()

@pytest.mark.parametrize('value',[[],{'schema_version':'stt-batch-v1'}])
def test_corrupt_cached_manifest_refuses_without_writing_goals(tmp_path,value):
    episode(tmp_path);(tmp_path/'audio/e.stt.json').write_text(json.dumps(value))
    with pytest.raises(ValueError,match='incomplete'):run_batch(tmp_path,write_goals=True)
    assert not (tmp_path/'goals').exists()


def test_large_single_manifest_receipt_reuses_only_unchanged_evidence(tmp_path, monkeypatch):
    from legamer.tools import stt_batch

    wav = episode(tmp_path, samples=np.full(32000, 1200, dtype='<i2'))
    options = dict(vad_backend='energy', device='cpu', cache_dir=tmp_path/'models')

    class SegmentedSTT(STT):
        def __call__(self, samples):
            width = len(samples) / 16000 / 700
            return [dict(start=i * width, end=(i+.75) * width,
                         text='왼쪽 문을 열고 3번 출구로 가지 마', confidence=.8, tags=['ko'])
                    for i in range(700)]

    run_batch(tmp_path, vad_factory=VAD, stt_factory=lambda *_: SegmentedSTT(), **options)
    manifest = wav.with_suffix('.stt.json')
    original = manifest.read_bytes()
    assert len(original) >= stt_batch._MIN_SINGLE_VALIDATION_RECEIPT_BYTES
    calls = []
    real_validate = stt_batch.validate_single_manifest

    def validate(*args, **kwargs):
        calls.append(kwargs['eid'])
        return real_validate(*args, **kwargs)

    def forbidden(*args):
        pytest.fail('skip-existing must not instantiate a speech model')

    monkeypatch.setattr(stt_batch, 'validate_single_manifest', validate)
    options.update(vad_factory=forbidden, stt_factory=forbidden)
    initial = run_batch(tmp_path, **options)
    assert initial[0]['status'] == 'skipped_existing'
    assert calls == ['e']
    assert run_batch(tmp_path, **options) == initial
    assert calls == ['e']
    assert manifest.read_bytes() == original

    database = wav.parent / '.stt-validation.sqlite3'
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE validated_stt_v1 SET checksum=x'00' WHERE source='single:e'")
    assert run_batch(tmp_path, **options) == initial
    assert calls == ['e', 'e']

    altered = json.loads(original)
    altered['segments'][0]['text'] = '다른 지시'
    manifest.write_text(json.dumps(altered, ensure_ascii=False), encoding='utf8')
    with pytest.raises(ValueError, match='cached STT screening mismatch'):
        run_batch(tmp_path, **options)
    assert calls == ['e', 'e', 'e']

    manifest.write_bytes(original)
    with wav.open('r+b') as audio:
        audio.seek(-1, 2)
        audio.write(b'\x01')
    with pytest.raises(ValueError, match='existing STT manifest/audio mismatch'):
        run_batch(tmp_path, **options)
    assert calls == ['e', 'e', 'e', 'e']
    assert manifest.read_bytes() == original


def test_long_speech_splits_into_bounded_calls(tmp_path):
    episode(tmp_path,samples=np.ones(31*16000,dtype='<i2'));stt=STT()
    class LongVAD(VAD):
        def __call__(self,samples,cfg):return [(0,len(samples))]
    run_batch(tmp_path,vad_factory=LongVAD,stt_factory=lambda *a:stt)
    assert [len(x) for x in stt.clips]==[30*16000,16000]
    m=json.loads((tmp_path/'audio/e.stt.json').read_text(encoding='utf8'));assert m['segments'][1]['start']==30.

def test_uncommitted_episode_refuses(tmp_path):
    episode(tmp_path);(tmp_path/'meta/episodes/e.parquet').unlink()
    with pytest.raises(ValueError,match='committed'):run_batch(tmp_path,episodes=['e'],write_goals=True)

def test_fractional_clip_endpoint_cache_rerun(tmp_path):
    episode(tmp_path,samples=np.ones(4800,dtype='<i2'))
    class FractionVAD(VAD):
        def __call__(self,samples,cfg):return [(1600,4800)]
    run_batch(tmp_path,vad_factory=FractionVAD,stt_factory=lambda *a:STT())
    value=json.loads((tmp_path/'audio/e.stt.json').read_text(encoding='utf8'));assert value['segments'][0]['end']==.3
    assert run_batch(tmp_path,vad_factory=FractionVAD,stt_factory=lambda *a:STT())[0]['status']=='skipped_existing'

def test_missing_clock_requires_explicit_fallback(tmp_path):
    from legamer.dataset.voice_goals import read_episode_goals
    episode(tmp_path,samples=np.ones(32000,dtype='<i2'));(tmp_path/'audio/e.json').unlink()
    with pytest.raises(ValueError,match='assume-video-clock'):run_batch(tmp_path,write_goals=True)
    assert not (tmp_path/'audio/e.stt.json').exists()
    run_batch(tmp_path,write_goals=True,assume_video_clock=True,vad_factory=VAD,stt_factory=lambda *a:STT())
    assert read_episode_goals(tmp_path,'e')[0]['start_ns']==1_000_000_000

def test_teacher_goals_protected_and_generated_goals_overwritable(tmp_path):
    from legamer.dataset.voice_goals import GoalSegment,write_episode_goals,read_episode_goals
    episode(tmp_path)
    write_episode_goals(tmp_path,'e',[GoalSegment('e',0,1,'teacher','lumine2_teacher')]);before=(tmp_path/'goals/e.parquet').read_bytes()
    result=run_batch(tmp_path,write_goals=True,overwrite=True)
    assert result[0]['goals']=='skipped_protected' and (tmp_path/'goals/e.parquet').read_bytes()==before
    write_episode_goals(tmp_path,'e',[GoalSegment('e',0,1,'old','voice_whisper')])
    assert run_batch(tmp_path,write_goals=True,overwrite=True)[0]['goals']=='written' and read_episode_goals(tmp_path,'e')==[]

def test_faster_whisper_preloads_native_before_arrow_in_cold_process(tmp_path):
    episode(tmp_path,samples=np.full(8000,6000,dtype='<i2'))
    local = tmp_path/'snapshot'
    local.mkdir()
    for name in ('model.bin', 'config.json', 'tokenizer.json'):
        (local/name).write_bytes(b'dummy')
    code=r'''
import builtins,sys,types
from legamer.tools import stt_batch as mod
events=[];original=builtins.__import__
def checked(name,*args,**kwargs):
    if name=='ctranslate2':
        events.append('native');return types.ModuleType(name)
    if name=='pyarrow' or name.startswith('pyarrow.'):
        assert events and events[0]=='native','Arrow imported before CTranslate2'
        events.append('arrow')
    return original(name,*args,**kwargs)
builtins.__import__=checked
class Speech:
    def __init__(self,*args):events.append('model')
    def __call__(self,samples):return []
    def close(self):pass
mod.FasterWhisperSTT=Speech
assert mod.main(['--dataset-root',sys.argv[1],'--device','cpu','--vad-backend','energy','--model',sys.argv[2]])==0
assert events[0]=='native' and 'arrow' in events and 'model' in events,events
'''
    p=subprocess.run([sys.executable,'-B','-c',code,str(tmp_path),str(local)],capture_output=True,text=True,timeout=30)
    assert p.returncode==0,p.stdout+p.stderr

@pytest.mark.parametrize('mode',['dry','injected','sensevoice','missing'])
def test_native_preload_scope_and_missing_dependency(tmp_path,monkeypatch,mode):
    import legamer.tools.stt_batch as mod
    episode(tmp_path,samples=np.full(8000,6000,dtype='<i2'));imports=[];original=builtins.__import__
    def checked(name,*args,**kwargs):
        if name in ('ctranslate2','faster_whisper'):
            imports.append(name)
            if mode=='missing':raise ImportError(name)
            raise AssertionError('unexpected native/model preload')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',checked)
    if mode=='missing':
        with pytest.raises(RuntimeError,match='faster-whisper missing: pip install'):
            run_batch(tmp_path,vad_factory=VAD)
        assert imports==['ctranslate2','faster_whisper']
    else:
        kwargs=dict(dry_run=True) if mode=='dry' else dict(vad_factory=VAD,stt_factory=lambda *a:STT()) if mode=='injected' else dict(stt_backend='sensevoice',vad_factory=VAD)
        if mode=='sensevoice':monkeypatch.setattr(mod,'SenseVoiceSTT',lambda *a:STT())
        run_batch(tmp_path,**kwargs)
        assert imports==[]

def test_dry_run_cold_process_blocks_all_native_imports(tmp_path):
    episode(tmp_path);(tmp_path/'goals').mkdir();(tmp_path/'goals/e.parquet').touch()
    code=r'''
import builtins,sys
original=builtins.__import__
blocked={'numpy','pyarrow','ctranslate2','torch','faster_whisper','funasr','silero_vad'}
def checked(name,*args,**kwargs):
    assert name.split('.')[0] not in blocked,'dry-run imported '+name
    return original(name,*args,**kwargs)
builtins.__import__=checked
from legamer.tools.stt_batch import main
assert main(['--dataset-root',sys.argv[1],'--dry-run','--write-goals','--overwrite'])==0
'''
    p=subprocess.run([sys.executable,'-B','-c',code,str(tmp_path)],capture_output=True,text=True,timeout=30)
    assert p.returncode==0,p.stdout+p.stderr


@pytest.mark.parametrize('case', ['range', 'truncated', 'nonfinite', 'decoder-error', 'timeout'])
def test_ffmpeg_fallback_pcm_validation_and_cleanup(tmp_path, monkeypatch, case):
    from legamer.dataset import video
    from legamer.tools import stt_batch as mod

    files=[]
    real_temp=mod.TemporaryFile
    def temp(**kwargs):
        handle=real_temp(dir=tmp_path)
        files.append(handle)
        return handle
    monkeypatch.setattr(mod,'TemporaryFile',temp)
    monkeypatch.setattr(video,'ffmpeg_path',lambda:'fixture-ffmpeg')

    data=np.arange(10,dtype='<f4')
    if case=='nonfinite':
        data[-1]=np.inf

    real_run=subprocess.run
    def run(args, **kwargs):
        if not isinstance(args,list) or args[0]!='fixture-ffmpeg':
            return real_run(args,**kwargs)
        stdout,stderr,timeout=(kwargs[name] for name in ('stdout','stderr','timeout'))
        assert timeout==120 and '-xerror' in args
        if case=='timeout':
            raise subprocess.TimeoutExpired(args,timeout)
        if case=='decoder-error':
            stderr.write(b'broken source fixture')
            return subprocess.CompletedProcess(args,1)
        stdout.write(data.tobytes()+(b'x' if case=='truncated' else b''))
        return subprocess.CompletedProcess(args,0)
    monkeypatch.setattr(subprocess,'run',run)
    path=tmp_path/'source.ogg'

    if case=='range':
        samples=mod.read_mic_audio(path,sample_range=(1,4))
        np.testing.assert_array_equal(samples,data[1:4])
        assert samples.flags.owndata and samples.flags.writeable
        assert len(mod.read_mic_audio(path,sample_range=(10,10)))==0
        with pytest.raises(ValueError,match='range exceeds'):
            mod.read_mic_audio(path,sample_range=(0,11))
    else:
        errors={
            'truncated':(ValueError,'truncated decoded'),
            'nonfinite':(ValueError,'nonfinite mic'),
            'decoder-error':(RuntimeError,'broken source'),
            'timeout':(subprocess.TimeoutExpired,'timed out'),
        }
        kind,reason=errors[case]
        with pytest.raises(kind,match=reason):
            mod.read_mic_audio(path,sample_range=(1,4))
    assert files and all(f.closed for f in files)
    assert not list(tmp_path.iterdir())


def test_sensevoice_raw_cache_reuses_manifest_without_import_and_invalidates(tmp_path, monkeypatch):
    from legamer.tools import stt_decode_cache, stt_model_hash

    local = tmp_path / 'model'
    local.mkdir()
    for name in stt_decode_cache.SENSEVOICE_MODEL_FILES:
        (local / name).write_bytes(name.encode())
    monkeypatch.setattr(stt_decode_cache, 'version', lambda package: 'test')
    calls = []

    class Model:
        def __init__(self, **kwargs):
            calls.append('load')
            assert kwargs['device'] == 'cpu'

        def generate(self, **kwargs):
            calls.append(kwargs['language'])
            return [dict(text='<|ko|><|HAPPY|>파란 포션')]

    fake = ModuleType('funasr')
    fake.AutoModel = Model
    monkeypatch.setitem(sys.modules, 'funasr', fake)
    episode(tmp_path, samples=np.full(32000, 1200, dtype='<i2'))
    options = dict(stt_backend='sensevoice', model=str(local), device='cpu', vad_factory=VAD,
                   overwrite=True, cache_dir=tmp_path / 'models')
    out = tmp_path / 'audio/e.stt.json'
    run_batch(tmp_path, **options)
    baseline = out.read_bytes()
    private = tmp_path / 'private'
    options['raw_sensevoice_cache'] = private
    weight = local/'model.pt'
    use_stamp = stt_model_hash._on_local_ntfs(weight)
    original_hash = stt_model_hash.file_sha256
    weight_reads = []

    def trace_hash(path):
        if path == weight:
            weight_reads.append(1)
        return original_hash(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', trace_hash)
    calls.clear()
    run_batch(tmp_path, **options)
    assert calls == ['load', 'ko', 'ko'] and weight_reads == [1]
    assert out.read_bytes() == baseline

    calls.clear()
    weight_reads.clear()
    with monkeypatch.context() as context:
        context.setitem(sys.modules, 'funasr', None)
        run_batch(tmp_path, **options)
    assert calls == [] and weight_reads == ([] if use_stamp else [1])
    assert out.read_bytes() == baseline

    with closing(sqlite3.connect(private/'raw-decoding-v1.sqlite3')) as db, db:
        db.execute("UPDATE decode_rows SET payload=x'00' WHERE key=(SELECT min(key) FROM decode_rows)")
    run_batch(tmp_path, **options)
    assert calls == ['load', 'ko']
    assert out.read_bytes() == baseline

    calls.clear()
    run_batch(tmp_path, **options, language='ja')
    assert calls == ['load', 'ja', 'ja']
    calls.clear()
    (local / 'am.mvn').write_bytes(b'changed')
    run_batch(tmp_path, **options)
    assert calls == ['load', 'ko', 'ko']
    calls.clear()
    weight_reads.clear()
    before = weight.stat()
    with weight.open('r+b') as stream:
        stream.write(b'M')
    os.utime(weight, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert weight.stat().st_size == before.st_size and weight.stat().st_mtime_ns == before.st_mtime_ns
    run_batch(tmp_path, **options)
    assert calls == ['load', 'ko', 'ko'] and weight_reads == [1]
    newer, original = json.loads(out.read_bytes()), json.loads(baseline)
    assert newer.pop('stt_model_sha256') != original.pop('stt_model_sha256')
    assert newer == original
    calls.clear()
    episode(tmp_path, samples=np.full(32000, 1300, dtype='<i2'))
    run_batch(tmp_path, **options)
    assert calls == ['load', 'ko', 'ko']


@pytest.mark.parametrize('backend', ['faster-whisper', 'sensevoice'])
def test_cpu_source_range_cache_skips_flac_decode_on_repeat(tmp_path, monkeypatch, backend):
    from legamer.tools import stt_batch, stt_decode_cache
    sf = pytest.importorskip('soundfile')

    monkeypatch.setattr(stt_decode_cache, 'version', lambda name: 'test')
    monkeypatch.setattr(stt_batch, '_silero_cache_recipe', lambda cfg: {'fixture': 1})
    monkeypatch.setattr(stt_batch, 'SileroVAD', VAD)
    loads, decodes, reads = [], [], []

    class Model:
        model = SimpleNamespace(device='cpu', device_index=[0], compute_type='float32')

        def __init__(self, *args, **kwargs):
            loads.append(1)

        def transcribe(self, samples, **options):
            decodes.append(1)
            return [SimpleNamespace(start=0., end=len(samples)/16000, text='파란 포션', avg_logprob=-.2)], None

        def generate(self, **options):
            decodes.append(1)
            return [dict(text='<|ko|>파란 포션')]

    for name, attrs in (
        ('faster_whisper', {'WhisperModel': Model}),
        ('faster_whisper.utils', {'download_model': lambda *a, **k: pytest.fail('no download')}),
        ('ctranslate2', {}),
        ('funasr', {'AutoModel': Model}),
    ):
        fake = ModuleType(name)
        vars(fake).update(attrs)
        monkeypatch.setitem(sys.modules, name, fake)

    local = tmp_path/'model'
    local.mkdir()
    for filename in (*stt_decode_cache.SENSEVOICE_MODEL_FILES, 'model.bin', 'config.json', 'tokenizer.json'):
        (local/filename).write_text(filename)
    wav = episode(tmp_path)
    wav.unlink()
    flac = wav.with_suffix('.flac')
    pcm = np.full(32000, 800, dtype='<i2')
    sf.write(flac, pcm, 16000, subtype='PCM_16')
    original_read = stt_batch.read_mic_audio

    def read(*args, **kwargs):
        reads.append(1)
        return original_read(*args, **kwargs)

    monkeypatch.setattr(stt_batch, 'read_mic_audio', read)
    cache = tmp_path/'raw'
    option = 'raw_whisper_cache' if backend == 'faster-whisper' else 'raw_sensevoice_cache'
    options = dict(model=str(local), stt_backend=backend, device='cpu', overwrite=True,
                   cache_dir=tmp_path/'models', **{option: cache})
    output = tmp_path/'audio/e.stt.json'
    database = cache/'raw-decoding-v1.sqlite3'
    connect = sqlite3.connect
    writers = []

    def track_writer(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if path == database:
            writers.append(db)
        return db

    with monkeypatch.context() as scoped:
        scoped.setattr(sqlite3, 'connect', track_writer)
        run_batch(tmp_path, **options)
    assert len(writers) == 1
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        writers[0].execute('SELECT 1')
    original = output.read_bytes()
    assert reads and loads == [1] and decodes == [1, 1]
    reads.clear()
    loads.clear()
    decodes.clear()
    with monkeypatch.context() as scoped:
        scoped.setattr(sqlite3, 'connect', track_writer)
        run_batch(tmp_path, **options)
    assert len(writers) == 1
    assert (reads, loads, decodes) == ([], [], [])
    assert output.read_bytes() == original
    with closing(sqlite3.connect(database)) as db, db:
        alias, key = db.execute('SELECT alias, pcm_key FROM source_ranges ORDER BY alias LIMIT 1').fetchone()
        db.execute("UPDATE source_ranges SET checksum=x'00' WHERE alias=?", (alias,))
    run_batch(tmp_path, **options)
    assert reads == [1] and loads == [] and decodes == []
    assert output.read_bytes() == original

    with closing(sqlite3.connect(database)) as db, db:
        db.execute('DELETE FROM decode_rows WHERE key=?', (key,))
    reads.clear()
    run_batch(tmp_path, **options)
    assert reads == [1] and loads == [1] and decodes == [1]
    assert output.read_bytes() == original

    reads.clear()
    decodes.clear()
    pcm[-16000:] += 1
    sf.write(flac, pcm, 16000, subtype='PCM_16')
    run_batch(tmp_path, **options)
    assert reads == [1] and decodes == [1]
    assert json.loads(output.read_bytes())['audio_sha256'] != json.loads(original)['audio_sha256']
