"""Sequential local mic FLAC/WAV -> VAD -> STT -> optional existing goal timeline.

No model/audio/ML imports, downloads or device allocation at import/dry-run.
Backends operate on mono16k float arrays; VAD returns sample-index pairs and
STT returns clip-relative second segments. Injectable factories own close().
"""
from array import array
from contextlib import ExitStack,contextmanager
from dataclasses import dataclass,asdict
from functools import lru_cache
from itertools import islice
from pathlib import Path
from tempfile import SpooledTemporaryFile,TemporaryFile
import argparse,gc,hashlib,json,math,os,re,sqlite3,wave
from ..core.atomic_json import write_json_atomic
from ..core.episode_id import validate_episode_id
from ..dataset.episode_marker import read_episode_marker
from ..dataset.episode_catalog import episode_catalog
from ..dataset.staging_asset_cache import archive_stamp
from .stt_vad import VAD_CONFIRMATION,confirm_spans,validate_reviews
from .stt_vad_cache import VadScoreCache, VadSpanCache, vad_cache_session
from .stt_model_hash import cached_file_sha256_session, cached_weight_sha256
from .stt_decode_index import SOURCE_RANGE_READ_BATCH
from .stt_decode_cache import SENSEVOICE_MODEL_FILES, SenseVoiceDecodeCache, WhisperDecodeCache, _file_state
from .stt_japanese import LANGUAGE as JAPANESE_CONTEXT_LANGUAGE,RECIPE_VERSION as JAPANESE_CONTEXT_VERSION,JapaneseProbeCache,transcribe_mixed

DEFAULT_CACHE=Path('E:/AI-Assets/stt_models')
TIMESTAMP_GUARD={'version':1,'tolerance_ms':100}
TINY_JAPANESE_CONTEXT_VERSION=3
_CONTEXT_SPOOL_BYTES=128*1024
_LONG_CONTEXT_SPOOL_SAMPLES=30*60*16000
_LONG_VAD_SAMPLES=180*16000
_VAD_BLOCK_SAMPLES=512*128
_JAPANESE_PROBE_FILES=('model.bin','config.json','tokenizer.json')
_JAPANESE_PROBE_OPTIONAL=('preprocessor_config.json','vocabulary.txt','vocabulary.json',
                          'shared_vocabulary.json','shared_vocabulary.txt')

@dataclass(frozen=True)
class VADConfig:
    threshold:float=.38
    min_speech_ms:int=180
    min_silence_ms:int=700
    speech_pad_ms:int=275
    confirm_core:bool=True
    def __post_init__(self):
        if type(self.confirm_core) is not bool:raise ValueError('confirm_core must be bool')
        if type(self.threshold) not in (int,float) or not math.isfinite(self.threshold) or not 0<self.threshold<1:raise ValueError('VAD threshold must be in(0,1)')
        for name,lo,hi in (('min_speech_ms',1,30000),('min_silence_ms',1,30000),('speech_pad_ms',0,5000)):
            value=getattr(self,name)
            if type(value) is not int or not lo<=value<=hi:raise ValueError(f'{name} must be integer{lo}..{hi}')

def _sha(path):
    value=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):value.update(block)
    return value.hexdigest()

def _japanese_probe_hashes(probe, cache):
    return {
        name: cached_weight_sha256(probe/name, cache) if name == 'model.bin' else _sha(probe/name)
        for name in (*_JAPANESE_PROBE_FILES, *_JAPANESE_PROBE_OPTIONAL)
        if name in _JAPANESE_PROBE_FILES or (probe/name).is_file()
    }


def _silero_cache_recipe(config):
    from importlib.metadata import version
    from importlib.util import find_spec
    from inspect import getsource

    try:
        spec = find_spec('silero_vad')
        if spec is None or spec.origin is None:
            return None
        package = Path(spec.origin).parent
        files = (package/'data/silero_vad.jit', package/'model.py',
                 package/'utils_vad.py', Path(confirm_spans.__code__.co_filename))
        return dict(
            version=1, silero=version('silero-vad'), torch=version('torch'),
            revisions=[_sha(path) for path in files],
            implementation=hashlib.sha256(getsource(SileroVAD).encode()).hexdigest(),
            block_samples=_VAD_BLOCK_SAMPLES, long_samples=_LONG_VAD_SAMPLES,
            config=asdict(config),
        )
    except (OSError, LookupError, ValueError, ImportError, TypeError):
        return None


def read_mic_wav(path, *, sample_range=None):
    import numpy as np
    with wave.open(str(path),'rb') as wav:
        if (wav.getframerate(),wav.getnchannels(),wav.getsampwidth(),wav.getcomptype())!=(16000,1,2,'NONE'):raise ValueError('mic WAV must be16kHz mono PCM16; resample explicitly before STT')
        count=wav.getnframes()
        if sample_range is not None:
            start,stop=sample_range
            if not 0<=start<=stop<=count:raise ValueError('microphone audio range exceeds source')
            wav.setpos(start);count=stop-start
        raw=wav.readframes(count)
    if len(raw)!=count*2:raise ValueError('truncated mic WAV')
    samples=np.frombuffer(raw,dtype='<i2').astype(np.float32)
    samples/=32768.
    if not np.isfinite(samples).all():raise ValueError('nonfinite mic samples')
    return samples

class _MicFlacDecoder:
    """Retain the latest unchanged FLAC handle for one synchronous batch."""

    def __init__(self):
        self.key = self.audio = None

    def close(self):
        if self.audio is not None:
            self.audio.close()
            self.key = self.audio = None

    @contextmanager
    def open(self, factory, path):
        stamp = archive_stamp(path)
        key = (path, stamp)
        if stamp is None or key != self.key:
            self.close()
            if stamp is None:
                with factory(str(path)) as audio:
                    yield audio
                return
            self.audio = factory(str(path))
            if archive_stamp(path) != stamp:
                self.close()
                raise ValueError('microphone audio changed while opening FLAC')
            self.key = key
        yield self.audio


def read_mic_audio(path, *, sample_range=None, _archive_cache=None, _flac_decoder=None):
    """Decode microphone float32 PCM, optionally a half-open sample range."""
    path=Path(path)
    if path.suffix=='.micref':
        from ..dataset.mic_source import microphone_archive
        archive,first,stop,_=microphone_archive(path,cache=_archive_cache)
        lo,hi=(0,stop-first) if sample_range is None else sample_range
        if not 0<=lo<=hi<=stop-first:raise ValueError('microphone audio range exceeds episode')
        try:import soundfile as sf
        except ImportError as error:raise RuntimeError('indexed microphone audio requires soundfile') from error
        audio_source = (sf.SoundFile(str(archive)) if _flac_decoder is None
                        else _flac_decoder.open(sf.SoundFile, archive))
        with audio_source as audio:
            if (audio.format,audio.subtype,audio.samplerate,audio.channels)!=('FLAC','PCM_16',16000,1) or stop>audio.frames:
                raise ValueError('invalid indexed microphone archive geometry')
            audio.seek(first+lo)
            samples=audio.read(hi-lo,dtype='float32')
            if len(samples)!=hi-lo:raise ValueError('truncated indexed microphone audio')
            return samples
    if path.suffix.lower()=='.wav':return read_mic_wav(path,sample_range=sample_range)
    if path.suffix.lower()=='.flac':
        try:
            import soundfile as sf
        except ImportError:
            sf=None
        if sf is not None:
            audio_source = (sf.SoundFile(str(path)) if _flac_decoder is None
                            else _flac_decoder.open(sf.SoundFile, path))
            with audio_source as audio:
                if (audio.format,audio.subtype,audio.samplerate,audio.channels)==('FLAC','PCM_16',16000,1):
                    start,stop=(0,audio.frames) if sample_range is None else sample_range
                    if not 0<=start<=stop<=audio.frames:raise ValueError('microphone audio range exceeds source')
                    audio.seek(start)
                    samples=audio.read(stop-start,dtype='float32')
                    if len(samples)!=stop-start:raise ValueError('truncated decoded microphone audio')
                    return samples
            if _flac_decoder is not None:
                _flac_decoder.close()
    with _decode_ffmpeg_pcm(path) as decoded:
        return _read_ffmpeg_pcm(decoded,sample_range)


@contextmanager
def _decode_ffmpeg_pcm(path, *, directory=None):
    """Decode once to a private seekable spool and validate the entire stream."""
    import subprocess
    import numpy as np
    from ..dataset.video import ffmpeg_path,_NO_WINDOW
    with TemporaryFile(dir=directory) as pcm, TemporaryFile(dir=directory) as errors:
        result=subprocess.run([ffmpeg_path(),'-hide_banner','-loglevel','error','-xerror','-i',str(path),'-map','0:a:0','-ar','16000','-ac','1','-f','f32le','pipe:1'],
                              stdout=pcm,stderr=errors,timeout=120,stdin=subprocess.DEVNULL,
                              **_NO_WINDOW)
        if result.returncode:
            end=errors.seek(0,os.SEEK_END)
            errors.seek(max(0,end-2400))
            raise RuntimeError('FLAC decoding failed: '+errors.read().decode('utf-8',errors='replace')[-600:])
        size=pcm.seek(0,os.SEEK_END)
        if size%4:raise ValueError('truncated decoded microphone audio')
        pcm.seek(0)
        for block in iter(lambda:pcm.read(_VAD_BLOCK_SAMPLES*4),b''):
            if not np.isfinite(np.frombuffer(block,dtype='<f4')).all():raise ValueError('nonfinite mic samples')
        yield pcm,size//4


def _read_ffmpeg_pcm(decoded,sample_range):
    import numpy as np
    pcm,size=decoded
    start,stop=(0,size) if sample_range is None else sample_range
    if not 0<=start<=stop<=size:raise ValueError('microphone audio range exceeds source')
    pcm.seek(start*4)
    samples=np.fromfile(pcm,dtype='<f4',count=stop-start)
    if len(samples)!=stop-start:raise ValueError('truncated decoded microphone audio')
    return samples


def _seekable_mic_samples(path, archive_cache):
    if path.suffix=='.micref':
        from ..dataset.mic_source import microphone_archive
        _,first,stop,_=microphone_archive(path,cache=archive_cache)
        return stop-first
    if path.suffix.lower()=='.wav':
        with wave.open(str(path),'rb') as wav:
            return wav.getnframes()
    if path.suffix.lower()=='.flac':
        try:import soundfile as sf
        except ImportError:return None
        with sf.SoundFile(str(path)) as audio:
            if (audio.format,audio.subtype,audio.samplerate,audio.channels)==('FLAC','PCM_16',16000,1):
                return audio.frames
    return None


def _mic_source_recipe(path, checksum, size, archive_cache):
    # Pin the native decoder and the compressed source that produced the PCM.
    if path.suffix.lower() == '.wav':
        return ('pcm16-wav-v1', checksum, size)
    if path.suffix == '.micref' or path.suffix.lower() == '.flac':
        try:
            import soundfile as sf
        except ImportError:
            return None
        if _seekable_mic_samples(path, archive_cache) != size:
            return None
        archive = None
        if path.suffix == '.micref':
            from ..dataset.mic_source import microphone_archive
            archive = microphone_archive(path, cache=archive_cache)
        return ('soundfile-pcm16-v1', sf.__version__, sf.__libsndfile_version__,
                checksum, size, archive[1:] if archive is not None else None)
    return None


def _spans(values,size):
    result=[]
    for start,end in values:
        if type(start) is not int or type(end) is not int or end<start:raise ValueError('VAD requires ordered integer sample bounds')
        start=max(0,min(size,start));end=max(0,min(size,end))
        if start<end:result.append((start,end))
    merged=[]
    for start,end in sorted(result):
        if merged and start<=merged[-1][1]:merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:merged.append((start,end))
    return merged

class EnergyVAD:
    """20ms RMS score normalized from[-60,0]dBFS, not a speech probability."""
    def __call__(self,samples,cfg):
        import numpy as np
        start=None;last=None;spans=[]
        frame=320
        batch_samples=1024*frame
        audio_size=len(samples)
        min_silence=cfg.min_silence_ms*16
        min_speech=cfg.min_speech_ms*16
        pad=cfg.speech_pad_ms*16
        for base in range(0,audio_size,batch_samples):
            block=samples[base:base+batch_samples]
            full=len(block)//frame*frame
            frames=block[:full].reshape(-1,frame)
            levels=np.sqrt(np.mean(frames*frames,axis=1))
            if full<len(block):
                # The last short frame is averaged over its actual samples.
                tail=block[full:]
                levels=np.append(levels,np.sqrt(np.mean(tail*tail)))
            for offset,level in enumerate(levels):
                pos=base+offset*frame
                rms=float(level)
                score=max(0.,min(1.,(20*math.log10(max(rms,1e-6))+60)/60))
                if score>=cfg.threshold:
                    if start is None:start=pos
                    last=min(pos+frame,audio_size)
                if start is not None and (pos+frame-last>=min_silence or pos+frame>=audio_size):
                    if last-start>=min_speech:spans.append((start-pad,last+pad))
                    start=None;last=None
        return spans
    def close(self):pass

class SileroVAD:
    def __init__(self):
        try:
            from silero_vad import load_silero_vad,get_speech_timestamps
        except ImportError as e:raise RuntimeError('Silero VAD missing: pip install ".[stt]" (silero-vad)') from e
        from silero_vad import utils_vad
        self.model=load_silero_vad();self.timestamps=get_speech_timestamps
        self.timestamps_from_probs=getattr(utils_vad,'get_speech_timestamps_from_probs',None)

    @staticmethod
    def _settings(cfg):
        return dict(sampling_rate=16000,threshold=cfg.threshold,
                    min_speech_duration_ms=cfg.min_speech_ms,min_silence_duration_ms=cfg.min_silence_ms,
                    speech_pad_ms=cfg.speech_pad_ms,return_seconds=False)

    def _finish(self,spans,probs,size,cfg):
        self.last_review_spans=[]
        self.last_frame_scores = probs if len(probs) == (size+511)//512 else None
        spans=[(int(s['start']),int(s['end'])) for s in spans]
        if cfg.confirm_core:
            if len(probs)!=(size+511)//512:raise RuntimeError('Silero VAD frame layout changed; expected contiguous512-sample windows')
            spans,self.last_review_spans=confirm_spans(probs,spans,cfg.threshold)
        return spans

    def detect_blocks(self,blocks,size,cfg):
        import torch

        self.model.reset_states()
        # Store each score at Python float precision without a Python object per frame.
        probs=array('d')
        with torch.no_grad():
            for block in blocks:
                wave_block=torch.from_numpy(block)
                for start in range(0,len(wave_block),512):
                    frame=wave_block[start:start+512]
                    if len(frame)<512:frame=torch.nn.functional.pad(frame,(0,512-len(frame)))
                    probs.append(float(self.model(frame,16000).item()))
        spans=self.timestamps_from_probs(probs,audio_length_samples=size,**self._settings(cfg))
        return self._finish(spans,probs,size,cfg)

    def __call__(self,samples,cfg):
        import torch
        probs=array('d');model=self.model
        # Capture the same public timestamps pass, without a second model run
        # or depending on a newly introduced private segmentation helper.
        class Probe:
            def reset_states(self):model.reset_states()
            def __call__(self,chunk,rate):
                value=model(chunk,rate);probs.append(float(value.item()));return value
        record_scores = cfg.confirm_core or getattr(self, 'timestamps_from_probs', None) is not None
        spans=self.timestamps(torch.from_numpy(samples),Probe() if record_scores else model,**self._settings(cfg))
        return self._finish(spans,probs,len(samples),cfg)
    def close(self):self.model=None

def _stt_model_path(backend, model, cache_dir):
    local = Path(model)
    if backend == 'faster-whisper':
        if not local.is_dir():
            try:
                from faster_whisper import utils
            except ImportError as e:
                raise RuntimeError('faster-whisper missing: pip install ".[stt]"') from e
            local = Path(utils.download_model(model, local_files_only=True, cache_dir=str(cache_dir/'faster-whisper')))
        if any(not (local/name).is_file() for name in ('model.bin', 'config.json', 'tokenizer.json')):
            raise ValueError('incomplete local faster-whisper model; provision model.bin/config.json/tokenizer.json first')
    else:
        if not local.is_dir():
            local = cache_dir/'sensevoice'/model.replace('/','--')
        if any(not (local/name).is_file() for name in SENSEVOICE_MODEL_FILES):
            raise ValueError(f'complete offline SenseVoice snapshot required at {local}; no automatic download')
    return local.resolve()


def _stt_model_stamp(path):
    if not path.is_file():
        return None
    return archive_stamp(path) or _sha(path)


def _verify_stt_snapshot(states):
    try:
        if all(_stt_model_stamp(path) == stamp for path, stamp in states.items()):
            return
    except OSError as exc:
        raise ValueError('STT model changed during batch') from exc
    raise ValueError('STT model changed during batch')


def _stt_snapshot(backend, local, cache_dir):
    from .stt_decode_cache import _MODEL_FILES

    names = _MODEL_FILES if backend == 'faster-whisper' else SENSEVOICE_MODEL_FILES
    states = {path: _stt_model_stamp(path) for path in (local/name for name in names)}
    pins = [(path.name, cached_weight_sha256(path, cache_dir) if path.name in ('model.bin', 'model.pt')
             else _sha(path)) for path, stamp in states.items() if stamp is not None]
    _verify_stt_snapshot(states)
    return hashlib.sha256(json.dumps(pins, separators=(',', ':')).encode()).hexdigest(), states


class FasterWhisperSTT:
    raw_whisper_cache: WhisperDecodeCache | None = None
    _batch_model_states = None

    def __init__(self,model,device,cache_dir,language,*,japanese_probe=None,japanese_probe_hashes=None,raw_whisper_cache=None):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:raise RuntimeError('faster-whisper missing: pip install ".[stt]"') from e
        # Whisper otherwise falls back to fetching a missing tokenizer remotely.
        local = _stt_model_path('faster-whisper', model, cache_dir)
        lazy_cpu = raw_whisper_cache is not None and device == 'cpu'
        self.raw_whisper_cache = (WhisperDecodeCache(Path(raw_whisper_cache), local, lazy_cpu=lazy_cpu)
                                  if raw_whisper_cache is not None else None)
        self.model = None
        self._model_factory = lambda: WhisperModel(
            str(local), device=device, compute_type='default', num_workers=1,
            download_root=str(cache_dir/'faster-whisper'), local_files_only=True,
        )
        if not lazy_cpu:
            self._load_model()
        self.language=None if language=='auto' else language
        self.japanese_detector=None
        self.japanese_probe_cache=None
        self._probe_factory = None
        if japanese_probe is not None:
            self._probe_factory = lambda: WhisperModel(
                str(japanese_probe), device='cpu', compute_type='float32', num_workers=1, local_files_only=True,
            )
            if not lazy_cpu:
                self._load_probe()
            from importlib.metadata import version

            try:
                pins = dict(japanese_probe_hashes or _japanese_probe_hashes(japanese_probe, cache_dir))
                versions = {pkg:version(pkg) for pkg in ('faster-whisper', 'ctranslate2', 'numpy')}
            except (OSError, LookupError):
                pass  # Run the detector directly if its cache identity cannot be established.
            else:
                self.japanese_probe_cache = JapaneseProbeCache(cache_dir/'japanese-probe-v2.sqlite3', [pins, versions])
    def _load_model(self):
        if self.model is None:
            _verify_stt_snapshot(self._batch_model_states or {})
            self.model = self._model_factory()
            _verify_stt_snapshot(self._batch_model_states or {})
            if self.raw_whisper_cache is not None:
                self.raw_whisper_cache.bind(self.model.model)
        return self.model

    def _load_probe(self):
        if self.japanese_detector is None:
            _verify_stt_snapshot(self._batch_model_states or {})
            detector = self._probe_factory()
            _verify_stt_snapshot(self._batch_model_states or {})
            if not detector.model.is_multilingual:
                raise ValueError('Japanese switch detection needs multilingual Whisper tiny')
            self.japanese_detector = detector
        return self.japanese_detector

    def detect_language(self, **kwargs):
        detector = self._load_model() if self._probe_factory is None else self._load_probe()
        return detector.detect_language(**kwargs)

    def __call__(self,samples):
        return self._transcribe(samples,False)
    def transcribe_context(self,samples):
        return self._transcribe(samples,True)
    def _transcribe(self,samples,words):
        if self.language==JAPANESE_CONTEXT_LANGUAGE:
            return transcribe_mixed(samples,self,self._decode,probe_cache=self.japanese_probe_cache)
        return self._decode(samples,language=self.language,words=words)
    def transcribe_source(self, read, source, links):
        return self._transcribe_source(read, source, links, words=False)

    @staticmethod
    def _decode_options(language, words):
        return dict(language=language, vad_filter=False, condition_on_previous_text=False, word_timestamps=words)

    def _source_options(self, *, words):
        if self.language != JAPANESE_CONTEXT_LANGUAGE:
            return self._decode_options(self.language, words)
        probe = self.japanese_probe_cache
        if self._probe_factory is not None and probe is None:
            return None
        return dict(
            mixed_context_version=JAPANESE_CONTEXT_VERSION if probe is None else TINY_JAPANESE_CONTEXT_VERSION,
            probe_identity=None if probe is None else probe.identity.hex(),
        )
    def cached_context_sources(self, sources):
        return self.cached_sources(sources, words=True)

    def cached_sources(self, sources, *, words=False):
        options = self._source_options(words=words)
        cache = self.raw_whisper_cache
        if options is None or cache is None:
            return {}
        return cache.read_source_ranges(sources, options)

    def transcribe_context_source(self, read, source, links):
        return self._transcribe_source(read, source, links, words=True)

    def _transcribe_source(self, read, source, links, *, words):
        if self.language != JAPANESE_CONTEXT_LANGUAGE:
            return self._decode(read, language=self.language, words=words, source=source, links=links)
        cache = self.raw_whisper_cache
        options = self._source_options(words=words)
        if cache is None or options is None:
            return self._transcribe(read(), words)
        # Mixed decoding produces word timings for both standalone and context
        # windows. Base and forced-Japanese decodes retain their PCM cache keys.
        return cache.rows(read, options, lambda audio, _: self._transcribe(audio, words),
                          source=source, links=links)

    def _decode(self,samples,*,language,words,source=None,links=None):
        options = self._decode_options(language, words)
        if self.raw_whisper_cache is None:
            return self._decode_rows(samples, options)
        if self.raw_whisper_cache.identity is None:
            self._load_model()
        return self.raw_whisper_cache.rows(samples, options, self._decode_rows, source=source, links=links)

    def _decode_rows(self, samples, options):
        segments,_=self._load_model().transcribe(samples, **options)
        words = options['word_timestamps']
        rows=[]
        for s in segments:
            if not math.isfinite(s.avg_logprob):raise ValueError('nonfinite Whisper log probability')
            row=dict(start=float(s.start),end=float(s.end),text=s.text,confidence=math.exp(min(0.,s.avg_logprob)),tags=[])
            if words:row['words']=[dict(start=float(w.start),end=float(w.end),text=w.word,confidence=float(w.probability)) for w in (s.words or [])]
            rows.append(row)
        return rows
    def close(self):
        self.japanese_detector=None
        self.model=None

class SenseVoiceSTT:
    _batch_model_states = None

    def __init__(self,model,device,cache_dir,language,*,raw_sensevoice_cache=None):
        if raw_sensevoice_cache is not None and device != 'cpu':
            raise ValueError('raw SenseVoice cache requires explicit CPU mode')
        factory = self._model_factory() if raw_sensevoice_cache is None else None
        self.local = _stt_model_path('sensevoice', model, cache_dir)
        self.device = device
        self.language = language
        self.model = None
        self.raw_cache = (SenseVoiceDecodeCache(Path(raw_sensevoice_cache), self.local)
                          if raw_sensevoice_cache is not None else None)
        if self.raw_cache is None:
            self._load_model(factory)

    @staticmethod
    def _model_factory():
        try:from funasr import AutoModel
        except ImportError as e:raise RuntimeError('SenseVoice missing: pip install ".[stt-sensevoice]" (funasr)') from e
        return AutoModel

    def _load_model(self, factory=None):
        if self.model is None:
            factory = factory or self._model_factory()
            device = self.device
            if device=='auto':
                import torch
                device='cuda:0' if torch.cuda.is_available() else 'cpu'
            elif device=='cuda':device='cuda:0'
            _verify_stt_snapshot(self._batch_model_states or {})
            self.model=factory(model=str(self.local),device=device,trust_remote_code=False,
                                 disable_update=True,local_files_only=True,vad_model=None,punc_model=None)
            _verify_stt_snapshot(self._batch_model_states or {})
        return self.model

    def __call__(self,samples):
        return self.transcribe_source(samples, None, None)

    def _decode_options(self):
        return dict(fs=16000, language=self.language, use_itn=True, batch_size_s=30)

    def cached_sources(self, sources):
        return self.raw_cache.read_source_ranges(sources, self._decode_options())

    def transcribe_source(self, samples, source, links):
        options = self._decode_options()
        if self.raw_cache is None:
            return self._decode_rows(samples, options)
        return self.raw_cache.rows(samples, options, self._decode_rows, source=source, links=links)

    def _decode_rows(self, samples, options):
        rows = self._load_model().generate(input=samples, cache={}, **options)
        if not isinstance(rows,list) or len(rows)!=1 or not isinstance(rows[0].get('text'),str):raise ValueError('unexpected SenseVoice result')
        raw=rows[0]['text'];tags=re.findall(r'<\|([^|<>]+)\|>',raw);text=re.sub(r'<\|[^|<>]+\|>','',raw)
        return [dict(start=0.,end=len(samples)/16000,text=text,confidence=None,tags=tags)]
    def close(self):self.model=None

def _standalone_source_windows(backend, cache, recipe, windows, read_clip, links):
    while batch := tuple(islice(windows, SOURCE_RANGE_READ_BATCH)):
        keys = {pair: (recipe, *pair) for pair in batch}
        identity = cache.source_identity() if len(batch) > 1 else None
        found = backend.cached_sources(keys) if identity is not None else {}
        for at, stop in batch:
            raw = found.pop((at, stop), None)
            # A miss can load a different Whisper compute identity. SenseVoice also
            # checks that its model files still match when consuming a cached result.
            if raw is None or cache.source_identity() != identity:
                raw = backend.transcribe_source(lambda: read_clip(at, stop), keys[at, stop], links)
            yield at, stop, raw


@contextmanager
def _offline_cache(folder):
    values=dict(HF_HOME=str(folder/'huggingface'),HF_HUB_CACHE=str(folder/'huggingface/hub'),HUGGINGFACE_HUB_CACHE=str(folder/'huggingface/hub'),TORCH_HOME=str(folder/'torch'),MODELSCOPE_CACHE=str(folder/'modelscope'),XDG_CACHE_HOME=str(folder/'xdg'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
    saved={k:os.environ.get(k) for k in values};os.environ.update(values)
    try:yield
    finally:
        for key,value in saved.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value

def screen_stt_segments(rows,start,end):
    """Keep source-relative rows; quarantine large overruns before rounding clamp.

    Returns accepted episode-relative segments and auditable review records.
    No phrase/length/confidence blacklist. Small100ms timing error may clip;
    larger excursions remain raw evidence and never become automatic goals.
    """
    if any(type(v) is not int for v in (start,end)) or not 0<=start<end:raise ValueError('invalid STT input window')
    if not isinstance(rows,list):raise ValueError('STT segments must be a list')
    result=[];review=[];limit=(end-start)/16000;tolerance=TIMESTAMP_GUARD['tolerance_ms']/1000
    for row in rows:
        if not isinstance(row,dict):raise ValueError('invalid STT segment')
        a,b=row['start'],row['end'];text=row['text'];confidence=row.get('confidence');tags=row.get('tags',[])
        if any(type(v) not in (float,int) or not math.isfinite(v) for v in (a,b)) or b<a:raise ValueError('invalid STT segment times')
        if not isinstance(text,str) or not isinstance(tags,list) or any(not isinstance(v,str) for v in tags):raise ValueError('invalid STT text/tags')
        if confidence is not None and (type(confidence) not in (float,int) or not math.isfinite(confidence) or not 0<=confidence<=1):raise ValueError('invalid STT confidence')
        if a < -tolerance or b > limit+tolerance:
            review.append(dict(window_start_sample=start,window_end_sample=end,reason='timestamp_out_of_input',raw_segment=dict(row)))
            continue
        a=max(0.,min(limit,a));b=max(0.,min(limit,b))
        begin=max(start/16000,min(end/16000,start/16000+a));finish=max(begin,min(end/16000,start/16000+b))
        if text.strip() and begin<finish:result.append(dict(start=begin,end=finish,text=text.strip(),confidence=confidence,tags=tags))
    return result,review

def context_recipe_from_manifest(manifest):
    """Recover the exact recipe fields included in the v3 cohort hash."""
    keys=('vad_backend','vad_config','vad_confirmation','stt_backend','model_name','language')
    if not all(key in manifest for key in keys):raise ValueError('incomplete context STT recipe')
    recipe={key:manifest[key] for key in keys}
    if 'stt_model_sha256' in manifest:
        pin = manifest['stt_model_sha256']
        if not isinstance(pin, str) or not re.fullmatch(r'[a-f0-9]{64}', pin):
            raise ValueError('invalid STT model digest')
        recipe['stt_model_sha256'] = pin
    version=manifest.get('japanese_context_version')
    probe=manifest.get('japanese_probe_sha256')
    if recipe['language']==JAPANESE_CONTEXT_LANGUAGE:
        if type(version) is not int or version not in (JAPANESE_CONTEXT_VERSION,TINY_JAPANESE_CONTEXT_VERSION):
            raise ValueError('invalid context STT Japanese recipe version')
        recipe['japanese_context_version']=version
        if version==TINY_JAPANESE_CONTEXT_VERSION:
            if not isinstance(probe,dict) or probe.keys()!=set(_JAPANESE_PROBE_FILES) or any(not isinstance(value,str) or not re.fullmatch(r'[0-9a-f]{64}',value) for value in probe.values()):
                raise ValueError('invalid context STT Japanese probe digests')
            recipe['japanese_probe_sha256']=probe
            return recipe
    elif 'japanese_context_version' in manifest:
        raise ValueError('unexpected context STT Japanese recipe')
    if 'japanese_probe_sha256' in manifest:
        raise ValueError('unexpected context STT Japanese probe digests')
    return recipe


def validate_single_manifest(manifest, *, eid, audio_relpath, checksum, confirmation):
    """Verify a single-file STT cache and recover its audited speech coverage."""
    required={'schema_version','episode_id','audio_relpath','audio_sha256','duration_ms','sample_rate','vad_backend','vad_config','stt_backend','model_name','language','status','speech_spans','segments','audio_samples','timestamp_guard','raw_windows','review_segments','vad_confirmation','vad_review_spans'}
    if not isinstance(manifest,dict) or not required.issubset(manifest):raise ValueError('incomplete existing STT manifest; use --overwrite')
    if manifest.get('schema_version')!='stt-batch-v2' or manifest.get('episode_id')!=eid or manifest.get('audio_relpath')!=audio_relpath or manifest.get('audio_sha256')!=checksum:raise ValueError('existing STT manifest/audio mismatch; use --overwrite')
    if manifest['vad_confirmation']!=confirmation:raise ValueError('VAD confirmation policy mismatch; use --overwrite')
    duration=manifest['duration_ms']
    size=manifest['audio_samples']
    if type(duration) is not int or duration<0 or type(size) is not int or size<0 or (size+15)//16!=duration or manifest.get('sample_rate')!=16000 or manifest.get('status') not in ('ok','silent','needs_review'):raise ValueError('invalid existing STT manifest')
    vad_reviews=validate_reviews(manifest['vad_review_spans'],size,enabled=confirmation is not None)
    spans=manifest.get('speech_spans')
    if not isinstance(spans,list) or any(not isinstance(s,dict) or set(s)!= {'start_ms','end_ms'} or any(type(v) is not int for v in s.values()) or not 0<=s['start_ms']<s['end_ms']<=duration for s in spans):raise ValueError('invalid existing VAD spans')
    if not isinstance(manifest.get('segments'),list) or (manifest['status']=='silent' and (spans or manifest['segments'])):raise ValueError('invalid silent manifest')
    if manifest['timestamp_guard']!=TIMESTAMP_GUARD or not isinstance(manifest['raw_windows'],list):raise ValueError('STT timestamp screening version mismatch; use --overwrite')
    segments=[];review=[];previous_stop=0
    for call in manifest['raw_windows']:
        if not isinstance(call,dict) or set(call)!={'start_sample','end_sample','segments'}:raise ValueError('invalid cached STT input window')
        a,b=call['start_sample'],call['end_sample']
        if type(a) is not int or type(b) is not int or not previous_stop<=a<b<=size or b-a>30*16000:raise ValueError('invalid cached STT input window')
        good,bad=screen_stt_segments(call['segments'],a,b);segments.extend(good);review.extend(bad);previous_stop=b
    status='needs_review' if review or vad_reviews else 'ok' if spans else 'silent'
    if segments!=manifest['segments'] or review!=manifest['review_segments'] or status!=manifest['status'] or (not spans and manifest['raw_windows']):raise ValueError('cached STT screening mismatch; use --overwrite')
    return spans,vad_reviews


@lru_cache(maxsize=1)
def _manifest_validation_revision():
    digest = hashlib.sha256(b'legamer-stt-validation-v1')
    for name in ('stt_batch.py', 'stt_context.py', 'stt_vad.py'):
        digest.update(hashlib.sha256(Path(__file__).with_name(name).read_bytes()).digest())
    return digest.digest()


_STT_VALIDATION_WRITE_BATCH = 32
_MIN_SINGLE_VALIDATION_RECEIPT_BYTES = 256 * 1024


@contextmanager
def _manifest_validation_session(path, *, enabled):
    if not enabled:
        yield None
        return
    revision = _manifest_validation_revision()
    table = 'validated_stt_v1'
    with vad_cache_session(path) as (lookup, _, write_many):
        pending = {}

        def flush():
            if pending:
                write_many(table, 'proof', ((scope, key, b'verified') for scope, key in pending.items()))
                pending.clear()

        def receipt(scope, evidence, *, remember=False):
            key = hashlib.sha256(revision + json.dumps(evidence, sort_keys=True).encode()).digest()
            if remember:
                pending[scope] = key
                if len(pending) >= _STT_VALIDATION_WRITE_BATCH:
                    flush()
                return
            if scope in pending:
                return pending[scope] == key
            try:
                return lookup(table, 'proof',
                              scope, key) == (b'verified', hashlib.sha256(key+b'verified').digest())
            except (OSError, sqlite3.Error):
                return False

        try:
            yield receipt
        finally:
            flush()


def _marker(root,eid,*,dry_run=False,catalog=None):
    validate_episode_id(eid)
    path=root/'meta/episodes'/f'{eid}.parquet'
    if path.is_symlink() or not path.is_file():raise ValueError('committed episode metadata required')
    if dry_run:return None  # Path planning only; native Parquet validation belongs to execution.
    read = catalog.read if catalog is not None else read_episode_marker
    row = read(path, invalid_message='invalid committed episode marker')
    meta=json.loads(row['meta_json']);start=meta['start_ns']
    if type(start) is not int or not 0<=start<2**63:raise ValueError('invalid episode_start_ns')
    return meta

def _safe_folder(root,name):
    folder=root/name
    if folder.resolve()!=folder:raise ValueError(f'{name} must not redirect outside its dataset location')
    return folder

def _protected_goals(root,eid):
    from ..dataset.voice_goals import has_protected_goals
    return has_protected_goals(root,eid)

def run_batch(dataset_root,*,episodes=None,vad_backend='silero',stt_backend='faster-whisper',model=None,language='ko',device='auto',cache_dir=DEFAULT_CACHE,vad_config=None,write_goals=False,hold_ms=15000,merge_gap_ms=1500,recognition_delay_ms=0,overwrite=False,dry_run=False,assume_video_clock=False,vad_factory=None,stt_factory=None,raw_whisper_cache=None,raw_sensevoice_cache=None):
    """Single writer/batch. Factories are optional test/library injection points.

    Existing manifests are reused only when the requested recipe matches.
    Missing cached models fail closed; provision weights separately. No cloud.
    """
    if vad_backend not in ('silero','energy') or stt_backend not in ('faster-whisper','sensevoice') or device not in ('auto','cuda','cpu'):raise ValueError('unknown local backend/device')
    if raw_whisper_cache is not None and (stt_backend != 'faster-whisper' or stt_factory is not None):
        raise ValueError('raw Whisper cache requires the built-in faster-whisper backend')
    if raw_sensevoice_cache is not None and (stt_backend != 'sensevoice' or device != 'cpu' or stt_factory is not None):
        raise ValueError('raw SenseVoice cache requires the built-in SenseVoice backend with explicit CPU mode')
    if language==JAPANESE_CONTEXT_LANGUAGE:
        if stt_backend!='faster-whisper':raise ValueError('ko-en-ja requires faster-whisper')
    elif not re.fullmatch(r'[a-z]{2,3}|auto',language):raise ValueError('language must be auto, ko-en-ja, or an ISO code')
    japanese_recipe={'japanese_context_version':JAPANESE_CONTEXT_VERSION} if language==JAPANESE_CONTEXT_LANGUAGE else {}
    if any(type(v) is not int or v<0 for v in (hold_ms,merge_gap_ms,recognition_delay_ms)):raise ValueError('nonnegative integer goal windows required')
    cfg=vad_config or VADConfig();confirmation=dict(VAD_CONFIRMATION) if vad_backend=='silero' and cfg.confirm_core else None;root=Path(dataset_root).resolve();cache=Path(cache_dir).resolve()
    if not root.is_dir():raise ValueError('dataset root must exist')
    audio=_safe_folder(root,'audio');goals=_safe_folder(root,'goals') if write_goals else root/'goals';model=model or ('large-v3-turbo' if stt_backend=='faster-whisper' else 'iic/SenseVoiceSmall')
    from ..dataset.mic_source import (microphone_archive, microphone_archive_hashes, microphone_clock_path,
                                      read_indexed_microphone_clock,
                                      read_microphone_clock, select_microphone_audio)
    ids=list(dict.fromkeys(episodes)) if episodes is not None else [p.stem for p in sorted((root/'meta/episodes').glob('*.parquet'))]
    # Windows Arrow/CTranslate2 DLLs conflict when Arrow is loaded first.
    # Keep module import, dry-run and injected backends free of this native preload.
    if stt_backend=='faster-whisper' and not dry_run and stt_factory is None:
        try:import ctranslate2
        except ImportError:pass  # FasterWhisperSTT retains its actionable dependency error.
    def initial_audio_digest(path):
        if path.suffix in ('.wav', '.flac'):
            return cached_audio_sha256(path)
        return _sha(path)

    planned=[];context_sources=[];decoded_pcm={}
    def read_audio(path, *, sample_range=None):
        if path in decoded_pcm:
            return _read_ffmpeg_pcm(decoded_pcm[path],sample_range)
        kwargs={'sample_range':sample_range} if sample_range is not None else {}
        if path.suffix=='.micref':kwargs['_archive_cache']=archive_cache
        if path.suffix == '.micref' or (path.suffix == '.flac' and sample_range is not None):
            kwargs['_flac_decoder'] = flac_decoder
        return read_mic_audio(path,**kwargs)
    with (episode_catalog(root, enabled=not dry_run) as catalog,
          microphone_archive_hashes(root) as archive_cache):
        for eid in ids:
            wav=select_microphone_audio(audio,eid)
            if wav is None and episodes is None:continue
            meta=_marker(root,eid,dry_run=dry_run,catalog=catalog);origin=meta['start_ns'] if meta else None
            out=audio/f'{eid}.stt.json';goal=goals/f'{eid}.parquet'
            if wav is None or out.is_symlink() or (write_goals and goal.is_symlink()):raise ValueError('regular microphone audio and sidecar paths required')
            samples=None
            protected=not dry_run and write_goals and overwrite and goal.exists() and _protected_goals(root,eid)
            if not dry_run:
                clock=microphone_clock_path(wav)
                if wav.suffix == '.micref':
                    mic_clock = read_indexed_microphone_clock(wav, origin, cache=archive_cache)
                else:
                    mic_clock = read_microphone_clock(clock, origin)
                if mic_clock is not None:
                    origin,samples=mic_clock
                elif write_goals and not protected and (overwrite or not goal.exists()) and not assume_video_clock:raise ValueError(f'{eid}: mic clock missing; verify the origin or explicitly use --assume-video-clock')
            planned.append((eid,origin,wav,out,goal))
            if samples is not None and stt_backend=='faster-whisper' and meta.get('task_type')=='window_capture' and isinstance(meta.get('session_epoch'),str) and meta['session_epoch']:
                context_sources.append(dict(eid=eid,epoch=meta['session_epoch'],origin=origin,samples=samples,audio=wav,clock=clock,marker=root/'meta/episodes'/f'{eid}.parquet',out=out))
    # The memo survives inventory. Any later miss uses a short-lived connection.
    if dry_run:return [dict(episode_id=eid,audio=str(wav),manifest=str(out),goals=str(goal) if write_goals else None,status='planned') for eid,_,wav,out,goal in planned]
    japanese_probe=None
    model_states = {}
    if planned and japanese_recipe and stt_factory is None:
        local_probe=cache/'whisper-tiny-live'
        if local_probe.exists():
            if any(not (local_probe/name).is_file() for name in _JAPANESE_PROBE_FILES):
                raise ValueError('incomplete local multilingual Whisper tiny probe model')
            japanese_probe=local_probe
            model_states.update((local_probe/name, _stt_model_stamp(local_probe/name))
                                for name in (*_JAPANESE_PROBE_FILES, *_JAPANESE_PROBE_OPTIONAL))
            japanese_recipe=dict(japanese_context_version=TINY_JAPANESE_CONTEXT_VERSION,
                                 japanese_probe_sha256=_japanese_probe_hashes(local_probe, cache))
            _verify_stt_snapshot(model_states)
    resolved_model = model
    model_recipe = {}
    expected_recipe = dict(vad_backend=vad_backend, vad_config=asdict(cfg), vad_confirmation=confirmation,
                           stt_backend=stt_backend, model_name=model, language=language, **japanese_recipe)

    def pin_model():
        nonlocal resolved_model
        if stt_factory is None and not model_recipe:
            local = _stt_model_path(stt_backend, model, cache)
            resolved_model = str(local)
            hashes = raw_whisper_cache if stt_backend == 'faster-whisper' else raw_sensevoice_cache
            model_recipe['stt_model_sha256'], transcript_states = _stt_snapshot(
                stt_backend, local, Path(hashes) if hashes is not None else cache)
            model_states.update(transcript_states)
        _verify_stt_snapshot(model_states)
        return model_recipe

    vad=None;stt=None;results=[]
    use_source_ranges = (device == 'cpu' and vad_factory is None
                         and (raw_whisper_cache is not None or raw_sensevoice_cache is not None))
    vad_cache = score_cache = None
    with ExitStack() as stack:
        pcm_files = stack.enter_context(ExitStack())
        flac_decoder = _MicFlacDecoder()
        stack.callback(flac_decoder.close)
        stack.enter_context(_offline_cache(cache))
        if vad_backend == 'silero' and vad_factory is None:
            database = cache/'vad-frame-scores-v1.sqlite3'
            lookup, write, _ = stack.enter_context(vad_cache_session(database, pair_scores=True))
            @lru_cache(maxsize=1)
            def silero_recipe():
                return _silero_cache_recipe(cfg)

            score_cache = VadScoreCache(silero_recipe, lookup=lookup, write=write)
            vad_cache = VadSpanCache(
                database, silero_recipe,
                lambda path: _seekable_mic_samples(path, archive_cache),
                confirmation=confirmation is not None, lookup=lookup, write=write,
            )
        staged = stack.enter_context(SpooledTemporaryFile(max_size=_CONTEXT_SPOOL_BYTES, mode='w+t',
                                                          dir=audio, encoding='utf8', newline='\n'))
        cached_audio_sha256 = stack.enter_context(cached_file_sha256_session(
            root, database_name='.episode-audio-hashes-v1.sqlite3',
        ))
        try:
            def remember_scores(path, checksum, size, key=None):
                values = getattr(vad, 'last_frame_scores', None)
                if score_cache is None or values is None or getattr(vad, 'timestamps_from_probs', None) is None:
                    return
                if key is None:
                    key = score_cache.key(_mic_source_recipe(path, checksum, size, archive_cache))
                if key is not None and _sha(path) == checksum:
                    score_cache.store(path, key, size, values)

            def detect(samples, path, checksum):
                nonlocal vad
                if not samples.any():return [],[]
                if vad is None:vad=vad_factory() if vad_factory else (EnergyVAD() if vad_backend=='energy' else SileroVAD())
                spans=_spans(vad(samples,cfg),len(samples))
                remember_scores(path, checksum, len(samples))
                reviews=validate_reviews(getattr(vad,'last_review_spans',[]),len(samples)) if confirmation else []
                return spans,reviews
            def detect_long(path,checksum,expected_size=None):
                nonlocal vad
                if score_cache is None:return None
                size=_seekable_mic_samples(path,archive_cache)
                score_key = None
                if size is not None:
                    if expected_size is not None and size != expected_size:
                        raise ValueError('recorded audio frame count mismatch')
                    score_key = score_cache.key(_mic_source_recipe(path, checksum, size, archive_cache))
                    scores = score_cache.load(path, score_key, size)
                    if scores is not None:
                        from silero_vad import utils_vad

                        reduce = getattr(utils_vad, 'get_speech_timestamps_from_probs', None)
                        if reduce is not None:
                            spans = [(s['start'], s['end']) for s in reduce(
                                scores, audio_length_samples=size, **SileroVAD._settings(cfg))]
                            reviews = []
                            if confirmation:
                                spans, reviews = confirm_spans(scores, spans, cfg.threshold)
                                reviews = validate_reviews(reviews, size)
                            return size, _spans(spans, size), reviews
                if expected_size is not None and expected_size < _LONG_VAD_SAMPLES:return None
                if size is None:
                    decoded=pcm_files.enter_context(_decode_ffmpeg_pcm(path,directory=audio))
                    decoded_pcm[path]=decoded
                    size=decoded[1]
                if expected_size is not None and size!=expected_size:
                    raise ValueError('recorded audio frame count mismatch')
                if size<_LONG_VAD_SAMPLES:return None

                def blocks_from(start):
                    for offset in range(start,size,_VAD_BLOCK_SAMPLES):
                        end=min(size,offset+_VAD_BLOCK_SAMPLES)
                        block=read_audio(path,sample_range=(offset,end))
                        if len(block)!=end-offset:raise ValueError('recorded audio frame count mismatch')
                        yield block

                for index,first in enumerate(blocks_from(0)):
                    if first.any():break
                else:
                    return size,[],[]

                if vad is None:vad=SileroVAD()
                if vad.timestamps_from_probs is None:return None

                def blocks():
                    if index:
                        # Preserve Silero state through leading silence without retaining its PCM.
                        import numpy as np
                        zero=np.zeros(_VAD_BLOCK_SAMPLES,dtype=first.dtype)
                        for _ in range(index):yield zero
                    yield first
                    yield from blocks_from((index+1)*_VAD_BLOCK_SAMPLES)

                spans=_spans(vad.detect_blocks(blocks(),size,cfg),size)
                if score_key is not None:
                    remember_scores(path, checksum, size, score_key)
                reviews=validate_reviews(vad.last_review_spans,size) if confirmation else []
                return size,spans,reviews

            def get_stt():
                nonlocal stt
                if stt is None:
                    _verify_stt_snapshot(model_states)
                    if stt_factory:
                        stt=stt_factory(model,device,cache,language)
                    elif stt_backend=='faster-whisper':
                        options = {}
                        if japanese_probe is not None:
                            options.update(japanese_probe=japanese_probe,
                                           japanese_probe_hashes=japanese_recipe['japanese_probe_sha256'])
                        if raw_whisper_cache is not None:
                            options['raw_whisper_cache'] = raw_whisper_cache
                        stt=FasterWhisperSTT(resolved_model,device,cache,language,**options)
                        if japanese_probe is not None and stt.japanese_probe_cache is not None:
                            stack.enter_context(stt.japanese_probe_cache.session())
                    else:
                        options = {} if raw_sensevoice_cache is None else {'raw_sensevoice_cache': raw_sensevoice_cache}
                        stt=SenseVoiceSTT(resolved_model,device,cache,language,**options)
                    _verify_stt_snapshot(model_states)
                    if stt_factory is None:
                        stt._batch_model_states = model_states
                    if raw_whisper_cache is not None:
                        stack.enter_context(stt.raw_whisper_cache.index.session())
                    elif raw_sensevoice_cache is not None:
                        stack.enter_context(stt.raw_cache.index.session())
                return stt
            context_results={};context_offsets={};groups={}
            for source in context_sources:groups.setdefault(source['epoch'],[]).append(source)
            context_groups=[group for group in groups.values() if len(group)>1]
            receipts = None
            if context_groups:
                from .stt_context import process_context_group,read_context_row,stage_context_row
                receipts = stack.enter_context(_manifest_validation_session(
                    audio/'.stt-validation.sqlite3', enabled=not overwrite
                ))
                recipe = expected_recipe | pin_model()
                for group in context_groups:
                    long_group=sum(source['samples'] for source in group)>=_LONG_CONTEXT_SPOOL_SAMPLES
                    context_results = process_context_group(
                        group, recipe=recipe, overwrite=overwrite, read_audio=read_audio,
                        detect=detect, detect_long=detect_long, get_stt=get_stt, screen=screen_stt_segments,
                        guard=TIMESTAMP_GUARD, _staged=staged if long_group else None, vad_cache=vad_cache,
                        reused_audio_digest=initial_audio_digest, _validation_receipt=receipts,
                        source_range_archives=archive_cache if use_source_ranges and raw_whisper_cache is not None else None,
                    )
                    pcm_files.close()
                    decoded_pcm.clear()
                    _verify_stt_snapshot(model_states)
                    # Complete every context check before publishing in episode order.
                    if long_group:
                        context_offsets.update(context_results)
                        context_results.clear()
                    elif len(context_groups)>1:
                        while context_results:
                            eid,(manifest,reused)=context_results.popitem()
                            context_offsets[eid]=stage_context_row(staged,manifest),reused
                            del manifest
            for eid,origin,wav,out,goal in planned:
                context_result=context_results.pop(eid,None)
                if eid in context_offsets:
                    offset,reused=context_offsets.pop(eid)
                    context_result=read_context_row(staged,offset),reused
                if context_result is not None:
                    manifest,reused=context_result
                    if wav.suffix=='.micref':microphone_archive(wav,cache=archive_cache)
                    _verify_stt_snapshot(model_states)
                    if not reused:write_json_atomic(out,manifest)
                else:
                    source_state = _file_state(wav) if use_source_ranges else None
                    archive_path = None
                    if use_source_ranges and wav.suffix == '.micref':
                        archive_path, _, _, _ = microphone_archive(wav, cache=archive_cache)
                        archive_state = _file_state(archive_path)
                    reused = out.exists() and not overwrite
                    checksum = initial_audio_digest(wav) if reused or overwrite else _sha(wav)
                    if reused:
                        content = out.read_bytes()
                        manifest = json.loads(content.decode('utf8'))
                        audio_relpath = f'audio/{wav.name}'
                        evidence = None
                        if len(content) >= _MIN_SINGLE_VALIDATION_RECEIPT_BYTES:
                            if receipts is None:
                                receipts = stack.enter_context(_manifest_validation_session(
                                    audio/'.stt-validation.sqlite3', enabled=True
                                ))
                            evidence = (hashlib.sha256(content).hexdigest(), audio_relpath,
                                        checksum, confirmation, TIMESTAMP_GUARD)
                        del content
                        scope = f'single:{eid}'
                        if evidence is None or not receipts(scope, evidence):
                            validate_single_manifest(manifest, eid=eid, audio_relpath=audio_relpath,
                                                     checksum=checksum, confirmation=confirmation)
                            if evidence is not None:
                                receipts(scope, evidence, remember=True)
                        if (manifest.get('language')==JAPANESE_CONTEXT_LANGUAGE)!=(language==JAPANESE_CONTEXT_LANGUAGE):raise ValueError('cached Japanese context mode mismatch; use --overwrite')
                        if any(manifest.get(k)!=v for k,v in japanese_recipe.items()):raise ValueError('cached Japanese context recipe mismatch; use --overwrite')
                        recorded_recipe = context_recipe_from_manifest(manifest)
                        if any(recorded_recipe.get(key) != value for key, value in expected_recipe.items()):
                            raise ValueError('existing STT model or recipe mismatch; use --overwrite')
                        if manifest['raw_windows']:
                            if stt_factory is None and 'stt_model_sha256' not in recorded_recipe:
                                raise ValueError('existing STT manifest has no model digest; use --overwrite')
                            if recorded_recipe != (expected_recipe | pin_model()):
                                raise ValueError('existing STT model or recipe mismatch; use --overwrite')
                    else:
                        cached_vad = vad_cache.load(wav, checksum) if vad_cache is not None else None
                        if cached_vad is not None:
                            size, spans, vad_reviews = cached_vad
                            samples = None
                        elif (long_result := detect_long(wav,checksum)) is None:
                            samples=read_audio(wav);size=len(samples)
                            spans,vad_reviews=detect(samples,wav,checksum)
                        else:
                            samples=None
                            size,spans,vad_reviews=long_result
                        source_recipe = (_mic_source_recipe(wav, checksum, size, archive_cache)
                                         if use_source_ranges and spans and wav not in decoded_pcm else None)
                        source_links = []

                        def read_clip(at, stop):
                            nonlocal samples
                            if samples is None and cached_vad is not None and size < _LONG_VAD_SAMPLES:
                                samples = read_audio(wav)
                                if len(samples) != size:
                                    raise ValueError('recorded audio frame count mismatch')
                            if samples is None:
                                return read_audio(wav, sample_range=(at, stop))
                            return samples[at:stop]

                        single_model_recipe = pin_model() if spans else {}
                        duration=(size+15)//16
                        segments=[];review=[];raw_windows=[]
                        windows = ((at, min(end, at+30*16000)) for start, end in spans
                                   for at in range(start, end, 30*16000))
                        if source_recipe is None:
                            decoded = ((at, stop, get_stt()(read_clip(at, stop))) for at, stop in windows)
                        else:
                            backend = get_stt()
                            cache = backend.raw_whisper_cache if raw_whisper_cache is not None else backend.raw_cache
                            decoded = _standalone_source_windows(backend, cache, source_recipe, windows, read_clip, source_links)
                        for at, stop, raw in decoded:
                            good,bad=screen_stt_segments(raw,at,stop)
                            segments.extend(good);review.extend(bad);raw_windows.append(dict(start_sample=at,end_sample=stop,segments=raw))
                        manifest=dict(schema_version='stt-batch-v2',episode_id=eid,audio_relpath=f'audio/{wav.name}',audio_sha256=checksum,duration_ms=duration,audio_samples=size,sample_rate=16000,vad_backend=vad_backend,vad_config=asdict(cfg),vad_confirmation=confirmation,vad_review_spans=vad_reviews,stt_backend=stt_backend,model_name=model,language=language,**single_model_recipe,**japanese_recipe,status='needs_review' if review or vad_reviews else 'ok' if spans else 'silent',speech_spans=[dict(start_ms=a//16,end_ms=(b+15)//16) for a,b in spans],segments=segments,timestamp_guard=dict(TIMESTAMP_GUARD),raw_windows=raw_windows,review_segments=review)
                        del samples
                        if _sha(wav) != checksum or (source_recipe is not None and _file_state(wav) != source_state):
                            raise ValueError('microphone source changed during transcription')
                        if wav.suffix=='.micref':microphone_archive(wav,cache=archive_cache)
                        if source_recipe is not None and archive_path is not None and _file_state(archive_path) != archive_state:
                            raise ValueError('microphone archive changed during transcription')
                        _verify_stt_snapshot(model_states)
                        if source_links:
                            raw_cache = (stt.raw_whisper_cache if stt_backend == 'faster-whisper' else stt.raw_cache)
                            raw_cache.publish_source_ranges(source_links)
                        if vad_cache is not None and cached_vad is None:
                            vad_cache.store(wav, checksum, size, spans, vad_reviews)
                        pcm_files.close()
                        decoded_pcm.clear()
                        write_json_atomic(out,manifest)
                goal_status='not_requested'
                if write_goals:
                    if goal.exists() and not overwrite:goal_status='skipped_existing'
                    elif goal.exists() and _protected_goals(root,eid):goal_status='skipped_protected'
                    else:
                        from ..dataset.voice_goals import align_transcript_to_goals,write_episode_goals
                        rows=align_transcript_to_goals(manifest,episode_id=eid,episode_start_ns=origin,hold_ms=hold_ms,merge_gap_ms=merge_gap_ms,recognition_delay_ms=recognition_delay_ms,audio_relpath=f'audio/{wav.name}')
                        _verify_stt_snapshot(model_states)
                        model_pin = manifest.get('stt_model_sha256')
                        probe_pins = manifest.get('japanese_probe_sha256')
                        if model_pin and probe_pins:
                            model_pin = hashlib.sha256(json.dumps(
                                [model_pin, probe_pins], sort_keys=True,
                            ).encode()).hexdigest()
                        write_episode_goals(root,eid,rows,model_sha256=model_pin)
                        goal_status='written'
                results.append(dict(episode_id=eid,status='skipped_existing' if reused else manifest['status'],manifest=str(out),goals=goal_status,review_count=len(manifest['review_segments'])+len(manifest['vad_review_spans'])))
        finally:
            try:
                if stt is not None:stt.close()
            finally:
                if vad is not None:vad.close()
                gc.collect()
    return results

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--episode',action='append')
    p.add_argument('--vad-backend',choices=('silero','energy'),default='silero');p.add_argument('--stt-backend',choices=('faster-whisper','sensevoice'),default='faster-whisper')
    p.add_argument('--model');p.add_argument('--language',default='ko',help='ISO code, auto, or ko-en-ja for Japanese switch context in faster-whisper');p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto');p.add_argument('--cache-dir',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--vad-threshold',type=float,default=.38);p.add_argument('--min-speech-ms',type=int,default=180);p.add_argument('--min-silence-ms',type=int,default=700);p.add_argument('--speech-pad-ms',type=int,default=275);p.add_argument('--raw-vad',action='store_true',help='Diagnostic baseline: disable temporal VAD confirmation; permits sparse-noise STT calls')
    p.add_argument('--write-goals',action='store_true');p.add_argument('--hold-ms',type=int,default=15000);p.add_argument('--merge-gap-ms',type=int,default=1500)
    p.add_argument('--recognition-delay-ms',type=int,default=0,help='estimated delay after complete speech before the goal becomes available')
    p.add_argument('--raw-sensevoice-cache',type=Path,help='Private local directory for reusable pre-filter CPU SenseVoice transcripts')
    p.add_argument('--raw-whisper-cache',type=Path,help='Private local directory for reusable pre-filter Whisper transcripts')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--skip-existing',action='store_true',default=True);mode.add_argument('--overwrite',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--assume-video-clock',action='store_true',help='Explicitly use episode start only when mic clock is absent')
    a=p.parse_args(argv)
    try:
        result=run_batch(a.dataset_root,episodes=a.episode,vad_backend=a.vad_backend,stt_backend=a.stt_backend,model=a.model,language=a.language,device=a.device,cache_dir=a.cache_dir,vad_config=VADConfig(a.vad_threshold,a.min_speech_ms,a.min_silence_ms,a.speech_pad_ms,not a.raw_vad),write_goals=a.write_goals,hold_ms=a.hold_ms,merge_gap_ms=a.merge_gap_ms,recognition_delay_ms=a.recognition_delay_ms,overwrite=a.overwrite,dry_run=a.dry_run,assume_video_clock=a.assume_video_clock,raw_whisper_cache=a.raw_whisper_cache,raw_sensevoice_cache=a.raw_sensevoice_cache)
    except (ValueError,OSError,RuntimeError,wave.Error,EOFError,KeyError) as e:p.exit(2,f'STT batch failed: {e}\n')
    print(json.dumps(result,ensure_ascii=False));return 0

if __name__=='__main__':raise SystemExit(main())
