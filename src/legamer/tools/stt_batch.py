"""Sequential local mic FLAC/WAV -> VAD -> STT -> optional existing goal timeline.

No model/audio/ML imports, downloads or device allocation at import/dry-run.
Backends operate on mono16k float arrays; VAD returns sample-index pairs and
STT returns clip-relative second segments. Injectable factories own close().
"""
from contextlib import contextmanager
from dataclasses import dataclass,asdict
from pathlib import Path
import argparse,gc,hashlib,json,math,os,re,wave
from ..core.atomic_json import write_json_atomic
from ..core.episode_id import validate_episode_id
from ..dataset.episode_marker import read_episode_marker
from .stt_vad import VAD_CONFIRMATION,confirm_spans,validate_reviews
from .stt_japanese import LANGUAGE as JAPANESE_CONTEXT_LANGUAGE,RECIPE_VERSION as JAPANESE_CONTEXT_VERSION,transcribe_mixed

DEFAULT_CACHE=Path('E:/AI-Assets/stt_models')
TIMESTAMP_GUARD={'version':1,'tolerance_ms':100}
TINY_JAPANESE_CONTEXT_VERSION=3
_JAPANESE_PROBE_FILES=('model.bin','config.json','tokenizer.json')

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

def read_mic_audio(path, *, sample_range=None):
    """Decode microphone float32 PCM, optionally a half-open sample range."""
    path=Path(path)
    if path.suffix.lower()=='.wav':return read_mic_wav(path,sample_range=sample_range)
    if path.suffix.lower()=='.flac':
        try:
            import soundfile as sf
        except ImportError:
            sf=None
        if sf is not None:
            with sf.SoundFile(str(path)) as audio:
                if (audio.format,audio.subtype,audio.samplerate,audio.channels)==('FLAC','PCM_16',16000,1):
                    start,stop=(0,audio.frames) if sample_range is None else sample_range
                    if not 0<=start<=stop<=audio.frames:raise ValueError('microphone audio range exceeds source')
                    if start:audio.seek(start)
                    samples=audio.read(stop-start,dtype='float32')
                    if len(samples)!=stop-start:raise ValueError('truncated decoded microphone audio')
                    return samples
    import subprocess
    import numpy as np
    from ..dataset.video import ffmpeg_path,_NO_WINDOW
    result=subprocess.run([ffmpeg_path(),'-hide_banner','-loglevel','error','-xerror','-i',str(path),'-map','0:a:0','-ar','16000','-ac','1','-f','f32le','pipe:1'],
                          capture_output=True,timeout=120,stdin=subprocess.DEVNULL,
                          **_NO_WINDOW)
    if result.returncode:raise RuntimeError('FLAC decoding failed: '+result.stderr.decode('utf-8',errors='replace')[-600:])
    if len(result.stdout)%4:raise ValueError('truncated decoded microphone audio')
    samples=np.frombuffer(result.stdout,dtype='<f4').copy()
    if not np.isfinite(samples).all():raise ValueError('nonfinite mic samples')
    if sample_range is not None:
        start,stop=sample_range
        if not 0<=start<=stop<=len(samples):raise ValueError('microphone audio range exceeds source')
        return samples[start:stop].copy()
    return samples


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
        self.model=load_silero_vad();self.timestamps=get_speech_timestamps
    def __call__(self,samples,cfg):
        import torch
        self.last_review_spans=[];probs=[];model=self.model
        # Capture the same public timestamps pass, without a second model run
        # or depending on a newly introduced private segmentation helper.
        class Probe:
            def reset_states(self):model.reset_states()
            def __call__(self,chunk,rate):
                value=model(chunk,rate);probs.append(float(value.item()));return value
        spans=self.timestamps(torch.from_numpy(samples),Probe() if cfg.confirm_core else model,sampling_rate=16000,threshold=cfg.threshold,min_speech_duration_ms=cfg.min_speech_ms,min_silence_duration_ms=cfg.min_silence_ms,speech_pad_ms=cfg.speech_pad_ms,return_seconds=False)
        if cfg.confirm_core and len(probs)!=(len(samples)+511)//512:raise RuntimeError('Silero VAD frame layout changed; expected contiguous512-sample windows')
        spans=[(int(s['start']),int(s['end'])) for s in spans]
        if cfg.confirm_core:spans,self.last_review_spans=confirm_spans(probs,spans,cfg.threshold)
        return spans
    def close(self):self.model=None

class FasterWhisperSTT:
    def __init__(self,model,device,cache_dir,language,*,japanese_probe=None):
        try:
            from faster_whisper import WhisperModel
            from faster_whisper.utils import download_model
        except ImportError as e:raise RuntimeError('faster-whisper missing: pip install ".[stt]"') from e
        local=Path(model)
        if not local.is_dir():local=Path(download_model(model,local_files_only=True,cache_dir=str(cache_dir/'faster-whisper')))
        # Whisper otherwise falls back to fetching a missing tokenizer remotely.
        if any(not (local/name).is_file() for name in ('model.bin','config.json','tokenizer.json')):raise ValueError('incomplete local faster-whisper model; provision model.bin/config.json/tokenizer.json first')
        self.model=WhisperModel(str(local),device=device,compute_type='default',num_workers=1,download_root=str(cache_dir/'faster-whisper'),local_files_only=True)
        self.language=None if language=='auto' else language
        self.japanese_detector=None
        if japanese_probe is not None:
            self.japanese_detector=WhisperModel(str(japanese_probe),device='cpu',compute_type='float32',
                                                num_workers=1,local_files_only=True)
            if not self.japanese_detector.model.is_multilingual:
                raise ValueError('Japanese switch detection needs multilingual Whisper tiny')
    def __call__(self,samples):
        return self._transcribe(samples,False)
    def transcribe_context(self,samples):
        return self._transcribe(samples,True)
    def _transcribe(self,samples,words):
        if self.language==JAPANESE_CONTEXT_LANGUAGE:
            detector=self.japanese_detector if self.japanese_detector is not None else self.model
            return transcribe_mixed(samples,detector,self._decode)
        return self._decode(samples,language=self.language,words=words)
    def _decode(self,samples,*,language,words):
        segments,_=self.model.transcribe(samples,language=language,vad_filter=False,condition_on_previous_text=False,word_timestamps=words)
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
    def __init__(self,model,device,cache_dir,language):
        try:from funasr import AutoModel
        except ImportError as e:raise RuntimeError('SenseVoice missing: pip install ".[stt-sensevoice]" (funasr)') from e
        local=Path(model)
        if not local.is_dir():local=cache_dir/'sensevoice'/model.replace('/','--')
        required=('config.yaml','configuration.json','model.pt','am.mvn','chn_jpn_yue_eng_ko_spectok.bpe.model')
        if not local.is_dir() or any(not (local/n).is_file() for n in required):raise ValueError(f'complete offline SenseVoice snapshot required at {local}; no automatic download')
        if device=='auto':
            import torch
            device='cuda:0' if torch.cuda.is_available() else 'cpu'
        elif device=='cuda':device='cuda:0'
        self.model=AutoModel(model=str(local.resolve()),device=device,trust_remote_code=False,disable_update=True,local_files_only=True,vad_model=None,punc_model=None)
        self.language=language
    def __call__(self,samples):
        rows=self.model.generate(input=samples,fs=16000,cache={},language=self.language,use_itn=True,batch_size_s=30)
        if not isinstance(rows,list) or len(rows)!=1 or not isinstance(rows[0].get('text'),str):raise ValueError('unexpected SenseVoice result')
        raw=rows[0]['text'];tags=re.findall(r'<\|([^|<>]+)\|>',raw);text=re.sub(r'<\|[^|<>]+\|>','',raw)
        return [dict(start=0.,end=len(samples)/16000,text=text,confidence=None,tags=tags)]
    def close(self):self.model=None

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


def _marker(root,eid,*,dry_run=False):
    validate_episode_id(eid)
    path=root/'meta/episodes'/f'{eid}.parquet'
    if path.is_symlink() or not path.is_file():raise ValueError('committed episode metadata required')
    if dry_run:return None  # Path planning only; native Parquet validation belongs to execution.
    row = read_episode_marker(path, invalid_message='invalid committed episode marker')
    meta=json.loads(row['meta_json']);start=meta['start_ns']
    if type(start) is not int or not 0<=start<2**63:raise ValueError('invalid episode_start_ns')
    return meta

def _safe_folder(root,name):
    folder=root/name
    if folder.resolve()!=folder:raise ValueError(f'{name} must not redirect outside its dataset location')
    return folder

def _protected_goals(root,eid):
    from ..dataset.voice_goals import read_episode_goals
    return any(row['source']!='voice_whisper' for row in read_episode_goals(root,eid))

def run_batch(dataset_root,*,episodes=None,vad_backend='silero',stt_backend='faster-whisper',model=None,language='ko',device='auto',cache_dir=DEFAULT_CACHE,vad_config=None,write_goals=False,hold_ms=15000,merge_gap_ms=1500,overwrite=False,dry_run=False,assume_video_clock=False,vad_factory=None,stt_factory=None):
    """Single writer/batch. Factories are optional test/library injection points.

    Existing manifests reuse their recorded recipe; --overwrite reruns it.
    Missing cached models fail closed; provision weights separately. No cloud.
    """
    if vad_backend not in ('silero','energy') or stt_backend not in ('faster-whisper','sensevoice') or device not in ('auto','cuda','cpu'):raise ValueError('unknown local backend/device')
    if language==JAPANESE_CONTEXT_LANGUAGE:
        if stt_backend!='faster-whisper':raise ValueError('ko-en-ja requires faster-whisper')
    elif not re.fullmatch(r'[a-z]{2,3}|auto',language):raise ValueError('language must be auto, ko-en-ja, or an ISO code')
    japanese_recipe={'japanese_context_version':JAPANESE_CONTEXT_VERSION} if language==JAPANESE_CONTEXT_LANGUAGE else {}
    if any(type(v) is not int or v<0 for v in (hold_ms,merge_gap_ms)):raise ValueError('nonnegative integer goal windows required')
    cfg=vad_config or VADConfig();confirmation=dict(VAD_CONFIRMATION) if vad_backend=='silero' and cfg.confirm_core else None;root=Path(dataset_root).resolve();cache=Path(cache_dir).resolve()
    if not root.is_dir():raise ValueError('dataset root must exist')
    audio=_safe_folder(root,'audio');goals=_safe_folder(root,'goals') if write_goals else root/'goals';model=model or ('large-v3-turbo' if stt_backend=='faster-whisper' else 'iic/SenseVoiceSmall')
    from ..dataset.mic_source import select_microphone_audio, read_microphone_clock
    ids=list(dict.fromkeys(episodes)) if episodes is not None else [p.stem for p in sorted((root/'meta/episodes').glob('*.parquet'))]
    # Windows Arrow/CTranslate2 DLLs conflict when Arrow is loaded first.
    # Keep module import, dry-run and injected backends free of this native preload.
    if stt_backend=='faster-whisper' and not dry_run and stt_factory is None:
        try:import ctranslate2
        except ImportError:pass  # FasterWhisperSTT retains its actionable dependency error.
    planned=[];context_sources=[]
    for eid in ids:
        wav=select_microphone_audio(audio,eid)
        if wav is None and episodes is None:continue
        meta=_marker(root,eid,dry_run=dry_run);origin=meta['start_ns'] if meta else None
        out=audio/f'{eid}.stt.json';goal=goals/f'{eid}.parquet'
        if wav is None or out.is_symlink() or (write_goals and goal.is_symlink()):raise ValueError('regular microphone audio and sidecar paths required')
        samples=None
        protected=not dry_run and write_goals and overwrite and goal.exists() and _protected_goals(root,eid)
        if not dry_run:
            clock=wav.with_suffix('.json')
            mic_clock=read_microphone_clock(clock,origin)
            if mic_clock is not None:
                origin,samples=mic_clock
            elif write_goals and not protected and (overwrite or not goal.exists()) and not assume_video_clock:raise ValueError(f'{eid}: mic clock missing; verify the origin or explicitly use --assume-video-clock')
        planned.append((eid,origin,wav,out,goal))
        if samples is not None and stt_backend=='faster-whisper' and meta.get('task_type')=='window_capture' and isinstance(meta.get('session_epoch'),str) and meta['session_epoch']:
            context_sources.append(dict(eid=eid,epoch=meta['session_epoch'],origin=origin,samples=samples,audio=wav,clock=clock,marker=root/'meta/episodes'/f'{eid}.parquet',out=out))
    if dry_run:return [dict(episode_id=eid,audio=str(wav),manifest=str(out),goals=str(goal) if write_goals else None,status='planned') for eid,_,wav,out,goal in planned]
    japanese_probe=None
    if planned and japanese_recipe and stt_factory is None:
        local_probe=cache/'whisper-tiny-live'
        if local_probe.exists():
            files=_JAPANESE_PROBE_FILES
            if any(not (local_probe/name).is_file() for name in files):
                raise ValueError('incomplete local multilingual Whisper tiny probe model')
            japanese_probe=local_probe
            japanese_recipe=dict(japanese_context_version=TINY_JAPANESE_CONTEXT_VERSION,
                                 japanese_probe_sha256={name:_sha(local_probe/name) for name in files})
    vad=None;stt=None;results=[]
    with _offline_cache(cache):
        try:
            def detect(samples):
                nonlocal vad
                if not samples.any():return [],[]
                if vad is None:vad=vad_factory() if vad_factory else (EnergyVAD() if vad_backend=='energy' else SileroVAD())
                spans=_spans(vad(samples,cfg),len(samples))
                reviews=validate_reviews(getattr(vad,'last_review_spans',[]),len(samples)) if confirmation else []
                return spans,reviews
            def get_stt():
                nonlocal stt
                if stt is None:
                    if stt_factory:
                        stt=stt_factory(model,device,cache,language)
                    elif stt_backend=='faster-whisper':
                        stt=FasterWhisperSTT(model,device,cache,language,**({'japanese_probe':japanese_probe} if japanese_probe is not None else {}))
                    else:
                        stt=SenseVoiceSTT(model,device,cache,language)
                return stt
            context_results={};groups={}
            for source in context_sources:groups.setdefault(source['epoch'],[]).append(source)
            if any(len(group)>1 for group in groups.values()):
                from .stt_context import process_context_group
                recipe=dict(vad_backend=vad_backend,vad_config=asdict(cfg),vad_confirmation=confirmation,stt_backend=stt_backend,model_name=model,language=language,**japanese_recipe)
                for group in groups.values():
                    if len(group)>1:context_results.update(process_context_group(group,recipe=recipe,overwrite=overwrite,read_audio=read_mic_audio,detect=detect,get_stt=get_stt,screen=screen_stt_segments,guard=TIMESTAMP_GUARD))
            for eid,origin,wav,out,goal in planned:
                if eid in context_results:
                    manifest,reused=context_results[eid]
                    if not reused:write_json_atomic(out,manifest)
                else:
                    checksum=_sha(wav);reused=out.exists() and not overwrite
                    if reused:
                        manifest=json.loads(out.read_text(encoding='utf8'))
                        validate_single_manifest(manifest,eid=eid,audio_relpath=f'audio/{wav.name}',checksum=checksum,confirmation=confirmation)
                        if (manifest.get('language')==JAPANESE_CONTEXT_LANGUAGE)!=(language==JAPANESE_CONTEXT_LANGUAGE):raise ValueError('cached Japanese context mode mismatch; use --overwrite')
                        if any(manifest.get(k)!=v for k,v in japanese_recipe.items()):raise ValueError('cached Japanese context recipe mismatch; use --overwrite')
                    else:
                        samples=read_mic_audio(wav);size=len(samples);duration=(size+15)//16;spans=[]
                        spans,vad_reviews=detect(samples)
                        segments=[];review=[];raw_windows=[]
                        for start,end in spans:
                            for at in range(start,end,30*16000):
                                stop=min(end,at+30*16000)
                                raw=get_stt()(samples[at:stop]);good,bad=screen_stt_segments(raw,at,stop)
                                segments.extend(good);review.extend(bad);raw_windows.append(dict(start_sample=at,end_sample=stop,segments=raw))
                        manifest=dict(schema_version='stt-batch-v2',episode_id=eid,audio_relpath=f'audio/{wav.name}',audio_sha256=checksum,duration_ms=duration,audio_samples=size,sample_rate=16000,vad_backend=vad_backend,vad_config=asdict(cfg),vad_confirmation=confirmation,vad_review_spans=vad_reviews,stt_backend=stt_backend,model_name=model,language=language,**japanese_recipe,status='needs_review' if review or vad_reviews else 'ok' if spans else 'silent',speech_spans=[dict(start_ms=a//16,end_ms=(b+15)//16) for a,b in spans],segments=segments,timestamp_guard=dict(TIMESTAMP_GUARD),raw_windows=raw_windows,review_segments=review)
                        if _sha(wav) != checksum:
                            raise ValueError('microphone source changed during transcription')
                        write_json_atomic(out,manifest)
                goal_status='not_requested'
                if write_goals:
                    if goal.exists() and not overwrite:goal_status='skipped_existing'
                    elif goal.exists() and _protected_goals(root,eid):goal_status='skipped_protected'
                    else:
                        from ..dataset.voice_goals import align_transcript_to_goals,write_episode_goals
                        rows=align_transcript_to_goals(manifest,episode_id=eid,episode_start_ns=origin,hold_ms=hold_ms,merge_gap_ms=merge_gap_ms,audio_relpath=f'audio/{wav.name}')
                        write_episode_goals(root,eid,rows);goal_status='written'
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
    mode=p.add_mutually_exclusive_group();mode.add_argument('--skip-existing',action='store_true',default=True);mode.add_argument('--overwrite',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--assume-video-clock',action='store_true',help='Explicitly use episode start only when mic clock is absent')
    a=p.parse_args(argv)
    try:
        result=run_batch(a.dataset_root,episodes=a.episode,vad_backend=a.vad_backend,stt_backend=a.stt_backend,model=a.model,language=a.language,device=a.device,cache_dir=a.cache_dir,vad_config=VADConfig(a.vad_threshold,a.min_speech_ms,a.min_silence_ms,a.speech_pad_ms,not a.raw_vad),write_goals=a.write_goals,hold_ms=a.hold_ms,merge_gap_ms=a.merge_gap_ms,overwrite=a.overwrite,dry_run=a.dry_run,assume_video_clock=a.assume_video_clock)
    except (ValueError,OSError,RuntimeError,wave.Error,EOFError,KeyError) as e:p.exit(2,f'STT batch failed: {e}\n')
    print(json.dumps(result,ensure_ascii=False));return 0

if __name__=='__main__':raise SystemExit(main())
