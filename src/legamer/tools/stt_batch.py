"""Sequential local mic FLAC/WAV -> VAD -> STT -> optional existing goal timeline.

No model/audio/ML imports, downloads or device allocation at import/dry-run.
Backends operate on mono16k float arrays; VAD returns sample-index pairs and
STT returns clip-relative second segments. Injectable factories own close().
"""
from contextlib import contextmanager
from dataclasses import dataclass,asdict
from pathlib import Path
from uuid import uuid4
import argparse,gc,hashlib,json,math,os,re,wave

DEFAULT_CACHE=Path('E:/AI-Assets/stt_models')

@dataclass(frozen=True)
class VADConfig:
    threshold:float=.38
    min_speech_ms:int=180
    min_silence_ms:int=700
    speech_pad_ms:int=275
    def __post_init__(self):
        if type(self.threshold) not in (int,float) or not math.isfinite(self.threshold) or not 0<self.threshold<1:raise ValueError('VAD threshold must be in(0,1)')
        for name,lo,hi in (('min_speech_ms',1,30000),('min_silence_ms',1,30000),('speech_pad_ms',0,5000)):
            value=getattr(self,name)
            if type(value) is not int or not lo<=value<=hi:raise ValueError(f'{name} must be integer{lo}..{hi}')

def _sha(path):
    value=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):value.update(block)
    return value.hexdigest()

def read_mic_wav(path):
    import numpy as np
    with wave.open(str(path),'rb') as wav:
        if (wav.getframerate(),wav.getnchannels(),wav.getsampwidth(),wav.getcomptype())!=(16000,1,2,'NONE'):raise ValueError('mic WAV must be16kHz mono PCM16; resample explicitly before STT')
        count=wav.getnframes();raw=wav.readframes(count)
    if len(raw)!=count*2:raise ValueError('truncated mic WAV')
    samples=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768.
    if not np.isfinite(samples).all():raise ValueError('nonfinite mic samples')
    return samples

def read_mic_audio(path):
    """New FLAC clips plus the strict legacy PCM16 WAV reader."""
    path=Path(path)
    if path.suffix.lower()=='.wav':return read_mic_wav(path)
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
        for pos in range(0,len(samples),320):
            part=samples[pos:pos+320];rms=float(np.sqrt(np.mean(part*part)))
            score=max(0.,min(1.,(20*math.log10(max(rms,1e-6))+60)/60))
            if score>=cfg.threshold:
                if start is None:start=pos
                last=min(pos+320,len(samples))
            if start is not None and (pos+320-last>=cfg.min_silence_ms*16 or pos+320>=len(samples)):
                if last-start>=cfg.min_speech_ms*16:spans.append((start-cfg.speech_pad_ms*16,last+cfg.speech_pad_ms*16))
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
        spans=self.timestamps(torch.from_numpy(samples),self.model,sampling_rate=16000,threshold=cfg.threshold,min_speech_duration_ms=cfg.min_speech_ms,min_silence_duration_ms=cfg.min_silence_ms,speech_pad_ms=cfg.speech_pad_ms,return_seconds=False)
        return [(int(s['start']),int(s['end'])) for s in spans]
    def close(self):self.model=None

class FasterWhisperSTT:
    def __init__(self,model,device,cache_dir,language):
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
    def __call__(self,samples):
        segments,_=self.model.transcribe(samples,language=self.language,vad_filter=False,condition_on_previous_text=False)
        rows=[]
        for s in segments:
            if not math.isfinite(s.avg_logprob):raise ValueError('nonfinite Whisper log probability')
            rows.append(dict(start=s.start,end=s.end,text=s.text,confidence=math.exp(min(0.,s.avg_logprob)),tags=[]))
        return rows
    def close(self):self.model=None

class SenseVoiceSTT:
    def __init__(self,model,device,cache_dir,language):
        try:from funasr import AutoModel
        except ImportError as e:raise RuntimeError('SenseVoice missing: pip install ".[stt-sensevoice]" (funasr)') from e
        local=Path(model)
        if not local.is_dir():local=cache_dir/'sensevoice'/model.replace('/','--')
        if not local.is_dir() or any(not (local/n).is_file() for n in ('config.yaml','model.pt','tokens.json')):raise ValueError(f'complete offline SenseVoice snapshot required at {local}; no automatic download')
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

def _segments(rows,start,end):
    result=[];limit=(end-start)/16000
    for row in rows:
        a,b=row['start'],row['end'];text=row['text'];confidence=row.get('confidence');tags=row.get('tags',[])
        if any(type(v) not in (float,int) or not math.isfinite(v) for v in (a,b)) or b<a:raise ValueError('invalid STT segment times')
        if not isinstance(text,str) or not isinstance(tags,list) or any(not isinstance(v,str) for v in tags):raise ValueError('invalid STT text/tags')
        if confidence is not None and (type(confidence) not in (float,int) or not math.isfinite(confidence) or not 0<=confidence<=1):raise ValueError('invalid STT confidence')
        a=max(0.,min(limit,a));b=max(0.,min(limit,b))
        begin=max(start/16000,min(end/16000,start/16000+a));finish=max(begin,min(end/16000,start/16000+b))
        if text.strip() and begin<finish:result.append(dict(start=begin,end=finish,text=text.strip(),confidence=confidence,tags=tags))
    return result

def _marker(root,eid,*,dry_run=False):
    if not isinstance(eid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',eid):raise ValueError('unsafe episode ID')
    path=root/'meta/episodes'/f'{eid}.parquet'
    if path.is_symlink() or not path.is_file():raise ValueError('committed episode metadata required')
    if dry_run:return None  # Path planning only; native Parquet validation belongs to execution.
    import pyarrow.parquet as pq
    rows=pq.read_table(path).to_pylist()
    if len(rows)!=1 or rows[0].get('episode_id')!=eid or rows[0].get('finalized') is not True:raise ValueError('invalid committed episode marker')
    meta=json.loads(rows[0]['meta_json']);start=meta['start_ns']
    if type(start) is not int or not 0<=start<2**63:raise ValueError('invalid episode_start_ns')
    return start

def _safe_folder(root,name):
    folder=root/name
    if folder.resolve()!=folder:raise ValueError(f'{name} must not redirect outside its dataset location')
    return folder

def _atomic_manifest(path,value):
    temp=path.parent/f'.{path.stem}-{uuid4().hex}.tmp'
    try:
        with temp.open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()

def _protected_goals(root,eid):
    from ..dataset.voice_goals import read_episode_goals
    return any(row['source']!='voice_whisper' for row in read_episode_goals(root,eid))

def run_batch(dataset_root,*,episodes=None,vad_backend='silero',stt_backend='faster-whisper',model=None,language='ko',device='auto',cache_dir=DEFAULT_CACHE,vad_config=None,write_goals=False,hold_ms=15000,merge_gap_ms=1500,overwrite=False,dry_run=False,assume_video_clock=False,vad_factory=None,stt_factory=None):
    """Single writer/batch. Factories are optional test/library injection points.

    Existing manifests reuse their recorded recipe; --overwrite reruns it.
    Missing cached models fail closed; provision weights separately. No cloud.
    """
    if vad_backend not in ('silero','energy') or stt_backend not in ('faster-whisper','sensevoice') or device not in ('auto','cuda','cpu'):raise ValueError('unknown local backend/device')
    if not re.fullmatch(r'[a-z]{2,3}|auto',language):raise ValueError('language must be auto or ISO code')
    if any(type(v) is not int or v<0 for v in (hold_ms,merge_gap_ms)):raise ValueError('nonnegative integer goal windows required')
    cfg=vad_config or VADConfig();root=Path(dataset_root).resolve();cache=Path(cache_dir).resolve()
    if not root.is_dir():raise ValueError('dataset root must exist')
    audio=_safe_folder(root,'audio');goals=_safe_folder(root,'goals') if write_goals else root/'goals';model=model or ('large-v3-turbo' if stt_backend=='faster-whisper' else 'iic/SenseVoiceSmall')
    ids=list(dict.fromkeys(episodes)) if episodes is not None else [p.stem for p in sorted((root/'meta/episodes').glob('*.parquet')) if any((audio/f'{p.stem}{ext}').is_file() for ext in ('.flac','.wav'))]
    # Windows Arrow/CTranslate2 DLLs conflict when Arrow is loaded first.
    # Keep module import, dry-run and injected backends free of this native preload.
    if stt_backend=='faster-whisper' and not dry_run and stt_factory is None:
        try:import ctranslate2
        except ImportError:pass  # FasterWhisperSTT retains its actionable dependency error.
    planned=[]
    for eid in ids:
        origin=_marker(root,eid,dry_run=dry_run);flac=audio/f'{eid}.flac';wav=flac if flac.exists() or flac.is_symlink() else audio/f'{eid}.wav';out=audio/f'{eid}.stt.json';goal=goals/f'{eid}.parquet'
        if wav.is_symlink() or out.is_symlink() or (write_goals and goal.is_symlink()) or not wav.is_file():raise ValueError('regular microphone audio and sidecar paths required')
        protected=not dry_run and write_goals and overwrite and goal.exists() and _protected_goals(root,eid)
        if write_goals and not protected and (overwrite or not goal.exists()) and not dry_run:
            clock=wav.with_suffix('.json')
            if clock.exists():
                if clock.is_symlink():raise ValueError('invalid mic clock path')
                info=json.loads(clock.read_text(encoding='utf8'));actual=info['audio_start_ns']
                if info.get('format')!='legamer-mic-v1' or info.get('video_start_ns')!=origin or type(actual) is not int or not max(0,origin-62500)<=actual<2**63:raise ValueError('mic/episode clock mismatch')
                origin=actual
            elif not assume_video_clock:raise ValueError(f'{eid}: mic clock missing; verify the origin or explicitly use --assume-video-clock')
        planned.append((eid,origin,wav,out,goal))
    if dry_run:return [dict(episode_id=eid,audio=str(wav),manifest=str(out),goals=str(goal) if write_goals else None,status='planned') for eid,_,wav,out,goal in planned]
    vad=None;stt=None;results=[]
    with _offline_cache(cache):
        try:
            for eid,origin,wav,out,goal in planned:
                checksum=_sha(wav);reused=out.exists() and not overwrite
                if reused:
                    manifest=json.loads(out.read_text(encoding='utf8'))
                    required={'schema_version','episode_id','audio_relpath','audio_sha256','duration_ms','sample_rate','vad_backend','vad_config','stt_backend','model_name','language','status','speech_spans','segments'}
                    if not isinstance(manifest,dict) or not required.issubset(manifest):raise ValueError('incomplete existing STT manifest; use --overwrite')
                    if manifest.get('schema_version')!='stt-batch-v1' or manifest.get('episode_id')!=eid or manifest.get('audio_relpath')!=f'audio/{wav.name}' or manifest.get('audio_sha256')!=checksum:raise ValueError('existing STT manifest/audio mismatch; use --overwrite')
                    duration=manifest['duration_ms']
                    if type(duration) is not int or duration<0 or manifest.get('sample_rate')!=16000 or manifest.get('status') not in ('ok','silent'):raise ValueError('invalid existing STT manifest')
                    spans=manifest.get('speech_spans')
                    if not isinstance(spans,list) or any(not isinstance(s,dict) or set(s)!= {'start_ms','end_ms'} or any(type(v) is not int for v in s.values()) or not 0<=s['start_ms']<s['end_ms']<=duration for s in spans):raise ValueError('invalid existing VAD spans')
                    if not isinstance(manifest.get('segments'),list) or (manifest['status']=='silent' and (spans or manifest['segments'])):raise ValueError('invalid silent manifest')
                    segments=_segments(manifest['segments'],0,duration*16)
                    if segments!=manifest['segments']:raise ValueError('invalid existing STT segments')
                else:
                    samples=read_mic_audio(wav);size=len(samples);duration=(size+15)//16;spans=[]
                    if size and bool((samples!=0).any()):
                        if vad is None:vad=vad_factory() if vad_factory else (EnergyVAD() if vad_backend=='energy' else SileroVAD())
                        spans=_spans(vad(samples,cfg),size)
                    segments=[]
                    for start,end in spans:
                        for at in range(start,end,30*16000):
                            stop=min(end,at+30*16000)
                            if stt is None:stt=stt_factory(model,device,cache,language) if stt_factory else (FasterWhisperSTT if stt_backend=='faster-whisper' else SenseVoiceSTT)(model,device,cache,language)
                            segments.extend(_segments(stt(samples[at:stop]),at,stop))
                    manifest=dict(schema_version='stt-batch-v1',episode_id=eid,audio_relpath=f'audio/{wav.name}',audio_sha256=checksum,duration_ms=duration,sample_rate=16000,vad_backend=vad_backend,vad_config=asdict(cfg),stt_backend=stt_backend,model_name=model,language=language,status='ok' if spans else 'silent',speech_spans=[dict(start_ms=a//16,end_ms=(b+15)//16) for a,b in spans],segments=segments)
                    _atomic_manifest(out,manifest)
                goal_status='not_requested'
                if write_goals:
                    if goal.exists() and not overwrite:goal_status='skipped_existing'
                    elif goal.exists() and _protected_goals(root,eid):goal_status='skipped_protected'
                    else:
                        from ..dataset.voice_goals import align_transcript_to_goals,write_episode_goals
                        rows=align_transcript_to_goals(manifest,episode_id=eid,episode_start_ns=origin,hold_ms=hold_ms,merge_gap_ms=merge_gap_ms,audio_relpath=f'audio/{wav.name}')
                        write_episode_goals(root,eid,rows);goal_status='written'
                results.append(dict(episode_id=eid,status='skipped_existing' if reused else manifest['status'],manifest=str(out),goals=goal_status))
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
    p.add_argument('--model');p.add_argument('--language',default='ko');p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto');p.add_argument('--cache-dir',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--vad-threshold',type=float,default=.38);p.add_argument('--min-speech-ms',type=int,default=180);p.add_argument('--min-silence-ms',type=int,default=700);p.add_argument('--speech-pad-ms',type=int,default=275)
    p.add_argument('--write-goals',action='store_true');p.add_argument('--hold-ms',type=int,default=15000);p.add_argument('--merge-gap-ms',type=int,default=1500)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--skip-existing',action='store_true',default=True);mode.add_argument('--overwrite',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--assume-video-clock',action='store_true',help='Explicitly use episode start only when mic clock is absent')
    a=p.parse_args(argv)
    try:
        result=run_batch(a.dataset_root,episodes=a.episode,vad_backend=a.vad_backend,stt_backend=a.stt_backend,model=a.model,language=a.language,device=a.device,cache_dir=a.cache_dir,vad_config=VADConfig(a.vad_threshold,a.min_speech_ms,a.min_silence_ms,a.speech_pad_ms),write_goals=a.write_goals,hold_ms=a.hold_ms,merge_gap_ms=a.merge_gap_ms,overwrite=a.overwrite,dry_run=a.dry_run,assume_video_clock=a.assume_video_clock)
    except (ValueError,OSError,RuntimeError,wave.Error,EOFError,KeyError) as e:p.exit(2,f'STT batch failed: {e}\n')
    print(json.dumps(result,ensure_ascii=False));return 0

if __name__=='__main__':raise SystemExit(main())
