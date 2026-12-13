"""Real PCM/Parquet paths with fake speech models; never network or GPU."""
from pathlib import Path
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

def test_mixed_language_batch_binds_tiny_to_probes_and_cache(tmp_path,monkeypatch):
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
        model=SimpleNamespace(is_multilingual=True)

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
    run_batch(tmp_path,**options)
    assert [call for call in calls if call[0]=='detect']==[('detect',tiny.name)]*2
    assert [call for call in calls if call[0]=='transcribe']==[('transcribe',turbo.name)]*2
    manifest=json.loads((tmp_path/'audio/e.stt.json').read_text(encoding='utf8'))
    assert manifest['japanese_context_version']==3
    assert set(manifest['japanese_probe_sha256'])=={'model.bin','config.json','tokenizer.json'}
    calls.clear()
    run_batch(tmp_path,**options)
    assert calls==[]
    (tiny/'model.bin').write_text('another detector')
    with pytest.raises(ValueError,match='Japanese context recipe mismatch'):
        run_batch(tmp_path,**options)
    assert calls==[]


def test_real_pcm_offset_clamp_goals_and_single_load(tmp_path):
    from legamer.dataset.voice_goals import read_episode_goals
    data=np.full(32000,6000,dtype='<i2');episode(tmp_path,samples=data);episode(tmp_path,'two',data)
    (tmp_path/'audio/e.json').write_text(json.dumps(dict(format='legamer-mic-v1',video_start_ns=1_000_000_000,audio_start_ns=1_200_000_000)))
    vad=VAD();stt=STT();loads=[]
    def load(*args):loads.append(args);return stt
    result=run_batch(tmp_path,vad_factory=lambda:vad,stt_factory=load,write_goals=True,merge_gap_ms=0,hold_ms=0)
    assert len(result)==2 and vad.calls==2 and len(loads)==1 and vad.closed and stt.closed
    m=json.loads((tmp_path/'audio/e.stt.json').read_text(encoding='utf8'))
    assert m['speech_spans']==[dict(start_ms=0,end_ms=500),dict(start_ms=1000,end_ms=2000)]
    assert [(x['start'],x['end']) for x in m['segments']]==[(0.,.5),(1.,2.)]
    assert [len(x) for x in stt.clips]==[8000,16000,8000,16000]
    rows=read_episode_goals(tmp_path,'e');assert rows[0]['start_ns']==1_200_000_000 and rows[1]['start_ns']==2_200_000_000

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

def test_audio_replaced_during_transcription_refuses_publication(tmp_path):
    wav = episode(tmp_path, samples=np.ones(32000, dtype='<i2'))

    class ReplacedAudio(STT):
        def __call__(self, samples):
            wav.write_bytes(wav.read_bytes() + b'changed')
            return super().__call__(samples)

    with pytest.raises(ValueError, match='source changed during transcription'):
        run_batch(tmp_path, vad_factory=VAD, stt_factory=lambda *args: ReplacedAudio())
    assert not (tmp_path / 'audio/e.stt.json').exists()


def test_missing_dependency_actionable(tmp_path,monkeypatch):
    from legamer.tools.stt_batch import SileroVAD,FasterWhisperSTT,SenseVoiceSTT
    original=builtins.__import__
    def blocked(name,*a,**kw):
        if name in ('silero_vad','faster_whisper','funasr'):raise ImportError(name)
        return original(name,*a,**kw)
    monkeypatch.setattr(builtins,'__import__',blocked)
    for invoke in (SileroVAD,lambda:FasterWhisperSTT('m','cpu',tmp_path,'ko'),lambda:SenseVoiceSTT('m','cpu',tmp_path,'ko')):
        with pytest.raises(RuntimeError,match='pip install'):invoke()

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
    assert run_batch(tmp_path)[0]['status']=='skipped_existing'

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
assert mod.main(['--dataset-root',sys.argv[1],'--device','cpu','--vad-backend','energy'])==0
assert events[0]=='native' and 'arrow' in events and 'model' in events,events
'''
    p=subprocess.run([sys.executable,'-B','-c',code,str(tmp_path)],capture_output=True,text=True,timeout=30)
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
