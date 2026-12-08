"""Real lossless audio files; fake capture/model sources, no live devices."""
import json,os,subprocess,wave
from pathlib import Path
import numpy as np
import pytest
from legamer.dataset.video import ffmpeg_path
from legamer.runtime.voice_capture import RecordingAudioSidecar
from legamer.runtime.game_audio import ProcessGameAudio


def decode(path,width=2):
    fmt={1:'u8',2:'s16le',3:'s24le',4:'s32le'}[width]
    result=subprocess.run([ffmpeg_path(),'-hide_banner','-loglevel','error','-i',str(path),'-f',fmt,'-acodec','pcm_'+fmt,'pipe:1'],capture_output=True,check=True,
                          **({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}))
    return result.stdout


def marker(root,eid):
    path=root/'meta/episodes'/f'{eid}.parquet';path.parent.mkdir(parents=True,exist_ok=True);path.touch()


class Mic:
    def __init__(self,data):self.data=data
    def start(self):pass
    def stop(self):pass
    def read_pcm16(self):data=self.data;self.data=b'';return data


def test_mic_flac_exact_pcm_and_compression(tmp_path):
    data=(np.sin(np.arange(32000)*.07)*9000).astype('<i2').tobytes();marker(tmp_path,'e')
    audio=RecordingAudioSidecar(Mic(data),spool_dir=tmp_path/'spool',clock=lambda:0,background=False)
    try:
        audio.pump();dest=audio.commit(tmp_path,'e',start_ns=0,end_ns=2_000_000_000)
        assert dest.suffix=='.flac' and decode(dest)==data
        assert dest.stat().st_size<len(data)+44
        info=json.loads(dest.with_suffix('.json').read_text());assert info['codec']=='flac' and info['file']=='e.flac' and info['frames']==32000
    finally:audio.discard()


@pytest.mark.parametrize('width',[1,2,3,4])
def test_game_native_pcm_roundtrip_and_success_cleanup(tmp_path,width):
    # Full-width signed values, including low bits of32-bit samples: no24-bit truncation.
    values=[((i*1234567)%(1<<(8*width-1)))-(1<<(8*width-2)) for i in range(16000)]
    raw=bytes((i%256 for i in range(16000))) if width==1 else b''.join(v.to_bytes(width,'little',signed=True) for v in values)
    class Capture:
        def __init__(self,**kw):self.path=kw['output_path']
        def start(self):pass
        def stop(self):
            with wave.open(self.path,'wb') as out:out.setnchannels(2);out.setsampwidth(width);out.setframerate(8000);out.writeframes(raw)
    game=ProcessGameAudio(42,tmp_path,lambda:0,capture_factory=Capture);marker(tmp_path,'e')
    game.finish([('e',0,1_000_000_000)]);dest=tmp_path/'game_audio/e.flac'
    assert decode(dest,width)==raw and not game.path.exists()
    info=json.loads(dest.with_suffix('.json').read_text());assert (info['channels'],info['sample_width'],info['sample_rate'],info['codec'],info['file'])==(2,width,8000,'flac','e.flac')


def test_game_compression_smaller_than_wav(tmp_path):
    raw=b'\x01\x00'*48000
    class Capture:
        def __init__(self,**kw):self.path=kw['output_path']
        def start(self):pass
        def stop(self):
            with wave.open(self.path,'wb') as out:out.setnchannels(1);out.setsampwidth(2);out.setframerate(48000);out.writeframes(raw)
    game=ProcessGameAudio(42,tmp_path,lambda:0,capture_factory=Capture);marker(tmp_path,'e');game.finish([('e',0,1_000_000_000)])
    assert (tmp_path/'game_audio/e.flac').stat().st_size<len(raw)+44


def test_encoder_failure_cleans_temp_keeps_game_raw_and_no_wav_fallback(tmp_path,monkeypatch):
    import legamer.runtime.game_audio as mod
    class Capture:
        def __init__(self,**kw):self.path=kw['output_path']
        def start(self):pass
        def stop(self):
            with wave.open(self.path,'wb') as out:out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(b'\1\0'*16000)
    game=ProcessGameAudio(42,tmp_path,lambda:0,capture_factory=Capture);marker(tmp_path,'e')
    original=subprocess.run
    def fail(args,**kw):
        if '-c:a' in args:return subprocess.CompletedProcess(args,1,stderr=b'fixture failure')
        return original(args,**kw)
    monkeypatch.setattr(subprocess,'run',fail)
    with pytest.raises(RuntimeError,match='FLAC'):game.finish([('e',0,1_000_000_000)])
    assert game.path.is_file() and not (game.folder/'e.flac').exists() and not (game.folder/'e.wav').exists() and not list(game.folder.glob('*.tmp.flac'))


def test_stt_mixed_flac_preferred_legacy_wav_retained(tmp_path):
    from test_stt_batch import episode,VAD,STT
    from legamer.tools.stt_batch import run_batch
    pcm=np.full(32000,6000,dtype='<i2');wav=episode(tmp_path,'both',pcm);episode(tmp_path,'legacy',pcm)
    subprocess.run([ffmpeg_path(),'-hide_banner','-loglevel','error','-i',str(wav),'-c:a','flac',str(wav.with_suffix('.flac'))],check=True,
                   **({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}))
    plans=run_batch(tmp_path,dry_run=True);assert len(plans)==2 and plans[0]['audio'].endswith('both.flac')
    result=run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT(),write_goals=True)
    assert len(result)==2 and json.loads((tmp_path/'audio/both.stt.json').read_text())['audio_relpath']=='audio/both.flac'
    assert json.loads((tmp_path/'audio/legacy.stt.json').read_text())['audio_relpath']=='audio/legacy.wav'
    assert wav.is_file()


def test_partial_game_commit_error_preserves_raw_and_first_clip(tmp_path,monkeypatch):
    raw=b'\1\0'*32000
    class Capture:
        def __init__(self,**kw):self.path=kw['output_path']
        def start(self):pass
        def stop(self):
            with wave.open(self.path,'wb') as out:out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(raw)
    game=ProcessGameAudio(42,tmp_path,lambda:0,capture_factory=Capture)
    for eid in ('one','two'):marker(tmp_path,eid)
    original=subprocess.run;encodes=[]
    def run(args,**kwargs):
        if '-c:a' in args:
            encodes.append(args)
            if len(encodes)==2:return subprocess.CompletedProcess(args,1,stderr=b'fixture second failure')
        return original(args,**kwargs)
    monkeypatch.setattr(subprocess,'run',run)
    with pytest.raises(RuntimeError,match='FLAC'):game.finish([('one',0,1_000_000_000),('two',1_000_000_000,2_000_000_000)])
    assert game.path.is_file() and (game.folder/'one.json').is_file() and (game.folder/'one.flac').is_file()
    assert not (game.folder/'two.flac').exists() and not (game.folder/'two.json').exists()


def test_mic_encode_and_flac_decode_are_headless_and_failure_retains_pcm(tmp_path,monkeypatch):
    from legamer.tools.stt_batch import read_mic_audio
    marker(tmp_path,'e');marker(tmp_path,'bad');audio=RecordingAudioSidecar(Mic(b'\1\0'*16000),spool_dir=tmp_path/'spool',clock=lambda:0,background=False)
    original=subprocess.run;calls=[]
    def run(args,**kwargs):
        calls.append((args,kwargs))
        if '-c:a' in args and 'bad-' in args[-1]:return subprocess.CompletedProcess(args,1,stderr=b'fixture failure')
        return original(args,**kwargs)
    monkeypatch.setattr(subprocess,'run',run)
    try:
        audio.pump();p=audio.commit(tmp_path,'e',start_ns=0,end_ns=1_000_000_000)
        assert len(read_mic_audio(p))==16000
        with pytest.raises(RuntimeError,match='FLAC'):audio.commit(tmp_path,'bad',start_ns=0,end_ns=1_000_000_000)
        assert audio.path.is_file() and not list((tmp_path/'audio').glob('*.tmp.flac')) and not (tmp_path/'audio/bad.wav').exists()
        if os.name=='nt':assert all(kw.get('creationflags',0)&subprocess.CREATE_NO_WINDOW for _,kw in calls)
    finally:audio.discard()
    assert audio.path.is_file() and audio.closed


def test_success_exit_with_reduced_precision_is_rejected(tmp_path,monkeypatch):
    from legamer.runtime.voice_capture import encode_pcm_flac
    ff=ffmpeg_path()
    def fake(args,**kwargs):
        stream=(8000<<44)|(23<<36)|1 #mono24-bit output for32-bit input
        Path(args[-1]).write_bytes(b'fLaC'+b'\x80\x00\x00\x22'+b'\0'*10+stream.to_bytes(8,'big')+b'\0'*16)
        return subprocess.CompletedProcess(args,0,stderr=b'')
    monkeypatch.setattr(subprocess,'run',fake)
    with pytest.raises(RuntimeError,match='changed PCM'):encode_pcm_flac(b'\1\0\0\0',tmp_path/'wrong.flac',sample_rate=8000,channels=1,sample_width=4,ffmpeg=ff)
    assert not list(tmp_path.glob('*.flac'))


def test_truncated_native_game_spool_is_retained(tmp_path):
    class Capture:
        def __init__(self,**kw):self.path=Path(kw['output_path'])
        def start(self):pass
        def stop(self):
            with wave.open(str(self.path),'wb') as out:out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(b'\1\0'*16000)
            self.path.write_bytes(self.path.read_bytes()[:-100])
    game=ProcessGameAudio(42,tmp_path,lambda:0,capture_factory=Capture);marker(tmp_path,'e')
    with pytest.raises(RuntimeError,match='truncated'):game.finish([('e',0,1_000_000_000)])
    assert game.path.is_file() and not (game.folder/'e.flac').exists()


def test_offline_alignment_prefers_flac_and_uses_audio_clock(tmp_path,monkeypatch,capsys):
    import runpy,sys
    from test_step9f_quality_feedback import record
    from legamer.dataset.voice_goals import read_episode_goals
    root=tmp_path/'data';eid=record(root);audio=root/'audio';audio.mkdir()
    (audio/f'{eid}.flac').write_bytes(b'not-decoded-by-JSON-importer')
    (audio/f'{eid}.wav').write_bytes(b'legacy')
    (audio/f'{eid}.json').write_text(json.dumps(dict(audio_start_ns=900_000_000)))
    transcript=tmp_path/'transcript.json';transcript.write_text(json.dumps(dict(segments=[dict(start=.5,end=1.,text='go')])) )
    monkeypatch.setattr(sys,'argv',['align','--dataset-root',str(root),'--episode-id',eid,'--transcript-json',str(transcript)])
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/align_voice_goals.py'),run_name='__main__')
    rows=read_episode_goals(root,eid);assert rows[0]['start_ns']==1_400_000_000 and rows[0]['audio_relpath']==f'audio/{eid}.flac'


def test_missing_encoder_is_unavailable_before_mic_source_start(tmp_path,monkeypatch):
    import legamer.dataset.video as mod
    class Source:
        def start(self):pytest.fail('encoder unavailable must prevent source start')
    monkeypatch.setattr(mod,'ffmpeg_path',lambda p:(_ for _ in ()).throw(RuntimeError('missing fixture encoder')))
    with pytest.raises(OSError,match='FLAC encoder unavailable'):RecordingAudioSidecar(Source(),spool_dir=tmp_path/'spool')
    assert not (tmp_path/'spool').exists()


def test_no_game_segment_coverage_retains_unexported_raw(tmp_path):
    class Capture:
        def __init__(self,**kw):self.path=Path(kw['output_path'])
        def start(self):pass
        def stop(self):
            with wave.open(str(self.path),'wb') as out:out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(b'\1\0'*1600)
    game=ProcessGameAudio(42,tmp_path,lambda:0,capture_factory=Capture);marker(tmp_path,'e')
    game.finish([('e',2_000_000_000,3_000_000_000)])
    assert game.path.is_file() and not (game.folder/'e.flac').exists()


@pytest.mark.parametrize('failure',['source','empty','marker'])
def test_any_commit_failure_keeps_pcm_and_clock_after_close(tmp_path,failure):
    data=b'\1\0'*1600 if failure!='empty' else b''
    audio=RecordingAudioSidecar(Mic(data),spool_dir=tmp_path/'spool',clock=lambda:123,background=False)
    audio.pump()
    if failure!='marker':marker(tmp_path,'e')
    if failure=='source':audio.error=OSError('fixture WinMM overrun')
    with pytest.raises((RuntimeError,ValueError)):audio.commit(tmp_path,'e',start_ns=123,end_ns=100_000_123)
    audio.close()
    info=json.loads(audio.meta_path.read_text());assert info==dict(format='legamer-mic-spool-v1',origin_ns=123,sample_rate=16000,channels=1,sample_width=2)
    assert audio.path.read_bytes()==data and audio.closed


@pytest.mark.parametrize('mode',['multipart','json'])
def test_explicit_http_flac_upload_uses_matching_content_type(tmp_path,monkeypatch,mode):
    import io
    import legamer.runtime.voice_override as mod
    path=tmp_path/'utterance.flac';path.write_bytes(b'fLaCfixture');requests=[]
    class Opener:
        def open(self,request,timeout):requests.append(request);return io.BytesIO(b'{"text":"ok"}')
    monkeypatch.setattr(mod,'build_opener',lambda *args:Opener())
    assert mod.HttpTranscriptProvider('http://127.0.0.1:9999/stt',mode=mode).transcribe_wav(path)['text']=='ok'
    body=requests[0].data
    if mode=='json':assert json.loads(body)['format']=='flac'
    else:assert b'filename="utterance.flac"' in body and b'Content-Type: audio/flac' in body
