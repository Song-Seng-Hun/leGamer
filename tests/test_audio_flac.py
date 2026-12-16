"""Real lossless audio files; fake capture/model sources, no live devices."""
import json,os,subprocess,wave
from pathlib import Path
import numpy as np
import pytest
from legamer.dataset.video import ffmpeg_path
from legamer.runtime.voice_capture import RecordingAudioSidecar
from legamer.runtime.game_audio import ProcessGameAudio


def decode(path,width=2):
    fmt={1:'u8',2:'s16le',3:'s24le',4:'s32le','float32':'f32le'}[width]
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


def test_mic_block_recovery_detects_last_sample_and_truncated_spool(tmp_path,monkeypatch):
    import soundfile as sf
    from legamer.runtime import voice_capture

    monkeypatch.setattr(voice_capture, 'PCM_BLOCK_BYTES', 8)
    samples = np.arange(16, dtype='<i2')
    marker(tmp_path,'e')
    origin = 50_000_000
    audio = RecordingAudioSidecar(Mic(samples.tobytes()),spool_dir=tmp_path/'spool',
                                  clock=lambda:origin,background=False)
    try:
        audio.pump()
        crop = dict(start_ns=origin + 125_001, end_ns=origin + 1_125_001)
        dest = audio.commit(tmp_path,'e',**crop)
        assert decode(dest) == samples[2:].tobytes()
        meta = json.loads(dest.with_suffix('.json').read_text())
        assert (meta['frames'],meta['short_tail_samples'],meta['audio_start_ns']) == (14,2,origin + 125_000)
        assert audio.commit(tmp_path,'e',replay=True,**crop) == dest
        tampered = samples[2:].copy()
        tampered[-1] += 1
        sf.write(dest,tampered,16000,subtype='PCM_16')
        with pytest.raises(ValueError,match='PCM does not match'):
            audio.commit(tmp_path,'e',replay=True,**crop)
        assert audio.path.is_file() and dest.is_file()
        marker(tmp_path,'truncated')
        with audio.path.open('r+b') as raw:
            raw.truncate(30)
        with pytest.raises(RuntimeError,match='truncated microphone spool'):
            audio.commit(tmp_path,'truncated',**crop)
        assert audio.path.stat().st_size == 30 and audio.meta_path.is_file()
        assert not list(dest.parent.glob('*truncated*'))
    finally:
        audio.discard()


@pytest.mark.parametrize('width',[1,2,3,4])
def test_game_native_pcm_roundtrip_and_success_cleanup(tmp_path,width,monkeypatch):
    from legamer.runtime import game_audio
    monkeypatch.setattr(game_audio,'PCM_BLOCK_BYTES',4096)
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


@pytest.mark.parametrize('truncated',[False,True])
def test_game_wasapi_float32_waveex_preserves_exact_frames(tmp_path,truncated,monkeypatch):
    from legamer.runtime import game_audio
    monkeypatch.setattr(game_audio,'PCM_BLOCK_BYTES',8)
    import soundfile as sf
    samples=np.array([[0.1,0.0],[1.25,-1.5],[-0.0,0.2],[-0.9,0.3]],dtype='<f4')

    class Capture:
        def __init__(self,**kw):self.path=Path(kw['output_path'])
        def start(self):pass
        def stop(self):
            sf.write(self.path,samples,44100,format='WAVEX',subtype='FLOAT')
            if truncated:
                data=self.path.read_bytes()
                self.path.write_bytes(data[:-4])

    origin = 9_100_000_000_000_000
    game=ProcessGameAudio(42,tmp_path,lambda:origin,capture_factory=Capture)
    marker(tmp_path,'e')
    segments=(('e',origin + 22_676,origin + 68_028),)
    game.stop_capture();game.prepare_finalization(segments)
    original=game.path.read_bytes()
    dest=tmp_path/'game_audio/e.wv'
    if truncated:
        with pytest.raises(ValueError,match='truncated float WAV'):game.finalize(segments)
        assert game.path.read_bytes()==original and game.job_path.is_file() and not dest.exists()
    else:
        game.finalize(segments)
        assert decode(dest,'float32')==samples[1:3].tobytes()
        assert not game.path.exists() and not game.job_path.exists()
        info=json.loads(dest.with_suffix('.json').read_text())
        assert (info['codec'],info['sample_format'],info['audio_start_ns'],info['video_end_ns'])==('wavpack','float32',origin + 22_675,origin + 68_028)
        assert info['sample_rate']==44100 and info['channels']==2 and info['file']=='e.wv'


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
    import soundfile as sf
    def fail(*args,**kw):raise sf.LibsndfileError(0,'fixture failure')
    monkeypatch.setattr(sf,'SoundFile',fail)
    with pytest.raises(RuntimeError,match='FLAC'):game.finish([('e',0,1_000_000_000)])
    assert game.path.is_file() and not (game.folder/'e.flac').exists() and not (game.folder/'e.wav').exists() and not list(game.folder.glob('*.tmp.flac'))


def test_stt_mixed_flac_and_wav_rejects_ambiguous_episode(tmp_path):
    from test_stt_batch import episode,VAD,STT
    from legamer.tools.stt_batch import run_batch
    pcm=np.full(32000,6000,dtype='<i2');wav=episode(tmp_path,'both',pcm);episode(tmp_path,'legacy',pcm)
    subprocess.run([ffmpeg_path(),'-hide_banner','-loglevel','error','-i',str(wav),'-c:a','flac',str(wav.with_suffix('.flac'))],check=True,
                   **({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}))
    with pytest.raises(ValueError, match='ambiguous microphone source'):
        run_batch(tmp_path,dry_run=True)
    backup = wav.with_suffix('.original.wav')
    wav.rename(backup)
    plans=run_batch(tmp_path,dry_run=True);assert len(plans)==2 and plans[0]['audio'].endswith('both.flac')
    result=run_batch(tmp_path,vad_factory=VAD,stt_factory=lambda *a:STT(),write_goals=True)
    assert len(result)==2 and json.loads((tmp_path/'audio/both.stt.json').read_text(encoding='utf8'))['audio_relpath']=='audio/both.flac'
    assert json.loads((tmp_path/'audio/legacy.stt.json').read_text(encoding='utf8'))['audio_relpath']=='audio/legacy.wav'
    assert backup.is_file()


@pytest.mark.parametrize('failure',['encode','metadata'])
def test_partial_game_commit_error_preserves_raw_and_first_clip(tmp_path,monkeypatch,failure):
    raw=b'\1\0'*32000
    class Capture:
        def __init__(self,**kw):self.path=kw['output_path']
        def start(self):pass
        def stop(self):
            with wave.open(self.path,'wb') as out:out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(raw)
    game=ProcessGameAudio(42,tmp_path,lambda:0,capture_factory=Capture)
    for eid in ('one','two'):marker(tmp_path,eid)
    import soundfile as sf
    original=sf.SoundFile;encodes=[]
    def run(*args,**kwargs):
        encodes.append(args)
        if len(encodes)==2:raise sf.LibsndfileError(0,'fixture second failure')
        return original(*args,**kwargs)
    segments = [('one',0,1_000_000_000),('two',1_000_000_000,2_000_000_000)]
    game.stop_capture()
    game.prepare_finalization(segments)
    if failure == 'encode':
        monkeypatch.setattr(sf,'SoundFile',run)
        expected, message = RuntimeError, 'FLAC'
    else:
        replace_file = os.replace

        def fail_marker(src, dest):
            if dest == game.folder/'two.json':
                assert (game.folder/'two.flac').is_file()
                assert json.loads(src.read_text(encoding='utf8'))['file'] == 'two.flac'
                raise OSError('fixture clip JSON replace failed')
            return replace_file(src, dest)

        monkeypatch.setattr(os, 'replace', fail_marker)
        expected, message = OSError, 'clip JSON replace failed'
    with pytest.raises(expected,match=message):
        game.finalize(segments)
    with wave.open(str(game.path),'rb') as retained:
        assert retained.readframes(retained.getnframes()) == raw
    assert game.job_path.is_file()
    assert (game.folder/'one.json').is_file() and decode(game.folder/'one.flac') == raw[:32000]
    second=game.folder/'two.flac'
    assert second.exists()==(failure=='metadata') and not (game.folder/'two.json').exists()
    first=game.folder/'one.flac';mtime=first.stat().st_mtime_ns
    orphan_mtime=second.stat().st_mtime_ns if second.exists() else None
    monkeypatch.undo()
    assert game.finalize(segments)==2 and first.stat().st_mtime_ns==mtime
    if orphan_mtime is not None:assert second.stat().st_mtime_ns==orphan_mtime
    assert decode(second)==raw[32000:] and not game.job_path.exists() and not game.path.exists()
    assert not list(game.folder.glob('.*.tmp'))


def test_mic_encode_and_flac_decode_are_headless_and_failure_retains_pcm(tmp_path,monkeypatch):
    from legamer.tools.stt_batch import read_mic_audio
    marker(tmp_path,'e');marker(tmp_path,'bad');audio=RecordingAudioSidecar(Mic(b'\1\0'*16000),spool_dir=tmp_path/'spool',clock=lambda:0,background=False)
    original=subprocess.run;calls=[]
    def run(args,**kwargs):
        calls.append((args,kwargs))
        return original(args,**kwargs)
    monkeypatch.setattr(subprocess,'run',run)
    import soundfile as sf
    native=sf.SoundFile
    def encode(file,*args,**kwargs):
        if 'bad-' in str(file):raise sf.LibsndfileError(0,'fixture failure')
        return native(file,*args,**kwargs)
    monkeypatch.setattr(sf,'SoundFile',encode)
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
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/align_voice_goals.py'),run_name='__main__')
    assert result.value.code in (None, 0)
    rows=read_episode_goals(root,eid);assert rows[0]['start_ns']==1_400_000_000 and rows[0]['audio_relpath']==f'audio/{eid}.flac'


def test_offline_alignment_preserves_manual_timeline(tmp_path, monkeypatch, capsys):
    import runpy
    import sys
    from legamer.dataset.voice_goals import GoalSegment, write_episode_goals
    from test_step9f_quality_feedback import record

    root = tmp_path/'data'
    eid = record(root)
    path = write_episode_goals(root, eid, [GoalSegment(eid, 0, 1000, 'Keep', 'manual_timeline')])
    original = path.read_bytes()
    monkeypatch.setattr(sys, 'argv', ['align', '--dataset-root', str(root), '--episode-id', eid,
                                      '--transcript-json', str(tmp_path/'unused.json')])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/align_voice_goals.py'),
                       run_name='__main__')
    assert exc.value.code == 2
    assert 'protected goals' in capsys.readouterr().err
    assert path.read_bytes() == original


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


@pytest.mark.parametrize('failure',['source','empty','marker','clip_metadata'])
def test_any_commit_failure_keeps_pcm_and_clock_after_close(tmp_path,failure,monkeypatch):
    data=b'\1\0'*1600 if failure!='empty' else b''
    audio=RecordingAudioSidecar(Mic(data),spool_dir=tmp_path/'spool',clock=lambda:123,background=False)
    audio.pump()
    if failure!='marker':marker(tmp_path,'e')
    if failure=='source':audio.error=OSError('fixture WinMM overrun')
    if failure == 'clip_metadata':
        replace_file = os.replace
        clip_dir = tmp_path/'audio'

        def fail_marker(src, dest):
            if dest == clip_dir/'e.json':
                assert (clip_dir/'e.flac').is_file()
                assert json.loads(src.read_text(encoding='utf8'))['frames'] == 1600
                raise OSError('fixture clip JSON replace failed')
            return replace_file(src, dest)

        monkeypatch.setattr(os, 'replace', fail_marker)
        with pytest.raises(OSError, match='clip JSON replace failed'):
            audio.commit(tmp_path,'e',start_ns=123,end_ns=100_000_123)
        assert audio.deferred_path.is_file()
        audio.close()
        assert audio.deferred_path.is_file()
        assert json.loads(audio.meta_path.read_text())['finalization']=='episode_exports_pending'
        assert not list(clip_dir.iterdir())
    else:
        with pytest.raises((RuntimeError,ValueError)):
            audio.commit(tmp_path,'e',start_ns=123,end_ns=100_000_123)
        audio.close()
        info=json.loads(audio.meta_path.read_text())
        assert info==dict(format='legamer-mic-spool-v1',origin_ns=123,sample_rate=16000,channels=1,sample_width=2)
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
