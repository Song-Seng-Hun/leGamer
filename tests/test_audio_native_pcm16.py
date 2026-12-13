"""Native PCM16 route: real codec, no microphone/hooks or live OS input."""
import os,subprocess
import numpy as np
import pytest
import soundfile as sf
from legamer.runtime.voice_capture import encode_pcm_flac,RecordingAudioSidecar

@pytest.mark.parametrize('channels',[1,2])
def test_pcm16_sample_exact_without_subprocess(tmp_path,monkeypatch,channels):
    pcm=np.tile(np.array([-32768,-1,0,1,32767],dtype='<i2'),320*channels).reshape(-1,channels)
    def forbidden(*a,**kw):pytest.fail('PCM16 encoder launched a child process')
    monkeypatch.setattr(subprocess,'run',forbidden)
    path=tmp_path/'clip.flac'
    encode_pcm_flac(pcm.tobytes(),path,sample_rate=16000,channels=channels,sample_width=2,ffmpeg='not-used')
    got,rate=sf.read(path,dtype='int16',always_2d=True)
    assert rate==16000 and np.array_equal(got,pcm)

def test_pcm16_fsync_failure_has_no_published_or_partial_clip(tmp_path,monkeypatch):
    def fail(*a):raise OSError('fixture sync failure')
    monkeypatch.setattr(os,'fsync',fail)
    with pytest.raises(RuntimeError,match='FLAC encoding failed'):
        encode_pcm_flac(b'\1\0'*1600,tmp_path/'clip.flac',sample_rate=16000,channels=1,sample_width=2,ffmpeg='not-used')
    assert not list(tmp_path.iterdir())

def test_missing_native_codec_prevents_mic_activation(tmp_path,monkeypatch):
    from legamer.dataset import video
    monkeypatch.setattr(video,'ffmpeg_path',lambda p:'fixture')
    monkeypatch.setattr(sf,'check_format',lambda *a:False)
    class Source:
        def start(self):pytest.fail('unavailable codec activated microphone')
    with pytest.raises(OSError,match='FLAC encoder unavailable'):
        RecordingAudioSidecar(Source(),spool_dir=tmp_path/'spool')
    assert not (tmp_path/'spool').exists()
