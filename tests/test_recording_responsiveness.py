"""Exact quality/capability-cache/readiness regressions; no live capture/hooks."""
import os,json,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from legamer.dataset import video

@pytest.mark.parametrize('layout',['chw','hwc','strided','generic'])
@pytest.mark.parametrize('extreme',[False,True])
def test_quality_exact_float64_oracle(layout,extreme):
    rng=np.random.default_rng(144)
    a=rng.integers(0,256,(3,448,768),dtype=np.uint8)
    b=rng.integers(0,256,a.shape,dtype=np.uint8)
    if extreme:a.fill(0);b.fill(255)
    if layout=='hwc':a=np.ascontiguousarray(a.transpose(1,2,0)).transpose(2,0,1);b=np.ascontiguousarray(b.transpose(1,2,0)).transpose(2,0,1)
    if layout=='strided':a=a[:,::2,::2];b=b[:,::2,::2]
    if layout=='generic':a=a.reshape(-1);b=b.reshape(-1)
    d=a.astype(np.float64)-b.astype(np.float64);mse=float(np.mean(d*d));mae=float(np.mean(np.abs(d)))
    got=video.quality_metrics(a,b)
    assert got==dict(psnr_db=float(10*np.log10(255.0**2/mse)),mae=mae)
    assert video.quality_metrics(a,a)==dict(psnr_db=float('inf'),mae=0.)
    with pytest.raises(ValueError,match='30dB'):video.verify_quality(a,b,'h264_yuv420p')
    with pytest.raises(ValueError,match='lossless'):video.verify_quality(a,b,'lossless_rgb')

def test_native_and_portable_metrics_identical_and_contract_error_is_not_hidden(monkeypatch):
    import legamer.capture.native_vision as n
    a=np.arange(3*16*16,dtype=np.uint8).reshape(3,16,16);b=a.copy();b[:,3:9,2:7]=20
    fast=video.quality_metrics(a,b)
    monkeypatch.setattr(n,'available',lambda:False)
    assert video.quality_metrics(a,b)==fast
    monkeypatch.setattr(n,'available',lambda:True)
    monkeypatch.setattr(n,'_quality_function',lambda *args:-2)
    with pytest.raises(ValueError,match='native quality'):video.quality_metrics(a,b)

def test_native_quality_rejects_null_and_oversize_before_read():
    import ctypes as C
    import legamer.capture.native_vision as n
    if not n.available() or n._quality_function is None:pytest.skip('new native capability not installed/bound')
    a=(C.c_uint8*1)(1);sq=C.c_uint64(7);ab=C.c_uint64(8)
    assert n._quality_function(None,a,1,C.byref(sq),C.byref(ab))==-1
    assert n._quality_function(a,a,(1<<30)+1,C.byref(sq),C.byref(ab))==-2
    assert (sq.value,ab.value)==(7,8)

def test_quality_failure_and_input_contracts_remain_strict():
    a=np.zeros((3,16,16),np.uint8)
    with pytest.raises(ValueError,match='shape/dtype'):video.quality_metrics(a,a.astype('f4'))
    with pytest.raises(ValueError,match='shape/dtype'):video.quality_metrics(a,a[:,:8])
    with pytest.raises(ValueError,match='profile'):video.verify_quality(a,a,'bad')

def probe(args,**kwargs):
    return subprocess.CompletedProcess(args,0,b'ffmpeg version test\n' if '-version' in args else b' V....D libx264 encoder\n',b'')

def test_capability_success_reused_only_until_file_identity_changes(tmp_path,monkeypatch):
    exe=tmp_path/'ffmpeg.exe';exe.write_bytes(b'a');calls=[]
    def run(args,**kw):calls.append(args);return probe(args,**kw)
    monkeypatch.setattr(video.subprocess,'run',run)
    assert video.ffmpeg_path(exe)==video.ffmpeg_path(exe) and len(calls)==2
    exe.write_bytes(b'changed')
    video.ffmpeg_path(exe);assert len(calls)==4
    replacement=tmp_path/'other.exe';replacement.write_bytes(b'replacement');replacement.replace(exe)
    video.ffmpeg_path(exe);assert len(calls)==6

def test_failed_capability_check_is_not_cached(tmp_path,monkeypatch):
    exe=tmp_path/'ffmpeg.exe';exe.write_bytes(b'a');fail=[True];calls=[]
    def run(args,**kw):
        calls.append(args)
        return subprocess.CompletedProcess(args,1,b'',b'temporary failure') if fail[0] else probe(args,**kw)
    monkeypatch.setattr(video.subprocess,'run',run)
    with pytest.raises(RuntimeError,match='temporary'):video.ffmpeg_path(exe)
    fail[0]=False;video.ffmpeg_path(exe);assert len(calls)==3

def test_pure_preparation_never_creates_capture_input_audio_or_plays_sound(monkeypatch):
    from legamer.ui.session import prepare_recording_runtime
    import legamer.capture.modern as modern
    import legamer.capture.raw_input as raw
    import legamer.runtime.voice_capture as voice
    import legamer.runtime.game_audio as game
    import legamer.ui.sound_cues as cues
    def forbidden(*args,**kw):pytest.fail('preparation attempted a live source or sound')
    monkeypatch.setattr(modern.NativeFrames,'__init__',forbidden)
    monkeypatch.setattr(raw.RawInputObserver,'start',forbidden)
    monkeypatch.setattr(voice.WindowsMicSource,'__init__',forbidden)
    monkeypatch.setattr(voice.RecordingAudioSidecar,'__init__',forbidden)
    monkeypatch.setattr(game.ProcessGameAudio,'__init__',forbidden)
    monkeypatch.setattr(cues,'_os_play',forbidden)
    prepare_recording_runtime.cache_clear()
    try:prepare_recording_runtime();prepare_recording_runtime()
    finally:prepare_recording_runtime.cache_clear()

@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    application=QApplication.instance() or QApplication([]);yield application


@pytest.mark.parametrize('failure',['ffmpeg','soundfile_missing','soundfile_dll'])
def test_optional_codec_preparation_failure_keeps_io_timer_and_readiness(app,tmp_path,monkeypatch,failure):
    from legamer.ui.app import IoWorker
    from legamer.ui.session import prepare_recording_runtime
    from legamer.ui.state import TrayStatus
    import legamer.capture.backend as backend
    import legamer.capture.monitor as monitor
    from test_monitor_tracking import setup
    ctrl,clock,win,mon=setup(tmp_path)
    monkeypatch.setattr(backend,'Win32Backend',lambda **kw:win)
    monkeypatch.setattr(monitor,'MonitorBackend',lambda **kw:mon)
    def missing(*args,**kw):raise RuntimeError('Explicit FFmpeg rejected: unavailable')
    if failure=='ffmpeg':monkeypatch.setattr(video,'ffmpeg_path',missing)
    else:
        import builtins
        original_import=builtins.__import__
        def codec_import(name,*args,**kw):
            if name=='soundfile':raise (ImportError if failure=='soundfile_missing' else OSError)('fixture native codec unavailable')
            return original_import(name,*args,**kw)
        monkeypatch.setattr(builtins,'__import__',codec_import)
        monkeypatch.setattr(video,'ffmpeg_path',lambda *a:'fixture')
    prepare_recording_runtime.cache_clear();worker=IoWorker(ctrl,max_long_side=256);states=[]
    worker.changed.connect(states.append)
    try:
        worker.initialize()
        assert worker.timer is not None and worker.timer.isActive()
        assert worker.prepared and states[-1]['ready'] and ctrl.status!=TrayStatus.ERROR
        # Pure preparation did not turn a recording-time failure into a success.
        if failure=='ffmpeg':
            with pytest.raises(RuntimeError,match='FFmpeg rejected'):video.ffmpeg_path()
        else:
            from legamer.runtime.voice_capture import RecordingAudioSidecar
            class Source:
                def start(self):pytest.fail('missing codec activated microphone')
            with pytest.raises(OSError,match='FLAC encoder unavailable'):
                RecordingAudioSidecar(Source(),spool_dir=tmp_path/'no-mic')
            assert not (tmp_path/'no-mic').exists()
    finally:
        if worker.timer is not None:worker.timer.stop()
        worker.deleteLater();prepare_recording_runtime.cache_clear();ctrl.stop(cue=False)

def test_readiness_disables_record_but_never_emergency_stop(app):
    from legamer.ui.tray_menu import TrayMenu
    names=('toggle','record','settings','folder','power','pick','monitor','active_window')
    menu=TrayMenu({n:(lambda:None) for n in names})
    try:
        menu.set_state(dict(status='idle',active=False,ready=False))
        assert not menu.items['toggle'].isEnabled() and '준비 중' in menu.items['toggle'].text()
        menu.set_state(dict(status='executing',active=True,ready=False))
        assert menu.items['toggle'].isEnabled() and '긴급 정지' in menu.items['toggle'].text()
        menu.set_state(dict(status='idle',ready=True));assert menu.items['toggle'].isEnabled()
    finally:menu.close()

def test_startup_metrics_record_first_frame_once(tmp_path,monkeypatch):
    from test_monitor_tracking import setup
    from test_active_window_target import frames,finish
    monkeypatch.setenv('LEGAMER_CAPTURE_PROFILE','1')
    ctrl,clock,win,mon=setup(tmp_path)
    try:
        ctrl.start();frames(ctrl,clock);profile=ctrl.session.performance
        assert profile.samples['record_start']['count']==1
        assert profile.samples['start_to_first_frame']['count']==1
        frames(ctrl,clock);assert profile.samples['start_to_first_frame']['count']==1
    finally:finish(ctrl)
