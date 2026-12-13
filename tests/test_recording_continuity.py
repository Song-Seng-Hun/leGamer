"""Recording storage continuity; no live microphone/capture/input."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen';os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import threading,json,hashlib
from pathlib import Path
import numpy as np
import pytest
from legamer.dataset.video import quality_metrics
from legamer.runtime.voice_capture import RecordingAudioSidecar
from legamer.capture.session import CaptureSession,WindowSegment
from test_step3 import FakeBackend,FakeClock

def test_quality_matches_float64_reference_exactly():
    rng=np.random.default_rng(401)
    for shape in ((3,16,16),(3,448,768)):
        a=rng.integers(0,256,shape,dtype=np.uint8)
        for b in (a.copy(),np.full(shape,255,np.uint8),rng.integers(0,256,shape,dtype=np.uint8)):
            d=a.astype(np.float64)-b.astype(np.float64);mse=float(np.mean(d*d))
            expected={'psnr_db':float('inf') if mse==0 else float(10*np.log10(255.**2/mse)),'mae':float(np.mean(np.abs(d)))}
            assert quality_metrics(a,b)==expected

def test_verifier_decode_view_is_exact_and_default_remains_mutable(tmp_path):
    from legamer.dataset.video import ffmpeg_path,encode_video,decode_frames
    image=np.arange(16*16*3,dtype=np.uint8).reshape(16,16,3)
    raw=tmp_path/'frames.rgb';raw.write_bytes(image.tobytes()*2);video=tmp_path/'test.mp4';ffmpeg=ffmpeg_path()
    encode_video(raw,video,ffmpeg=ffmpeg,width=16,height=16)
    copies=list(decode_frames(video,ffmpeg=ffmpeg,width=16,height=16))
    views=list(decode_frames(video,ffmpeg=ffmpeg,width=16,height=16,copy=False))
    assert len(copies)==len(views)==2
    assert all(a.flags.writeable and not b.flags.writeable and np.array_equal(a,b) for a,b in zip(copies,views))

def test_audio_export_has_independent_lane_and_keeps_capture_unblocked(tmp_path):
    entered=threading.Event();release=threading.Event();owners=[]
    class FastSegment(WindowSegment):
        def finalize(self):self.close();return self.episode_id
    clock=FakeClock();backend=FakeBackend(clock)
    session=CaptureSession(tmp_path,123,backend=backend,clock=clock,async_seal=True,segment_max_frames=1)
    session.segment_class=FastSegment
    def audio_commit(*args,**kwargs):owners.append(threading.get_ident());entered.set();assert release.wait(3)
    session.audio_commit=audio_commit
    try:
        assert session.poll();assert entered.wait(1),'audio export was not dispatched'
        session.drain_seals(wait=True)  # Video completion must not wait for blocked audio.
        clock.t+=50_000_000;assert session.poll();session.drain_seals(wait=True)
        assert owners[0]!=threading.get_ident()
        clock.t+=50_000_000;assert session.poll();session.drain_seals(wait=True)
        from legamer.ui.state import SessionController,TrayStatus
        controller=SessionController(tmp_path,backend=backend);controller.session=session;controller.status=TrayStatus.RECORDING
        clock.t+=50_000_000;controller.poll()
        assert controller.status==TrayStatus.RECORDING and not controller.snapshot()['storage_backpressure']
        assert session.audio_exports.pending>0
    finally:release.set();session.close()

class Mic:
    def __init__(self,data):self.data=data;self.stopped=False
    def start(self):pass
    def read_pcm16(self):data=self.data;self.data=b'';return data
    def stop(self):self.stopped=True

def test_cancel_never_archives_and_removes_uncommitted_mic_spool(tmp_path):
    from test_active_window_target import setup,frames
    from test_step9g_voice_goals import FakeAudioSource
    ctrl,clock,backend,_,_=setup(tmp_path,record_audio=True,audio_source_factory=FakeAudioSource)
    backend.current=123;ctrl.select_target(123);ctrl.start()
    audio=ctrl.audio_sidecar;audio.pump();frames(ctrl,clock)
    ctrl.cancel()
    assert audio.closed and not audio.path.exists() and not audio.meta_path.exists()
    assert not list(tmp_path.rglob('audio_sessions'))


def test_stop_stops_mic_before_video_close_with_continuous_archive(tmp_path):
    from test_active_window_target import setup,frames
    from test_step9g_voice_goals import FakeAudioSource
    ctrl,clock,backend,_,_=setup(tmp_path,record_audio=True,audio_source_factory=FakeAudioSource)
    backend.current=123;ctrl.select_target(123);ctrl.start()
    audio=ctrl.audio_sidecar;audio.pump();frames(ctrl,clock)
    session=ctrl.session;close=session.close;order=[]
    stop=audio.stop_capture
    def stop_mic():
        stop();order.append('mic_stopped')
    def close_video():
        assert audio.capture_stopped and order
        order.append('video_close');close()
    audio.stop_capture=stop_mic;session.close=close_video
    ctrl.stop();assert ctrl.wait_audio_finalizers(15)
    assert order.index('mic_stopped')<order.index('video_close') and audio.closed
    archives=list(tmp_path.rglob('audio_sessions/*.flac'))
    assert len(archives)==1
    import soundfile as sf
    assert sf.info(archives[0]).frames==audio.frames


def test_storage_pause_border_warns_instead_of_vanishing(tmp_path):
    from PySide6.QtCore import QRect,QPoint
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import TrayApp
    app=QApplication.instance() or QApplication([]);tray=TrayApp(tmp_path/'out',demo=True)
    tray.demo_timer.stop();tray.preview_timer.stop();tray.icon_rect=lambda:QRect();tray.cursor_pos=lambda:QPoint(0,0);tray.menu.hide();tray.hover.until=0
    try:
        tray.apply_state(dict(tray.state,status='paused_focus',active=True,storage_backpressure=True,black_frame_active=False))
        tray.border_tick();assert tray.border.isVisible() and tray.border.warning
        tray.apply_state(dict(tray.state,status='recording',active=True,storage_backpressure=False))
        tray.border_tick();assert tray.border.isVisible() and not tray.border.warning
        tray.border_error='protection failed';tray.border_tick();assert not tray.border.isVisible()
    finally:tray.cleanup();app.processEvents()
