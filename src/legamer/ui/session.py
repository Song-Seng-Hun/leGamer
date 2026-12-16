"""UI-owned pending lifetime; Step3 capture source stays read-only."""
from ..capture.session import CaptureSession
from ..capture.monitor import MonitorSegment
from functools import lru_cache

@lru_cache(maxsize=1)
def prepare_recording_runtime():
    """Process-local pure warmup: never creates a capture/input/audio source."""
    import numpy as np
    import numpy.ctypeslib  # move lazy dtype/ctypes setup out of first image processing
    try:import av  # shared library warmup only; required capability checked again at Record
    except (ImportError,OSError):pass
    import pyarrow as pa
    import pyarrow.parquet as pq
    # Optional audio preparation cannot disable video-only recording. The
    # microphone owner performs the strict capability check before activation.
    try:import soundfile
    except (ImportError,OSError):pass
    from ..dataset.video import ffmpeg_path,quality_metrics
    from .sound_cues import cue_wav
    from ..capture import raw_input
    from ..runtime import voice_capture,game_audio
    # A missing encoder is a recoverable settings state, not a dead I/O owner.
    # Failed probes are never cached; recording still performs its strict check.
    try:ffmpeg_path()
    except RuntimeError:pass
    cue_wav('start');cue_wav('stop')  # synthesize bytes only, no sound playback
    table=pa.Table.from_pylist([dict(available_ns=0,action_json='{}',loss_mask=False)])
    sink=pa.BufferOutputStream();pq.write_table(table,sink,compression='zstd');sink.close()
    from ..capture import native_vision
    from ..core.vision_geometry import LetterboxTransform
    if native_vision.available():
        scratch=np.zeros((1080,1920,4),dtype=np.uint8)
        native_vision.letterbox(scratch,'bgra8',LetterboxTransform.from_source((1080,1920)))
    scratch=np.zeros((3,16,16),dtype=np.uint8);quality_metrics(scratch,scratch)
    try:import windows_capture  # import only; no DXGI/WGC object or frame acquisition
    except (ImportError,OSError):pass  # optional backend still reports its normal fallback at record time


class UiCaptureSession(CaptureSession):
    def __init__(self,*args,**kwargs):
        kwargs.setdefault('async_seal',True);kwargs.setdefault('wait_audio_on_close',False)
        super().__init__(*args,**kwargs);self.committed_count=0
    def _on_committed(self,segment):
        super()._on_committed(segment);self.committed_count+=1
        callback=getattr(self,'feedback_commit',None)
        if callback is not None:callback(segment)
    def _drop(self,reason,*,count=1,error=None):
        self._note_drop(reason,count,error=error)
        self.resume_split=self.segment is not None;self.geometry=None
        return False
    def cancel_current_segment(self):
        """Only current open UI-owned spool files; never recursive or committed deletion."""
        if self.closed:raise RuntimeError('session closed')
        segment=self.segment
        if segment is None:return None
        base=(self.root/'.pending').resolve();target=segment.stage.resolve()
        expected=self.root/'.pending'/segment.episode_id
        if not base.is_relative_to(self.root) or target!=expected.absolute() or target.parent!=base:
            raise ValueError('unsafe pending discard target')
        if segment._committed or (self.root/'meta/episodes'/f'{segment.episode_id}.parquet').exists():
            raise ValueError('committed segment cannot be discarded')
        allowed={target/'frames.rgb',target/'raw/events'/f'{segment.episode_id}.jsonl',segment.recovery_journal}
        actual={p for p in target.rglob('*') if p.is_file() or p.is_symlink()}
        directories={target/'raw',target/'raw/events'}
        if {p for p in target.rglob('*') if p.is_dir()}!=directories:raise ValueError('unexpected staging directories')
        if actual!=allowed or any(p.is_symlink() or p.resolve()!=p for p in allowed):
            raise ValueError('unexpected staging contents; manual reconciliation required')
        segment.close()
        for p in allowed:p.unlink()
        for p in (target/'raw/events',target/'raw',target):p.rmdir()
        self.segment=None;self.resume_split=False;self.geometry=None;self.epoch_ns=None
        self.segment_index+=1;self.discontinuity='cancelled_segment';self.observer.reset()
        self._log('segment_discarded',episode_id=segment.episode_id)
        return segment.episode_id

class MonitorCaptureSession(UiCaptureSession):
    """Whole-monitor recording: `hwnd` is the HMONITOR handle and the target is never focus-gated."""
    segment_class=MonitorSegment
    def _initial_target_entries(self,state):
        return (('target',dict(capture_target='monitor',left=state.origin_x,top=state.origin_y,
                               width=state.width,height=state.height)),)
