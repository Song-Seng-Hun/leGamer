"""UI-owned pending lifetime; Step3 capture source stays read-only."""
from ..capture.session import CaptureSession
from ..capture.monitor import MonitorSegment

class UiCaptureSession(CaptureSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.resume_split=False;self.committed_count=0
    def _seal(self):
        previous=self.previous_segment_id;segment=self.segment
        super()._seal()
        if self.previous_segment_id!=previous:
            self.committed_count+=1
            callback=getattr(self,'feedback_commit',None)
            if callback is not None:callback(segment)
    def _drop(self,reason,*,count=1):
        self.drop_count+=count;self.discontinuity=reason;self.observer.reset();self.epoch_ns=None
        self._log('drop',reason=reason,count=count,total=self.drop_count)
        self.resume_split=self.segment is not None;self.geometry=None
        return False
    def poll(self):
        if self.resume_split:
            state=self.backend.status(self.hwnd)
            if state.rejection(self.pid):return self._drop(state.rejection(self.pid))
            self.resume_split=False;self._seal()
        return super().poll()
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
        allowed={target/'frames.rgb',target/'raw/events'/f'{segment.episode_id}.jsonl'}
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
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);state=self.backend.status(self.hwnd)
        self._log('target',capture_target='monitor',left=state.origin_x,top=state.origin_y,width=state.width,height=state.height)
