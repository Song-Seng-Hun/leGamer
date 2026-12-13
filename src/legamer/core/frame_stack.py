"""Bounded causal 20Hz temporal clips; no torch or platform capture imports."""
from bisect import bisect_right
from dataclasses import dataclass
import numpy as np

FRAME_PERIOD_NS=50_000_000

def resize_frame(image,frame_size):
    """Shared full-client RGB resize; frame_size is(H,W), or None to retain pixels."""
    image=np.asarray(image)
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[0]!=3:raise ValueError('uint8 CHW RGB frame required')
    if frame_size is None or tuple(image.shape[1:])==tuple(frame_size):return image
    from PIL import Image
    if tuple(frame_size)==(448,768):
        from .vision_geometry import LetterboxTransform
        return LetterboxTransform.from_source(tuple(image.shape[1:])).apply(image)
    height,width=frame_size
    if any(type(x) is not int or x<1 for x in (height,width)):raise ValueError('positive frame dimensions required')
    return np.asarray(Image.fromarray(image.transpose(1,2,0)).resize((width,height),Image.Resampling.BILINEAR),dtype=np.uint8).transpose(2,0,1).copy()


class FrameTimeIndex:
    """Prepared causal lookup for a fixed episode frame sequence."""

    def __init__(self, episode_id, frames):
        self.episode_id = episode_id
        self.rows = tuple(sorted(frames, key=lambda r: (r.available_ns, r.frame_seq)))
        if any(row.episode_id != episode_id for row in self.rows):
            raise ValueError('cross-episode frame candidates')
        self.times = np.fromiter((row.available_ns for row in self.rows), dtype=np.int64, count=len(self.rows))
        self.target_starts = np.empty(len(self.rows), dtype=np.intp)
        start = 0
        for i, row in enumerate(self.rows):
            if i and row.target_version != self.rows[i-1].target_version:
                start = i
            self.target_starts[i] = start

    def asof(self, targets):
        return np.searchsorted(self.times, targets, side='right')-1


def select_frame_stack(frames,decision_ns,*,size=4,period_ns=FRAME_PERIOD_NS,origin_ns=None):
    """As-of sampling on a fixed grid; startup targets clamp to first availability."""
    if type(size) is not int or size<1 or type(period_ns) is not int or period_ns<1 or type(decision_ns) is not int or decision_ns<0:
        raise ValueError('positive frame contract and nonnegative integer decision required')
    indexed = isinstance(frames, FrameTimeIndex)
    if indexed:
        rows = frames.rows
        last = frames.asof(decision_ns)
        if last < 0:raise ValueError('no causally available frame')
        first = frames.target_starts[last]
    else:
        rows=sorted((r for r in frames if r.available_ns<=decision_ns),key=lambda r:(r.available_ns,r.frame_seq))
        if not rows:raise ValueError('no causally available frame')
        first = 0
    origin=rows[first].available_ns if origin_ns is None else origin_ns
    anchor=origin+(decision_ns-origin)//period_ns*period_ns
    requested=tuple(anchor-(size-1-i)*period_ns for i in range(size))
    targets=tuple(max(origin,t) for t in requested)
    if indexed:
        indices = frames.asof(targets)
    else:
        times = [row.available_ns for row in rows]
        indices = (bisect_right(times, target)-1 for target in targets)
    selected=[];pad=[];previous=None
    for t,wanted,index in zip(targets,requested,indices):
        if index<first:raise ValueError('frame history does not cover causal target')
        row=rows[index]
        if row.capture_ns>t:raise ValueError('future capture in frame history')
        selected.append(row);pad.append(wanted<origin or (wanted>origin and row.frame_id==previous));previous=row.frame_id
    return tuple(selected),requested,targets,tuple(pad)


@dataclass(frozen=True)
class StackFrame:
    image:np.ndarray|None
    capture_ns:int
    available_ns:int
    frame_seq:int
    frame_id:str
    target_version:str=''


class RecentFrameStack:
    """N canonical slots plus one pending source; no growing raw-frame tape.

    Pending input is held until a causal grid target can read it. Fixed-grid
    sampling prevents capture jitter from silently changing clip spacing.
    """
    def __init__(self,size=4,period_ns=FRAME_PERIOD_NS,*,frame_size=None):
        if type(size) is not int or size<1 or type(period_ns) is not int or period_ns<1:raise ValueError('positive frame contract required')
        self.size=size;self.period_ns=period_ns;self.frame_size=frame_size;self.reset()
    def reset(self):self.slots=();self.latest=None;self.origin_ns=None
    def push(self,image,*,capture_ns,available_ns,frame_seq,frame_id=None,target_version='',materialize=True):
        image=resize_frame(image,self.frame_size)
        return self._push(image,capture_ns,available_ns,frame_seq,frame_id,target_version,materialize)

    def push_metadata(self,*,capture_ns,available_ns,frame_seq,frame_id=None,target_version=''):
        """Track frame selection for a publisher that already owns the pixels."""
        return self._push(None,capture_ns,available_ns,frame_seq,frame_id,target_version,False)

    def _push(self,image,capture_ns,available_ns,frame_seq,frame_id,target_version,materialize):
        if any(type(x) is not int or x<0 for x in (capture_ns,available_ns,frame_seq)) or capture_ns>available_ns:raise ValueError('causal integer frame times required')
        if self.latest is not None and target_version!=self.latest.target_version:self.reset()
        if self.latest is not None:
            previous=self.latest.image
            if ((image is None)!=(previous is None) or available_ns<self.latest.available_ns
                    or frame_seq<=self.latest.frame_seq or (image is not None and image.shape!=previous.shape)):
                raise ValueError('ordered same-shape frames required')
        pixels=None
        if image is not None:
            pixels=image.copy();pixels.setflags(write=False)
        frame=StackFrame(pixels,capture_ns,available_ns,frame_seq,frame_id or str(frame_seq),target_version)
        if self.origin_ns is None:self.origin_ns=available_ns
        candidates=self.slots+(() if self.latest is None else (self.latest,))+(frame,)
        selection=select_frame_stack(candidates,available_ns,size=self.size,period_ns=self.period_ns,origin_ns=self.origin_ns)
        self.slots=selection[0]
        self.latest=frame
        return self._clip(selection,available_ns,materialize=materialize)
    def snapshot(self,decision_ns=None,*,materialize=True):
        if self.latest is None:raise ValueError('frame stack is empty')
        decision=self.latest.available_ns if decision_ns is None else decision_ns
        selection=select_frame_stack(self.slots+(self.latest,),decision,size=self.size,period_ns=self.period_ns,origin_ns=self.origin_ns)
        return self._clip(selection,decision,materialize=materialize)

    def _clip(self,selection,decision,*,materialize):
        rows,requested,targets,pad=selection
        clip=dict(frame_ids=tuple(r.frame_id for r in rows),
                    frame_available_ns=tuple(r.available_ns for r in rows),frame_capture_ns=tuple(r.capture_ns for r in rows),
                    frame_target_versions=tuple(r.target_version for r in rows),frame_pad_mask=np.array(pad,dtype=bool),
                    frame_requested_ns=requested,frame_sample_ns=targets,frame_age_ns=np.array([t-r.capture_ns for t,r in zip(targets,rows)],dtype=np.int64),
                    decision_ns=decision,target_version=self.latest.target_version,frame_stack=self.size,frame_period_ns=self.period_ns)
        if materialize:
            if self.latest.image is None:raise ValueError('metadata-only stack does not own pixels')
            clip['images']=np.stack([r.image for r in rows])
        return clip
