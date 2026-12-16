"""Fixed user-defined ROI templates, independent of policy training and GPU state."""
from dataclasses import dataclass,asdict
from pathlib import Path
import json,math
import numpy as np


@dataclass(frozen=True)
class RoiBox:
    x0:float
    y0:float
    x1:float
    y1:float
    def __post_init__(self):
        if any(not math.isfinite(v) or not 0<=v<=1 for v in (self.x0,self.y0,self.x1,self.y1)) or self.x0>=self.x1 or self.y0>=self.y1:raise ValueError('ordered normalized ROI required')


def _frame(image):
    image=np.asarray(image)
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[0]!=3 or not image.shape[1] or not image.shape[2]:raise ValueError('uint8 CHW RGB required')
    return image


def _indices(h,w,roi,size):
    x0=int(roi.x0*w);y0=int(roi.y0*h);x1=max(x0+1,int(math.ceil(roi.x1*w)));y1=max(y0+1,int(math.ceil(roi.y1*h)))
    ys=np.minimum(h-1,y0+(np.arange(size[0])*(y1-y0)/size[0]).astype(int));xs=np.minimum(w-1,x0+(np.arange(size[1])*(x1-x0)/size[1]).astype(int))
    return ys[:,None],xs[None,:]


def _extract(image,indices):
    ys,xs=indices;sample=image[:,ys,xs].astype(np.float32)
    return (sample[0]*.299+sample[1]*.587+sample[2]*.114)/255


def extract_roi_patch(frame_chw_uint8,roi,size=(32,32)):
    image=_frame(frame_chw_uint8)
    if len(size)!=2 or any(type(n) is not int or not 1<=n<=256 for n in size):raise ValueError('ROI sample dimensions must lie in1..256')
    return _extract(image,_indices(*image.shape[1:],roi,size))


def _center_stats(patch):
    centered = (patch - patch.mean()).reshape(-1)
    return centered, float(np.sqrt(np.dot(centered, centered)))


def _similarity(a,b,centered_a,norm_a,centered_b,norm_b):
    l1=max(0.,min(1.,1.-float(np.abs(a-b).mean())))
    if norm_b<1e-8:return l1
    norm = norm_a * norm_b
    if norm<1e-8:return l1
    ncc=max(-1.,min(1.,float(np.dot(centered_a,centered_b)/norm)))
    return max(0.,min(1.,.7*l1+.3*(ncc+1)/2))


def roi_similarity(patch_a,patch_b):
    a=np.asarray(patch_a,dtype=np.float32);b=np.asarray(patch_b,dtype=np.float32)
    if a.ndim!=2 or a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('matching finite gray patches required')
    centered_b, norm_b = _center_stats(b)
    stats_a = (None, 0.) if norm_b < 1e-8 else _center_stats(a)
    return _similarity(a, b, *stats_a, centered_b, norm_b)


@dataclass(frozen=True)
class RoiTemplate:
    name:str
    roi:RoiBox
    patch_gray:np.ndarray
    threshold:float=.85
    reward:float=0.
    outcome:str|None=None
    window_ms:int=0
    def __post_init__(self):
        if not isinstance(self.name,str) or not self.name.strip() or len(self.name)>80 or not isinstance(self.roi,RoiBox):raise ValueError('named ROI required')
        patch=np.array(self.patch_gray,dtype=np.float32,copy=True)
        if patch.ndim!=2 or not all(1<=n<=256 for n in patch.shape) or not np.isfinite(patch).all() or patch.min()<0 or patch.max()>1:raise ValueError('gray template must lie in[0,1]')
        patch.setflags(write=False);object.__setattr__(self,'patch_gray',patch)
        if not math.isfinite(self.threshold) or not 0<=self.threshold<=1 or not math.isfinite(self.reward) or self.outcome not in (None,'win','loss','neutral') or type(self.window_ms) is not int or self.window_ms<0:raise ValueError('invalid ROI rule')


@dataclass(frozen=True)
class RoiMatch:
    name:str
    timestamp_ns:int
    similarity:float
    reward:float
    outcome:str|None
    window_ms:int


class RoiStateDetector:
    def __init__(self,templates,*,min_consecutive=2):
        self.templates=tuple(templates)
        if not self.templates or len({t.name for t in self.templates})!=len(self.templates) or type(min_consecutive) is not int or min_consecutive<1:raise ValueError('unique templates and positive debounce required')
        self.min_consecutive=min_consecutive;self.geometry=None;self.indices={};self.stats={}
        self._regions = {t.name: (t.roi, t.patch_gray.shape) for t in self.templates}
        self._needs_center = dict.fromkeys(self._regions.values(), False)
        for t in self.templates:
            self.stats[t.name] = _center_stats(t.patch_gray)
            if self.stats[t.name][1] >= 1e-8:
                self._needs_center[self._regions[t.name]] = True
        self.reset()
    def reset(self):self.counts={t.name:0 for t in self.templates};self.misses=self.counts.copy();self.latched=set();self.last_ns=-1
    def update(self,frame_chw_uint8,timestamp_ns):
        return self.update_scores(self.scores(frame_chw_uint8), timestamp_ns)

    def scores(self, frame_chw_uint8):
        image=_frame(frame_chw_uint8);geometry=image.shape[1:]
        if geometry!=self.geometry:
            self.indices = {key: _indices(*geometry, *key) for key in self._needs_center}
            self.geometry = geometry
        frame_patches = {}
        for key, indices in self.indices.items():
            patch = _extract(image, indices)
            stats = _center_stats(patch) if self._needs_center[key] else (None, 0.)
            frame_patches[key] = (patch, *stats)
        for template in self.templates:
            name = template.name
            patch, centered, norm = frame_patches[self._regions[name]]
            yield _similarity(patch, template.patch_gray, centered, norm, *self.stats[name])

    def update_scores(self, scores, timestamp_ns):
        if type(timestamp_ns) is not int or timestamp_ns<0 or timestamp_ns<self.last_ns:raise ValueError('nondecreasing frame clock required')
        candidates = []
        for template, score in zip(self.templates, scores, strict=True):
            name = template.name
            if score>=template.threshold:
                self.counts[name]+=1;self.misses[name]=0
                if self.counts[name]>=self.min_consecutive and name not in self.latched:candidates.append((score,template))
            else:
                self.counts[name]=0
                if score<max(0,template.threshold-.03):self.misses[name]+=1
                if self.misses[name]>=self.min_consecutive:self.latched.discard(name)
        self.last_ns = timestamp_ns
        if not candidates:return None
        score,template=max(candidates,key=lambda pair:pair[0]);self.latched.add(template.name)
        return RoiMatch(template.name,timestamp_ns,score,template.reward,template.outcome,template.window_ms)


def save_roi_templates(path,templates):
    rows=[dict(name=t.name,roi=asdict(t.roi),patch_gray=t.patch_gray.tolist(),threshold=t.threshold,reward=t.reward,outcome=t.outcome,window_ms=t.window_ms) for t in templates]
    Path(path).write_text(json.dumps(dict(format='legamer-roi-v1',templates=rows),allow_nan=False),encoding='utf8');return Path(path)


def load_roi_templates(path):
    data=json.loads(Path(path).read_text(encoding='utf8'));rows=data['templates']
    return tuple(RoiTemplate(**{**r,'roi':RoiBox(**r['roi']),'patch_gray':np.array(r['patch_gray'],np.float32)}) for r in rows)
