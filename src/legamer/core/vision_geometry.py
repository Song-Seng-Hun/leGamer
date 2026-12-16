"""Torch-free physical-edge coordinates and the shared448x768 letterbox recipe."""
from dataclasses import dataclass,asdict
import numpy as np
from PIL import Image
from .recording_profile import stage,measure

CANVAS_HW = (448, 768)
LEGACY_SQUARE_HW = (256, 256)
RECIPE='aspect-letterbox-448x768-v1'

@dataclass(frozen=True)
class LetterboxTransform:
    source_hw:tuple
    resized_hw:tuple
    canvas_hw:tuple
    pad_ltrb:tuple
    @classmethod
    def from_source(cls,source_hw,canvas_hw=CANVAS_HW):
        if len(source_hw)!=2 or len(canvas_hw)!=2 or any(type(x) is not int or x<=0 for x in (*source_hw,*canvas_hw)):raise ValueError('positive integer geometry required')
        h,w=source_hw;ch,cw=canvas_hw;scale=min(cw/w,ch/h)
        rh,rw=max(1,round(h*scale)),max(1,round(w*scale))
        if tuple(canvas_hw)==CANVAS_HW and w*9==h*16:rh,rw=cw*9//16,cw
        l,t=(cw-rw)//2,(ch-rh)//2
        return cls(tuple(source_hw),(rh,rw),tuple(canvas_hw),(l,t,cw-rw-l,ch-rh-t))
    def source_to_canvas(self,x,y):
        h,w=self.source_hw;rh,rw=self.resized_hw;l,t,_,_=self.pad_ltrb
        return x*rw/w+l,y*rh/h+t
    def canvas_to_source(self,x,y):
        h,w=self.source_hw;rh,rw=self.resized_hw;l,t,_,_=self.pad_ltrb
        return (x-l)*w/rw,(y-t)*h/rh
    @stage("letterbox_resize_chw")
    def apply(self,image):
        if image.dtype!=np.uint8 or image.shape!=(3,*self.source_hw):raise ValueError('geometry requires matching uint8 CHW')
        return self._apply_rgb_hwc(image.transpose(1, 2, 0))
    @stage("letterbox_resize_hwc")
    def apply_hwc(self,image):
        """RGB HWC ingress for capture: resize before the only CHW copy (canvas size)."""
        if image.dtype!=np.uint8 or image.shape!=(*self.source_hw,3):raise ValueError('geometry requires matching uint8 RGB HWC')
        return self._apply_rgb_hwc(image)

    def _apply_rgb_hwc(self, image):
        rh, rw = self.resized_hw
        ch, cw = self.canvas_hw
        left, top, _, _ = self.pad_ltrb
        with measure('resize_filter'):
            resized = np.asarray(Image.fromarray(image).resize((rw, rh), Image.Resampling.BILINEAR))
        with measure('letterbox_canvas'):
            canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
            canvas[top:top + rh, left:left + rw] = resized
        with measure('canvas_chw_copy'):
            return canvas.transpose(2, 0, 1).copy()

    def metadata(self):return dict(recipe=RECIPE,**asdict(self))
