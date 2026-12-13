"""Lazy pure-image ABI1 bridge; no capture/input registration or DLL side effects."""
import ctypes as C
from pathlib import Path
import os
import numpy as np
from ..core.recording_profile import stage,measure

_library=None
_quality_function=None
_failure=None
DLL_PATH=Path(__file__).resolve().parents[1]/'exec/_native/legamer_vision.dll'

def available():
    global _library,_failure,_quality_function
    if os.environ.get('LEGAMER_NO_NATIVE_VISION')=='1' or os.environ.get('LEGAMER_NO_RUST_RT')=='1':return False
    if _library is not None:return True
    if _failure is not None:return False
    if not DLL_PATH.is_file():return False
    try:
        lib=C.CDLL(str(DLL_PATH));lib.legamer_vision_version.argtypes=[];lib.legamer_vision_version.restype=C.c_uint32
        if lib.legamer_vision_version()!=1:raise RuntimeError('unsupported native vision ABI; rebuild scripts/build_rust_vision.py')
        size=C.c_size_t;ptr=C.POINTER(C.c_uint8)
        lib.legamer_letterbox_u8.argtypes=[ptr,size,size,size,size,size,C.c_uint32]+[size]*6+[C.c_uint8,ptr,size,ptr]
        lib.legamer_letterbox_u8.restype=C.c_int32
        quality=getattr(lib,'legamer_quality_u8',None)  # additive ABI1 capability; older DLLs keep Python verification
        if quality is not None:
            quality.argtypes=[ptr,ptr,size,C.POINTER(C.c_uint64),C.POINTER(C.c_uint64)]
            quality.restype=C.c_int32
        _quality_function=quality
    except (OSError,AttributeError,RuntimeError) as error:
        _failure=f'{type(error).__name__}: {error}';return False
    _library=lib;return True

def failure_reason():return _failure or ''

@stage('native_letterbox')
def letterbox(image,color_format,transform,threshold=8):
    """Exact uint8 Pillow11.3 bilinear, HWC-backed CHW canvas and raw-black flag.

    The input numpy owner lives through this synchronous call; native code does
    not retain pointers. Output owns separate packed RGB memory. Positive row/
    column pitch and crops are accepted. HDR is converted by the capture owner.
    """
    formats={'bgr8':(0,3),'bgra8':(1,4),'rgb8':(2,3),'rgba8':(3,4)}
    if color_format not in formats:raise ValueError('unsupported native vision color format')
    code,channels=formats[color_format]
    if image.dtype!=np.uint8 or image.shape!=(*transform.source_hw,channels) or image.strides[2]!=1 or image.strides[0]<=0 or image.strides[1]<channels:
        raise ValueError('native vision requires positive-pitched uint8 HWC matching geometry')
    if type(threshold) is not int or not 0<=threshold<=255:raise ValueError('invalid black threshold')
    if not available():raise RuntimeError('native vision unavailable')
    h,w=transform.source_hw;rh,rw=transform.resized_hw;ch,cw=transform.canvas_hw;l,t,_,_=transform.pad_ltrb
    span=(h-1)*image.strides[0]+(w-1)*image.strides[1]+channels
    canvas=np.empty((ch,cw,3),dtype=np.uint8);black=C.c_uint8();ptr=C.POINTER(C.c_uint8)
    result=_library.legamer_letterbox_u8(image.ctypes.data_as(ptr),span,h,w,*image.strides[:2],code,ch,cw,rh,rw,t,l,threshold,
        canvas.ctypes.data_as(ptr),canvas.nbytes,C.byref(black))
    if result:raise ValueError(f'native vision rejected geometry or allocation ({result})')
    return bool(black.value),canvas.transpose(2,0,1)


def quality_sums(original,decoded):
    """Private image-math boundary: caller validated matching uint8 shapes.

    Return None for an absent optional native capability; a selected kernel
    contract error raises. Transpose CHW to packed RGB without copying normal
    bytes-backed verification frames. Other public metric shapes stay supported.
    """
    if not original.size or original.size>(1<<30) or not available() or _quality_function is None:return None
    if original.ndim==3 and original.shape[0]==3:
        original=original.transpose(1,2,0);decoded=decoded.transpose(1,2,0)
    left=np.ascontiguousarray(original);right=np.ascontiguousarray(decoded)
    squared=C.c_uint64();absolute=C.c_uint64();ptr=C.POINTER(C.c_uint8)
    with measure('native_quality'):
        result=_quality_function(left.ctypes.data_as(ptr),right.ctypes.data_as(ptr),left.size,C.byref(squared),C.byref(absolute))
    if result:raise ValueError(f'native quality rejected buffer contract ({result})')
    return squared.value,absolute.value
