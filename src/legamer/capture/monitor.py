"""Whole-monitor capture for the tray default: GDI BitBlt from the screen DC, no focus gating.
Same CaptureBackend shape as Win32Backend, so CaptureSession's segment/FFmpeg/commit path is reused.
Windows marked WDA_EXCLUDEFROMCAPTURE (the leGamer overlays) are left out of the copy by Windows."""
from contextlib import contextmanager
from dataclasses import dataclass
import ctypes as C
from ctypes import wintypes as W
import json,os
import numpy as np
from PIL import Image
from .backend import WindowState
from .session import WindowSegment
from ..dataset.mixed import aspect_fit_even

SRCCOPY=0x00CC0020
MONITORINFOF_PRIMARY=1
BLACK_MAX=8   # every channel of the 256x256 frame at or below this counts as a black (failed) copy
BLACK_REASON='capture_failed_black'


class BlackFrameError(OSError):
    """BitBlt returned an all-black frame: exclusive-fullscreen or flip-model games bypass the GDI desktop copy."""
    drop_reason=BLACK_REASON


def reject_black(image):
    """Pass a CHW uint8 frame through, or raise BlackFrameError when the whole frame is (near) black."""
    if image.max()<=BLACK_MAX:raise BlackFrameError('monitor copy is all black')
    return image


@dataclass(frozen=True)
class MonitorInfo:
    handle:int
    left:int
    top:int
    right:int
    bottom:int
    primary:bool=False
    @property
    def width(self):return self.right-self.left
    @property
    def height(self):return self.bottom-self.top


def _monitor_capture_state(monitor, *, cursor_x=None, cursor_y=None, cursor_visible=False):
    return WindowState(monitor.handle, os.getpid(), width=monitor.width, height=monitor.height,
                       origin_x=monitor.left, origin_y=monitor.top,
                       cursor_x=cursor_x, cursor_y=cursor_y, cursor_visible=cursor_visible)


def leftmost_monitor(monitors):
    """Leftmost by virtual-screen x (a monitor left of the primary has negative x); ties go to the upper one."""
    if not monitors:raise ValueError('no monitor found')
    return min(monitors,key=lambda m:(m.left,m.top))


class _MonitorInfoStruct(C.Structure):
    _fields_=[('cbSize',W.DWORD),('rcMonitor',W.RECT),('rcWork',W.RECT),('dwFlags',W.DWORD)]


class _BitmapHeader(C.Structure):
    _fields_=[('size',W.DWORD),('width',W.LONG),('height',W.LONG),('planes',W.WORD),('bits',W.WORD),('compression',W.DWORD),
        ('image_size',W.DWORD),('xppm',W.LONG),('yppm',W.LONG),('used',W.DWORD),('important',W.DWORD)]


class MonitorBackend:
    """`status(handle)` reports a monitor as an always-admitted target owned by this process (pid = own pid)."""
    def __init__(self,*,max_long_side=None,frame_size=None):
        if os.name!='nt':raise OSError('monitor capture requires Windows')
        if max_long_side is not None and (type(max_long_side) is not int or max_long_side<16):
            raise ValueError('max_long_side must be None or an integer >= 16')
        self.max_long_side=max_long_side;self.frame_size=frame_size
        self.u=C.WinDLL('user32',use_last_error=True);self.g=C.WinDLL('gdi32',use_last_error=True)
        self.enum_proc=C.WINFUNCTYPE(W.BOOL,W.HMONITOR,W.HDC,C.POINTER(W.RECT),W.LPARAM)
        class CursorInfo(C.Structure):
            _fields_=[('cbSize',W.DWORD),('flags',W.DWORD),('hCursor',W.HANDLE),('ptScreenPos',W.POINT)]
        self.CursorInfo=CursorInfo
        for lib,name,args,result in (
            (self.u,'EnumDisplayMonitors',[W.HDC,C.POINTER(W.RECT),self.enum_proc,W.LPARAM],W.BOOL),
            (self.u,'GetMonitorInfoW',[W.HMONITOR,C.POINTER(_MonitorInfoStruct)],W.BOOL),
            (self.u,'GetCursorInfo',[C.POINTER(CursorInfo)],W.BOOL),
            (self.u,'GetDC',[W.HWND],W.HDC),(self.u,'ReleaseDC',[W.HWND,W.HDC],C.c_int),
            (self.u,'SetThreadDpiAwarenessContext',[C.c_void_p],C.c_void_p),
            (self.g,'CreateCompatibleDC',[W.HDC],W.HDC),(self.g,'DeleteDC',[W.HDC],W.BOOL),
            (self.g,'SelectObject',[W.HDC,W.HANDLE],W.HANDLE),(self.g,'DeleteObject',[W.HANDLE],W.BOOL),
            (self.g,'CreateDIBSection',[W.HDC,C.c_void_p,W.UINT,C.POINTER(C.c_void_p),W.HANDLE,W.DWORD],W.HANDLE),
            (self.g,'BitBlt',[W.HDC,C.c_int,C.c_int,C.c_int,C.c_int,W.HDC,C.c_int,C.c_int,W.DWORD],W.BOOL)):
            fn=getattr(lib,name);fn.argtypes=args;fn.restype=result

    @contextmanager
    def dpi(self):
        """Per-monitor-aware v2 on this thread: rects and the screen DC are physical pixels."""
        previous=self.u.SetThreadDpiAwarenessContext(C.c_void_p(-4))
        if not previous:raise C.WinError(C.get_last_error())
        try:yield
        finally:self.u.SetThreadDpiAwarenessContext(previous)

    def _info(self,handle):
        info=_MonitorInfoStruct();info.cbSize=C.sizeof(info)
        if not self.u.GetMonitorInfoW(handle,C.byref(info)):return None
        r=info.rcMonitor;return MonitorInfo(int(handle),r.left,r.top,r.right,r.bottom,bool(info.dwFlags&MONITORINFOF_PRIMARY))

    def monitors(self):
        handles=[]
        def visit(handle,dc,rect,data):handles.append(handle);return True
        callback=self.enum_proc(visit)
        with self.dpi():
            if not self.u.EnumDisplayMonitors(None,None,callback,0):raise C.WinError(C.get_last_error())
            return [m for m in (self._info(h) for h in handles) if m is not None]

    def status(self,handle):
        with self.dpi():
            monitor=self._info(handle)
            if monitor is None:return WindowState(handle,0,valid=False)
            ci=self.CursorInfo();ci.cbSize=C.sizeof(ci);cursor=bool(self.u.GetCursorInfo(C.byref(ci)))
        return _monitor_capture_state(monitor, cursor_x=ci.ptScreenPos.x if cursor else None,
                                      cursor_y=ci.ptScreenPos.y if cursor else None,
                                      cursor_visible=bool(cursor and ci.flags&1))

    def capture_client(self,state):
        current=self.status(state.hwnd)
        if current.rejection(state.pid) or current.geometry!=state.geometry:raise OSError('monitor changed before capture')
        target_size=(256,256) if self.max_long_side is None else aspect_fit_even(current.width,current.height,self.max_long_side)
        original=self.grab(current)
        if self.frame_size==(448,768):
            from ..core.vision_geometry import LetterboxTransform
            return reject_black(LetterboxTransform.from_source((current.height,current.width)).apply(np.asarray(original,dtype=np.uint8).transpose(2,0,1)))
        resized=original.resize(target_size,Image.Resampling.BILINEAR)
        return reject_black(np.asarray(resized,dtype=np.uint8).transpose(2,0,1).copy())

    def grab(self,current):
        """Full-resolution RGB copy of the monitor described by `current` (a status() result)."""
        width,height=current.width,current.height
        with self.dpi():
            screen=self.u.GetDC(None)
            if not screen:raise C.WinError(C.get_last_error())
            memory=bitmap=previous=None
            try:
                memory=self.g.CreateCompatibleDC(screen)
                if not memory:raise C.WinError(C.get_last_error())
                header=_BitmapHeader(C.sizeof(_BitmapHeader),width,-height,1,32,0,0,0,0,0,0)
                bits=C.c_void_p();bitmap=self.g.CreateDIBSection(screen,C.byref(header),0,C.byref(bits),None,0)
                if not bitmap or not bits.value:raise C.WinError(C.get_last_error())
                previous=self.g.SelectObject(memory,bitmap)
                if not previous or previous==C.c_void_p(-1).value:raise C.WinError(C.get_last_error())
                if not self.g.BitBlt(memory,0,0,width,height,screen,current.origin_x,current.origin_y,SRCCOPY):raise OSError('BitBlt monitor copy failed')
                raw=C.string_at(bits,width*height*4)
            finally:
                if previous and previous!=C.c_void_p(-1).value:self.g.SelectObject(memory,previous)
                if bitmap:self.g.DeleteObject(bitmap)
                if memory:self.g.DeleteDC(memory)
                self.u.ReleaseDC(None,screen)
        # Decode BGRX straight into RGB: about 3x faster than a strided numpy view at 1080p.
        return Image.frombuffer('RGB',(width,height),raw,'raw','BGRX',0,1)


class MonitorSegment(WindowSegment):
    """Window-capture segment format (screen-only, all loss masks false); capture_json names the monitor instead of an HWND/PID.
    source_kind stays window_capture: ReplayEnv and the training window reader accept only that kind for captured screens."""
    def _marker_fields(self):
        fields=super()._marker_fields();capture=json.loads(fields['capture_json'])
        frame=self.frames[-1]   # geometry is fixed within a segment (a change drops and splits)
        for key in ('hwnd','pid'):capture.pop(key)
        capture.update(capture_target='monitor',monitor=dict(left=frame['client_origin_x'],top=frame['client_origin_y'],
            width=frame['client_width'],height=frame['client_height']))
        fields['capture_json']=json.dumps(capture);return fields
