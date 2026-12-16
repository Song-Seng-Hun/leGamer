"""Read-only Windows capture boundary. No desktop capture or input synthesis."""
from contextlib import contextmanager
from dataclasses import dataclass
import ctypes as C
from ctypes import wintypes as W
import os
from typing import Protocol
import numpy as np
from PIL import Image
from ..core.schema import ns
from ..core.vision_geometry import CANVAS_HW,LetterboxTransform
from ..dataset.mixed import aspect_fit_even


@dataclass(frozen=True)
class WindowState:
    hwnd: int
    pid: int
    valid: bool = True
    visible: bool = True
    minimized: bool = False
    foreground: bool = True
    width: int = 0
    height: int = 0
    origin_x: int = 0
    origin_y: int = 0
    cursor_x: int | None = None
    cursor_y: int | None = None
    cursor_visible: bool = False

    @property
    def geometry(self):
        return self.width,self.height,self.origin_x,self.origin_y

    def rejection(self,pid,*,shell_focus=None):
        if not self.valid or self.pid!=pid:return 'window_closed_or_replaced'
        if self.minimized:return 'minimized'
        if not self.visible:return 'hidden'
        if self.width<2 or self.height<2:return 'empty_client'
        if not self.foreground and (shell_focus is None or not shell_focus()):return 'focus_lost'
        return None

    def cursor_metadata(self):
        inside=(self.cursor_x is not None and self.cursor_y is not None and
                self.origin_x<=self.cursor_x<self.origin_x+self.width and
                self.origin_y<=self.cursor_y<self.origin_y+self.height)
        valid=bool(inside and self.cursor_visible)
        return dict(client_width=self.width,client_height=self.height,
            client_origin_x=self.origin_x,client_origin_y=self.origin_y,
            cursor_u=(self.cursor_x-self.origin_x)/(self.width-1) if valid else None,
            cursor_v=(self.cursor_y-self.origin_y)/(self.height-1) if valid else None,
            cursor_valid=valid,cursor_in_client=bool(inside),cursor_visible=self.cursor_visible)


@dataclass(frozen=True)
class ForegroundWindow:
    state: WindowState
    title: str
    class_name: str


def capture_foreground(candidate):
    """Admit only the current captureable foreign client; never search behind shell/UI."""
    if candidate is None:return None
    state=candidate.state
    if state.pid<=0 or state.pid==os.getpid() or state.rejection(state.pid):return None
    if candidate.class_name in {'Shell_TrayWnd','Shell_SecondaryTrayWnd','Progman','WorkerW','NotifyIconOverflowWindow'}:return None
    return candidate


class CaptureTargetChanged(OSError):
    def __init__(self,reason):
        super().__init__(reason)
        self.drop_reason='capture_'+reason


def require_capture_target(current,expected,*,shell_focus=None):
    reason=current.rejection(expected.pid,shell_focus=shell_focus)
    if reason:raise CaptureTargetChanged(reason)
    if current.geometry!=expected.geometry:raise CaptureTargetChanged('geometry_changed')


class CaptureBackend(Protocol):
    def status(self,hwnd:int)->WindowState: ...
    def capture_client(self,state:WindowState)->np.ndarray: ...


class QPCClock:
    def __init__(self):
        if os.name!='nt':raise OSError('QPC requires Windows')
        self.kernel=C.WinDLL('kernel32',use_last_error=True)
        for name in ('QueryPerformanceFrequency','QueryPerformanceCounter'):
            fn=getattr(self.kernel,name);fn.argtypes=[C.POINTER(C.c_longlong)];fn.restype=W.BOOL
        value=C.c_longlong()
        if not self.kernel.QueryPerformanceFrequency(C.byref(value)) or value.value<=0:raise C.WinError(C.get_last_error())
        self.frequency=value.value
        if not self.kernel.QueryPerformanceCounter(C.byref(value)):raise C.WinError(C.get_last_error())
        self.origin_ticks=value.value;self.last_ns=0

    def now_ns(self):
        value=C.c_longlong()
        if not self.kernel.QueryPerformanceCounter(C.byref(value)):raise C.WinError(C.get_last_error())
        result=(value.value-self.origin_ticks)*1_000_000_000//self.frequency
        ns(result)
        if result<self.last_ns:raise RuntimeError('QPC went backwards')
        self.last_ns=result;return result

    def metadata(self):return dict(kind='qpc',frequency=self.frequency,origin_ticks=self.origin_ticks)


SHELL_PROCESS_NAMES = frozenset({
    'explorer.exe',
    'shellexperiencehost.exe',
    'startmenuexperiencehost.exe',
    'searchhost.exe',
    'searchapp.exe',
    'textinputhost.exe',
    'lockapp.exe',
})


def is_ignored_shell_process(name):
    """Return True for Windows desktop/taskbar/shell processes that are not target games."""
    if not name or not isinstance(name, str):
        return True
    return os.path.basename(name).lower() in SHELL_PROCESS_NAMES


def _automatic_tracking_attributes(attributes):
    """Taskbar/app eligibility for automatic metadata/audio, not manual choice."""
    style=attributes.get('ex_style',0)
    if style is None or style&(0x08000000|0x20) or attributes.get('cloaked',False) is not False:return False
    # APPWINDOW explicitly requests an app button, including an owned app.
    return bool(style&0x00040000) or (attributes.get('owner',0)==0 and not style&0x80)


class Win32Backend:
    """PrintWindow to private DIB. A failed render is a drop, never a screen fallback."""
    def __init__(self,*,max_long_side=None,frame_size=None):
        if os.name!='nt':raise OSError('Win32 capture requires Windows')
        if max_long_side is not None and (type(max_long_side) is not int or max_long_side<16):
            raise ValueError('max_long_side must be None or an integer >= 16')
        self.max_long_side=max_long_side;self.frame_size=frame_size
        self.u=C.WinDLL('user32',use_last_error=True);self.g=C.WinDLL('gdi32',use_last_error=True)
        self.k=C.WinDLL('kernel32',use_last_error=True)
        self.dwm=C.WinDLL('dwmapi',use_last_error=True)
        self.dwm.DwmGetWindowAttribute.argtypes=[W.HWND,W.DWORD,C.c_void_p,W.DWORD]
        self.dwm.DwmGetWindowAttribute.restype=W.LONG  # HRESULT
        self.get_ex_style=getattr(self.u,'GetWindowLongPtrW' if C.sizeof(C.c_void_p)==8 else 'GetWindowLongW')
        self.get_ex_style.argtypes=[W.HWND,C.c_int];self.get_ex_style.restype=C.c_ssize_t
        self.k.OpenProcess.argtypes=[W.DWORD,W.BOOL,W.DWORD];self.k.OpenProcess.restype=W.HANDLE
        self.k.CloseHandle.argtypes=[W.HANDLE];self.k.CloseHandle.restype=W.BOOL
        self.k.QueryFullProcessImageNameW.argtypes=[W.HANDLE,W.DWORD,W.LPWSTR,C.POINTER(W.DWORD)]
        self.k.QueryFullProcessImageNameW.restype=W.BOOL
        signatures={
            'IsWindow':([W.HWND],W.BOOL),'IsWindowVisible':([W.HWND],W.BOOL),'IsIconic':([W.HWND],W.BOOL),
            'GetWindow':([W.HWND,W.UINT],W.HWND),'GetForegroundWindow':([],W.HWND),'GetClientRect':([W.HWND,C.POINTER(W.RECT)],W.BOOL),
            'ClientToScreen':([W.HWND,C.POINTER(W.POINT)],W.BOOL),
            'GetWindowThreadProcessId':([W.HWND,C.POINTER(W.DWORD)],W.DWORD),
            'GetClassNameW':([W.HWND,W.LPWSTR,C.c_int],C.c_int),
            'GetWindowTextLengthW':([W.HWND],C.c_int),'GetWindowTextW':([W.HWND,W.LPWSTR,C.c_int],C.c_int),
            'GetDC':([W.HWND],W.HDC),'ReleaseDC':([W.HWND,W.HDC],C.c_int),
            'PrintWindow':([W.HWND,W.HDC,W.UINT],W.BOOL),'GetAncestor':([W.HWND,W.UINT],W.HWND),
        }
        for name,(args,result) in signatures.items():
            fn=getattr(self.u,name);fn.argtypes=args;fn.restype=result
        self.callback_type=C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
        self.u.EnumWindows.argtypes=[self.callback_type,W.LPARAM];self.u.EnumWindows.restype=W.BOOL
        self.u.SetThreadDpiAwarenessContext.argtypes=[C.c_void_p];self.u.SetThreadDpiAwarenessContext.restype=C.c_void_p
        class CursorInfo(C.Structure):
            _fields_=[('cbSize',W.DWORD),('flags',W.DWORD),('hCursor',W.HANDLE),('ptScreenPos',W.POINT)]
        self.CursorInfo=CursorInfo;self.u.GetCursorInfo.argtypes=[C.POINTER(CursorInfo)];self.u.GetCursorInfo.restype=W.BOOL
        for name,args,result in (
            ('CreateCompatibleDC',[W.HDC],W.HDC),('DeleteDC',[W.HDC],W.BOOL),
            ('SelectObject',[W.HDC,W.HANDLE],W.HANDLE),('DeleteObject',[W.HANDLE],W.BOOL),
            ('CreateDIBSection',[W.HDC,C.c_void_p,W.UINT,C.POINTER(C.c_void_p),W.HANDLE,W.DWORD],W.HANDLE)):
            fn=getattr(self.g,name);fn.argtypes=args;fn.restype=result

    @contextmanager
    def dpi(self):
        previous=self.u.SetThreadDpiAwarenessContext(C.c_void_p(-4))
        if not previous:raise C.WinError(C.get_last_error())
        try:yield
        finally:self.u.SetThreadDpiAwarenessContext(previous)

    def status(self,hwnd):
        with self.dpi():
            if not self.u.IsWindow(hwnd):return WindowState(hwnd,0,valid=False)
            pid=W.DWORD();self.u.GetWindowThreadProcessId(hwnd,C.byref(pid))
            rect=W.RECT();point=W.POINT();ci=self.CursorInfo();ci.cbSize=C.sizeof(ci)
            if not self.u.GetClientRect(hwnd,C.byref(rect)) or not self.u.ClientToScreen(hwnd,C.byref(point)):
                return WindowState(hwnd,pid.value,valid=False)
            cursor=bool(self.u.GetCursorInfo(C.byref(ci)))
            return WindowState(hwnd,pid.value,visible=bool(self.u.IsWindowVisible(hwnd)),minimized=bool(self.u.IsIconic(hwnd)),
                foreground=self.u.GetForegroundWindow()==hwnd,width=rect.right-rect.left,height=rect.bottom-rect.top,
                origin_x=point.x,origin_y=point.y,cursor_x=ci.ptScreenPos.x if cursor else None,
                cursor_y=ci.ptScreenPos.y if cursor else None,cursor_visible=bool(cursor and ci.flags&1))

    def process_name(self,pid):
        """Read-only lookup of a process executable basename (e.g. 'eldenring.exe')."""
        if type(pid) is not int or pid<=0:return ''
        handle=self.k.OpenProcess(0x1000,False,pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:return ''
        try:
            size=W.DWORD(1024);buf=C.create_unicode_buffer(size.value)
            if not self.k.QueryFullProcessImageNameW(handle,0,buf,C.byref(size)):return ''
            return os.path.basename(buf.value)
        finally:
            self.k.CloseHandle(handle)

    def foreground_process_name(self,*,monitor_rect=None):
        """Read-only lookup of the topmost non-shell app executable (ignoring desktop/taskbar).

        If the foreground window is self or Windows shell (e.g. taskbar clicked to start recording),
        walks visible non-minimized windows in Z-order and prefers windows overlapping monitor_rect.
        """
        candidate=self.foreground_window()
        if candidate is None:candidate=self.topmost_window(monitor_rect=monitor_rect)
        return self.process_name(candidate.state.pid) if candidate is not None else ''

    def _tracking_attributes(self,hwnd):
        C.set_last_error(0)
        style=self.get_ex_style(hwnd,-20)  # GWL_EXSTYLE; 0 is also valid.
        if style==0 and C.get_last_error():style=None
        cloaked=W.DWORD()
        hr=self.dwm.DwmGetWindowAttribute(hwnd,14,C.byref(cloaked),C.sizeof(cloaked))
        C.set_last_error(0)
        owner=self.u.GetWindow(hwnd,4)  # GW_OWNER, not the parent/ancestor.
        owner=None if not owner and C.get_last_error() else int(owner or 0)
        return dict(ex_style=style,cloaked=bool(cloaked.value) if hr==0 else None,owner=owner)

    def topmost_window(self,*,monitor_rect=None):
        """Metadata/audio target in Z-order; never an admission for window capture.

        Ignore own UI and shell/minimized/empty windows. With a monitor rectangle,
        prefer an overlapping candidate, matching the existing folder-name rule.
        """
        first=None
        for row in self.list_windows():
            if row['pid']<=0 or row['pid']==os.getpid() or not row.get('visible',True) or row.get('minimized'):continue
            if not _automatic_tracking_attributes(row):continue
            w,h,ox,oy=row['client_rect']
            if w<2 or h<2 or is_ignored_shell_process(self.process_name(row['pid'])):continue
            state=WindowState(row['hwnd'],row['pid'],foreground=False,width=w,height=h,origin_x=ox,origin_y=oy)
            candidate=ForegroundWindow(state,row['title'],'topmost')
            if first is None:first=candidate
            if monitor_rect is None:return candidate
            ml,mt,mr,mb=monitor_rect
            if not (ox+w<=ml or ox>=mr or oy+h<=mt or oy>=mb):return candidate
        return first

    def foreground_handle(self):
        return int(self.u.GetForegroundWindow() or 0)

    def shell_has_focus(self):
        """Recognize the taskbar, notification overflow and this tray's own popup."""
        hwnd=self.u.GetForegroundWindow()
        if not hwnd:return False
        kind=C.create_unicode_buffer(128)
        self.u.GetClassNameW(hwnd,kind,len(kind))
        pid=W.DWORD()
        self.u.GetWindowThreadProcessId(hwnd,C.byref(pid))
        if kind.value in ('Shell_TrayWnd','Shell_SecondaryTrayWnd','NotifyIconOverflowWindow','TopLevelWindowForOverflowXamlIsland'):
            return self.process_name(pid.value).lower() in ('explorer.exe','shellexperiencehost.exe')
        return pid.value==os.getpid() and kind.value.startswith('Qt') and 'Popup' in kind.value

    def foreground_snapshot(self):
        """Local diagnostics for the raw Win32 foreground, including shell windows."""
        hwnd=self.u.GetForegroundWindow()
        pid=W.DWORD()
        title=C.create_unicode_buffer(256)
        kind=C.create_unicode_buffer(128)
        if hwnd:
            self.u.GetWindowThreadProcessId(hwnd,C.byref(pid))
            self.u.GetClassNameW(hwnd,kind,len(kind))
            # Own windows can synchronously call back into the GUI owner.
            if pid.value and pid.value!=os.getpid():
                self.u.GetWindowTextW(hwnd,title,len(title))
        return dict(hwnd=int(hwnd or 0),pid=pid.value,process_name=self.process_name(pid.value),
                    title=title.value,class_name=kind.value)

    def foreground_window(self):
        """Foreground metadata only; no Z-order fallback and no screenshot."""
        hwnd=self.u.GetForegroundWindow()
        if not hwnd:return None
        state=self.status(hwnd)
        # Do not issue cross-thread WM_GETTEXT to our own GUI while it waits on I/O shutdown.
        if state.pid==os.getpid() or state.rejection(state.pid):return None
        if is_ignored_shell_process(self.process_name(state.pid)):return None
        if not _automatic_tracking_attributes(self._tracking_attributes(hwnd)):return None
        kind=C.create_unicode_buffer(256)
        if not self.u.GetClassNameW(hwnd,kind,len(kind)):return None
        if capture_foreground(ForegroundWindow(state,'',kind.value)) is None:return None
        title=C.create_unicode_buffer(1024);self.u.GetWindowTextW(hwnd,title,len(title))
        # The foreground may have changed while metadata was read. Defer to next tick.
        if self.u.GetForegroundWindow()!=hwnd:return None
        return ForegroundWindow(state,title.value,kind.value)

    def list_windows(self):
        result=[]
        def visit(hwnd,unused):
            state=self.status(hwnd)
            if state.visible and state.pid!=os.getpid():
                # Never synchronously request our GUI title while it waits for I/O.
                size=self.u.GetWindowTextLengthW(hwnd)+1;title=C.create_unicode_buffer(size)
                self.u.GetWindowTextW(hwnd,title,size)
                result.append(dict(hwnd=int(hwnd),title=title.value,pid=state.pid,
                    client_rect=state.geometry,visible=state.visible,minimized=state.minimized,
                    **self._tracking_attributes(hwnd)))
            return True
        callback=self.callback_type(visit)
        if not self.u.EnumWindows(callback,0):raise C.WinError(C.get_last_error())
        return result

    def capture_client(self,state,*,shell_focus=None):
        current=self.status(state.hwnd)
        require_capture_target(current,state,shell_focus=shell_focus)
        return self._render_client(current)

    def _render_client(self,state):
        # Test-only direct render is used solely for a self-owned HWND when focus is contested.
        class BitmapHeader(C.Structure):
            _fields_=[('size',W.DWORD),('width',W.LONG),('height',W.LONG),('planes',W.WORD),
                ('bits',W.WORD),('compression',W.DWORD),('image_size',W.DWORD),('xppm',W.LONG),
                ('yppm',W.LONG),('used',W.DWORD),('important',W.DWORD)]
        class BitmapInfo(C.Structure):_fields_=[('header',BitmapHeader),('colors',W.DWORD*3)]
        with self.dpi():
            dc=self.u.GetDC(state.hwnd)
            if not dc:raise C.WinError(C.get_last_error())
            memory=None;bitmap=None;previous=None
            try:
                memory=self.g.CreateCompatibleDC(dc)
                if not memory:raise C.WinError(C.get_last_error())
                info=BitmapInfo();info.header=BitmapHeader(C.sizeof(BitmapHeader),state.width,-state.height,1,32,0,0,0,0,0,0)
                bits=C.c_void_p();bitmap=self.g.CreateDIBSection(dc,C.byref(info),0,C.byref(bits),None,0)
                if not bitmap or not bits.value:raise C.WinError(C.get_last_error())
                previous=self.g.SelectObject(memory,bitmap)
                if not previous or previous==C.c_void_p(-1).value:raise C.WinError(C.get_last_error())
                C.memset(bits,0,state.width*state.height*4)
                if not self.u.PrintWindow(state.hwnd,memory,3):raise OSError('PrintWindow client render failed')
                raw=C.string_at(bits,state.width*state.height*4)
                rgb=np.frombuffer(raw,np.uint8).reshape(state.height,state.width,4)[:,:,:3][:,:,::-1]
                if self.frame_size==CANVAS_HW:
                    return LetterboxTransform.from_source((state.height,state.width)).apply(rgb.transpose(2,0,1))
                target_size=(256,256) if self.max_long_side is None else aspect_fit_even(state.width,state.height,self.max_long_side)
                resized=Image.fromarray(rgb).resize(target_size,Image.Resampling.BILINEAR)
                return np.asarray(resized,dtype=np.uint8).transpose(2,0,1).copy()
            finally:
                if previous and previous!=C.c_void_p(-1).value:self.g.SelectObject(memory,previous)
                if bitmap:self.g.DeleteObject(bitmap)
                if memory:self.g.DeleteDC(memory)
                self.u.ReleaseDC(state.hwnd,dc)
