"""Opt-in physical-input observation; no desktop input synthesis or text decoding."""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
from collections import deque
import ctypes as C
from ctypes import wintypes as W
import os,threading
from ..core.action_registry import PHYSICAL_CHANNELS
from ..core.codec import SCAN_CODES
from ..core.window_labels import SOURCES,input_snapshot
from .session import ObservedInput


class BufferedInputObserver:
    """Injectable bounded observer. emit() never stores input outside the target.

    state_reader returns (held[112], supported[112]) or None for unknown initial
    state. Tests inject it; native code reads physical state outside hook callbacks.
    """
    capture_input=True
    def __init__(self,hwnd,backend,clock,*,state_reader=None,control_source='demo',queue_limit=8192,action_format=ACTION_WIRE_FORMAT):
        if control_source not in SOURCES or type(queue_limit) is not int or queue_limit<1:raise ValueError('invalid observer config')
        if action_format!=ACTION_WIRE_FORMAT:raise ValueError('unknown observer action format')
        self.action_format=action_format
        self.hwnd=hwnd;self.backend=backend;self.clock=clock;self.pid=backend.status(hwnd).pid
        self.state_reader=state_reader;self.control_source=control_source;self.queue_limit=queue_limit
        self.lock=threading.RLock();self.queue=deque();self.accepting=False;self.geometry=None;self.epoch=0
        self.observed_until_ns=0;self.last_cursor=None;self.error=None;self.closed=False
    def _now(self):
        # Callbacks share QPC origin, not QPCClock's mutable last_ns cursor.
        if hasattr(self.clock,'kernel'):
            ticks=C.c_longlong()
            if not self.clock.kernel.QueryPerformanceCounter(C.byref(ticks)):raise C.WinError(C.get_last_error())
            return (ticks.value-self.clock.origin_ticks)*1_000_000_000//self.clock.frequency
        return self.clock.now_ns()
    def _append(self,kind,channel='',value=None):
        if len(self.queue)>=self.queue_limit:
            self.error='input queue overflow; observation completeness lost';self.accepting=False
            raise RuntimeError(self.error)
        now=self._now();self.queue.append(ObservedInput(self.hwnd,self.pid,now,now,kind,channel,value,self.action_format))
    def _invalidate(self,reason):
        if self.accepting:self._append('boundary',value=dict(control_source=self.control_source,reason=reason))
        self.accepting=False;self.last_cursor=None
    def reset(self):
        with self.lock:self.queue.clear();self.accepting=False;self.last_cursor=None;self.geometry=None
    def set_control_source(self,source):
        if source not in SOURCES:raise ValueError('unknown control source')
        with self.lock:
            self.control_source=source;self._append('boundary',value=dict(control_source=source,reason='control_source_changed'))
            self.accepting=False;self.last_cursor=None
    def emit(self,kind,channel='',value=None):
        with self.lock:
            if self.closed or not self.accepting:return
            state=self.backend.status(self.hwnd)
            reason=state.rejection(self.pid)
            if reason or state.geometry!=self.geometry:self._invalidate(reason or 'geometry_changed');return
            self._append(kind,channel,value)
            if kind=='unsupported':self.accepting=False;self.last_cursor=None
    def poll(self,state,clock):
        with self.lock:
            if self.closed:raise RuntimeError('observer closed')
            if self.error:raise RuntimeError(self.error)
            if state.rejection(self.pid):self._invalidate(state.rejection(self.pid));return ()
            if self.accepting and state.geometry!=self.geometry:self._invalidate('geometry_changed')
            if not self.accepting:
                self.epoch+=1;self.geometry=state.geometry
                self.last_cursor=(state.cursor_x-state.origin_x,state.cursor_y-state.origin_y) if state.cursor_metadata()['cursor_valid'] else None
                physical=self.state_reader() if self.state_reader else None
                if physical is not None:
                    held,supported=physical
                    value=dict(held=list(held),supported=list(supported),control_source=self.control_source,epoch=self.epoch)
                    value['action_format']=ACTION_WIRE_FORMAT
                    value['motion_source']=getattr(self,'motion_source','cursor_pixels')
                    value=input_snapshot(value,action_format=self.action_format)
                    self._append('input_state',value=value)
                self.accepting=True
            after=self.backend.status(self.hwnd)
            if after.rejection(self.pid) or after.geometry!=state.geometry:self._invalidate(after.rejection(self.pid) or 'geometry_changed')
            self.observed_until_ns=self._now()
            events=tuple(self.queue);self.queue.clear();return events
    def close(self):
        with self.lock:self.closed=True;self.accepting=False;self.queue.clear()


U32=C.c_uint32;UPTR=C.c_size_t
class KBDLLHOOKSTRUCT(C.Structure):
    _fields_=[('vkCode',U32),('scanCode',U32),('flags',U32),('time',U32),('dwExtraInfo',UPTR)]
class MSLLHOOKSTRUCT(C.Structure):
    _fields_=[('pt',W.POINT),('mouseData',U32),('flags',U32),('time',U32),('dwExtraInfo',UPTR)]


class Win32InputObserver(BufferedInputObserver):
    """Explicit opt-in target-filtered physical hooks with a dedicated message loop.

    QPC timestamps measure callback observation time, not a reconstructed hardware
    timestamp. Hook stalls/desktop transitions cannot be certified by this API.
    """
    def __init__(self,hwnd,backend,clock,*,enabled=False,api=None,control_source='demo',monitor_mode=False,action_format=ACTION_WIRE_FORMAT):
        if enabled is not True:raise PermissionError('input capture requires explicit opt-in')
        super().__init__(hwnd,backend,clock,state_reader=self._read_state,control_source=control_source,action_format=action_format)
        self.monitor_mode=bool(monitor_mode)
        self.api=api;self.thread=None;self.thread_id=None;self.ready=threading.Event();self.closing=threading.Event();self.callbacks=[]
        self.scan_names={scan:name for name,scan in SCAN_CODES.items()}
    def poll(self,state,clock):
        # A monitor is not an HWND. Its physical cursor bounds own input admission.
        if self.monitor_mode and not state.cursor_metadata()['cursor_in_client']:
            with self.lock:
                if self.closed:raise RuntimeError('observer closed')
                if self.error:raise RuntimeError(self.error)
                self._invalidate('cursor_outside_monitor');self.observed_until_ns=self._now()
                events=tuple(self.queue);self.queue.clear();return events
        return super().poll(state,clock)
    def _read_state(self):
        if self.api is None:return None
        held=[];supported=[]
        for name in PHYSICAL_CHANNELS:
            vk={'LMB':1,'RMB':2,'MMB':4}.get(name)
            scan=SCAN_CODES.get(name)
            if vk is None and scan is not None:vk=self.api.MapVirtualKeyW(scan,3)
            supported.append(bool(vk));held.append(bool(vk and self.api.GetAsyncKeyState(vk)&0x8000))
        return held,supported
    def handle_keyboard(self,message,event):
        if self.monitor_mode and not self.backend.status(self.hwnd).cursor_metadata()['cursor_in_client']:
            self.emit('unsupported',value='cursor_outside_monitor');return
        if message not in (0x100,0x101,0x104,0x105):return
        if event.flags&0x10:self.emit('unsupported',value='injected_keyboard');return
        scan=int(event.scanCode)|(0xe000 if event.flags&1 else 0);name=self.scan_names.get(scan)
        if name is None:self.emit('unsupported',value='unsupported_keyboard_channel');return
        self.emit('down' if message in (0x100,0x104) else 'up',name)
    def handle_mouse(self,message,event):
        # Buttons/wheel on a title bar or outside the client cannot be expressed
        # by the UI client-pixel profile, even while the HWND remains foreground.
        with self.lock:
            if not self.accepting or self.closed:return
            state=self.backend.status(self.hwnd)
            if state.rejection(self.pid) or state.geometry!=self.geometry:self._invalidate(state.rejection(self.pid) or 'geometry_changed');return
            if not (state.origin_x<=event.pt.x<state.origin_x+state.width and state.origin_y<=event.pt.y<state.origin_y+state.height):
                self.emit('unsupported',value='cursor_outside_client');return
        if event.flags&1:self.emit('unsupported',value='injected_mouse');return
        if message==0x200:
            with self.lock:
                if not self.accepting or self.closed:return
                state=self.backend.status(self.hwnd)
                if state.rejection(self.pid) or state.geometry!=self.geometry:self._invalidate(state.rejection(self.pid) or 'geometry_changed');return
                point=(int(event.pt.x)-state.origin_x,int(event.pt.y)-state.origin_y)
                if not (0<=point[0]<state.width and 0<=point[1]<state.height):self.emit('unsupported',value='cursor_outside_client');return
                if self.last_cursor is None:self.emit('unsupported',value='unknown_cursor_origin');return
                delta=(point[0]-self.last_cursor[0],point[1]-self.last_cursor[1]);self.last_cursor=point
                if delta!=(0,0):self._append('move',value=delta)
        elif message in (0x201,0x202,0x204,0x205,0x207,0x208):
            name={0x201:'LMB',0x202:'LMB',0x204:'RMB',0x205:'RMB',0x207:'MMB',0x208:'MMB'}[message]
            self.emit('down' if message in (0x201,0x204,0x207) else 'up',name)
        elif message==0x20a:
            detents=C.c_int16((int(event.mouseData)>>16)&0xffff).value/120
            self.emit('wheel',value=int(detents) if detents.is_integer() else detents)
        elif message in (0x20b,0x20c,0x20e):self.emit('unsupported',value='unsupported_mouse_channel')
    def handle_window_event(self,event,hwnd):
        with self.lock:
            if self.closed:return
            if event==3 and not self.monitor_mode and hwnd!=self.hwnd:self._invalidate('focus_lost')
            elif hwnd==self.hwnd and event in (0x16,0x8001,0x800b):
                state=self.backend.status(self.hwnd)
                if state.rejection(self.pid) or state.geometry!=self.geometry:self._invalidate(state.rejection(self.pid) or 'geometry_changed')
    def start(self):
        if self.thread is not None:raise RuntimeError('input observer already started')
        if self.api is not None:raise RuntimeError('parser stubs cannot install hooks')
        if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):
            raise PermissionError('native input observation prohibited in tests/headless')
        if os.name!='nt':raise OSError('Windows required')
        if self.closed:raise RuntimeError('observer closed')
        self.thread=threading.Thread(target=self._run,daemon=True,name='legamer-input-observer');self.thread.start()
        if not self.ready.wait(2.) or self.error:
            self.close();raise OSError('input observer failed: '+str(self.error))
    def _run(self):
        user=C.WinDLL('user32',use_last_error=True);kernel=C.WinDLL('kernel32',use_last_error=True);hooks=[];events=[]
        callback_type=C.WINFUNCTYPE(C.c_ssize_t,C.c_int,W.WPARAM,W.LPARAM)
        win_callback=C.WINFUNCTYPE(None,W.HANDLE,W.DWORD,W.HWND,W.LONG,W.LONG,W.DWORD,W.DWORD)
        user.SetWindowsHookExW.argtypes=[C.c_int,callback_type,W.HINSTANCE,W.DWORD];user.SetWindowsHookExW.restype=W.HANDLE
        user.CallNextHookEx.argtypes=[W.HANDLE,C.c_int,W.WPARAM,W.LPARAM];user.CallNextHookEx.restype=C.c_ssize_t
        user.UnhookWindowsHookEx.argtypes=[W.HANDLE];user.UnhookWindowsHookEx.restype=W.BOOL
        user.GetMessageW.argtypes=[C.POINTER(W.MSG),W.HWND,W.UINT,W.UINT];user.GetMessageW.restype=C.c_int
        user.PeekMessageW.argtypes=[C.POINTER(W.MSG),W.HWND,W.UINT,W.UINT,W.UINT];user.PeekMessageW.restype=W.BOOL
        user.TranslateMessage.argtypes=[C.POINTER(W.MSG)];user.DispatchMessageW.argtypes=[C.POINTER(W.MSG)];user.DispatchMessageW.restype=C.c_ssize_t
        user.SetWinEventHook.argtypes=[W.DWORD,W.DWORD,W.HMODULE,win_callback,W.DWORD,W.DWORD,W.DWORD];user.SetWinEventHook.restype=W.HANDLE
        user.UnhookWinEvent.argtypes=[W.HANDLE];user.UnhookWinEvent.restype=W.BOOL
        user.MapVirtualKeyW.argtypes=[W.UINT,W.UINT];user.MapVirtualKeyW.restype=W.UINT
        user.GetAsyncKeyState.argtypes=[C.c_int];user.GetAsyncKeyState.restype=C.c_int16
        kernel.GetCurrentThreadId.restype=W.DWORD;kernel.GetModuleHandleW.argtypes=[W.LPCWSTR];kernel.GetModuleHandleW.restype=W.HMODULE
        try:
            self.api=user;self.thread_id=kernel.GetCurrentThreadId();msg=W.MSG();user.PeekMessageW(C.byref(msg),None,0,0,0)
            def key(code,message,pointer):
                if code>=0:
                    try:self.handle_keyboard(message,C.cast(pointer,C.POINTER(KBDLLHOOKSTRUCT)).contents)
                    except Exception as error:self.error=str(error);self.accepting=False
                return user.CallNextHookEx(None,code,message,pointer)
            def mouse(code,message,pointer):
                if code>=0:
                    try:self.handle_mouse(message,C.cast(pointer,C.POINTER(MSLLHOOKSTRUCT)).contents)
                    except Exception as error:self.error=str(error);self.accepting=False
                return user.CallNextHookEx(None,code,message,pointer)
            def window(hook,event,hwnd,*unused):
                try:self.handle_window_event(int(event),int(hwnd or 0))
                except Exception as error:self.error=str(error);self.accepting=False
            self.callbacks=[callback_type(key),callback_type(mouse),win_callback(window)]
            for kind,callback in zip((13,14),self.callbacks):
                hook=user.SetWindowsHookExW(kind,callback,kernel.GetModuleHandleW(None),0)
                if not hook:raise C.WinError(C.get_last_error())
                hooks.append(hook)
            for event in (3,0x16,0x8001,0x800b):
                hook=user.SetWinEventHook(event,event,None,self.callbacks[2],0,0,0)
                if not hook:raise C.WinError(C.get_last_error())
                events.append(hook)
            self.ready.set()
            while not self.closing.is_set():
                result=user.GetMessageW(C.byref(msg),None,0,0)
                if result==0:break
                if result<0:raise C.WinError(C.get_last_error())
                user.TranslateMessage(C.byref(msg));user.DispatchMessageW(C.byref(msg))
            if not self.closing.is_set():self.error='input observer message loop ended unexpectedly'
        except Exception as error:self.error=str(error);self.ready.set()
        finally:
            for hook in events:user.UnhookWinEvent(hook)
            for hook in hooks:user.UnhookWindowsHookEx(hook)
    def close(self):
        self.closing.set();super().close()
        if self.thread and self.thread.is_alive() and self.thread_id:
            user=C.WinDLL('user32',use_last_error=True)
            user.PostThreadMessageW.argtypes=[W.DWORD,W.UINT,W.WPARAM,W.LPARAM];user.PostThreadMessageW.restype=W.BOOL
            user.PostThreadMessageW(self.thread_id,0x12,0,0)
        if self.thread:
            self.thread.join(2.)
            if self.thread.is_alive():raise RuntimeError('input observer teardown pending')
            self.thread=None;self.thread_id=None;self.callbacks.clear()
