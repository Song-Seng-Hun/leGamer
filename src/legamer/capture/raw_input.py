"""Opt-in WM_INPUT observer. Raw device counts never come from cursor subtraction."""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
import ctypes as C
from ctypes import wintypes as W
import os
from .input_observer import Win32InputObserver
from ..core.action_registry import PHYSICAL_CHANNELS
from ..core.native_channels import PHYSICAL_SCAN_CODES,SPECIAL_VKS,MOUSE_VKS

U16=C.c_uint16;U32=C.c_uint32;I32=C.c_int32
class RawHeader(C.Structure):
    _fields_=[('kind',U32),('size',U32),('device',C.c_void_p),('wparam',C.c_size_t)]
class Buttons(C.Structure):_fields_=[('flags',U16),('data',U16)]
class ButtonUnion(C.Union):_fields_=[('packed',U32),('button',Buttons)]
class RawMouse(C.Structure):
    _anonymous_=('buttons',)
    _fields_=[('flags',U16),('buttons',ButtonUnion),('raw_buttons',U32),('dx',I32),('dy',I32),('extra',U32)]
class RawKeyboard(C.Structure):
    _fields_=[('scan',U16),('flags',U16),('reserved',U16),('vk',U16),('message',U32),('extra',U32)]

class RawDevice(C.Structure):
    _fields_=[('page',U16),('usage',U16),('flags',U32),('target',W.HWND)]

def _registered_raw_devices(user):
    fn=user.GetRegisteredRawInputDevices;fn.argtypes=[C.POINTER(RawDevice),C.POINTER(U32),U32];fn.restype=U32
    count=U32()
    if fn(None,C.byref(count),C.sizeof(RawDevice))==0xffffffff or count.value>4096:raise OSError('cannot inspect Raw Input registration owner')
    devices=(RawDevice*count.value)()
    if count.value:
        got=fn(devices,C.byref(count),C.sizeof(RawDevice))
        if got==0xffffffff or got>len(devices):raise OSError('cannot inspect Raw Input registration owner')
        return tuple(devices[:got])
    return ()

class RawInputObserver(Win32InputObserver):
    def __init__(self,*args,motion_profile='UI_PIXEL',raw_backend='auto',**kwargs):
        # `backend` already names the window-status provider in the public API.
        if raw_backend not in ('auto','python','rust'):raise ValueError('unknown raw input backend')
        self.raw_backend=raw_backend;self._rust_collector=None;self._native_last_ns=0
        if motion_profile not in ('UI_PIXEL','GAME_RAW_COUNTS'):raise ValueError('unknown raw input profile')
        if kwargs.get('action_format',ACTION_WIRE_FORMAT)!=ACTION_WIRE_FORMAT:raise ValueError('Raw Input requires the Action registry')
        if motion_profile=='GAME_RAW_COUNTS' and kwargs.get('monitor_mode'):raise ValueError('raw-count recording requires a selected foreground window')
        super().__init__(*args,**kwargs);self.motion_profile=motion_profile
        self.motion_source='raw_input' if motion_profile=='GAME_RAW_COUNTS' else 'cursor_pixels'
        self.scan_names={scan:name for name,scan in PHYSICAL_SCAN_CODES.items()};self.raw_hwnd=None
    def start(self):
        # Preserve existing headless/parser-stub/start-once guards before loading a DLL.
        if self._rust_collector is not None or self.thread is not None:raise RuntimeError('input observer already started')
        if self.api is not None:raise RuntimeError('parser stubs cannot install hooks')
        if self.closed:raise RuntimeError('observer closed')
        if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):raise PermissionError('native input observation prohibited in tests/headless')
        if os.name!='nt':raise OSError('Windows required')
        if self.raw_backend!='python':
            from .rust_raw_input import RustRawInputCollector
            collector=RustRawInputCollector.available(self.queue_limit)
            if collector is not None:
                # Physical-state snapshot remains outside the packet callback, once per epoch.
                user=C.WinDLL('user32',use_last_error=True)
                user.MapVirtualKeyW.argtypes=[W.UINT,W.UINT];user.MapVirtualKeyW.restype=W.UINT
                user.GetAsyncKeyState.argtypes=[C.c_int];user.GetAsyncKeyState.restype=C.c_int16
                collector.start(self.hwnd,self.pid,self.motion_profile,self.monitor_mode)
                self._rust_collector=collector
                self.api=user
                self.ready.set()
                return
            if self.raw_backend=='rust':raise RuntimeError('Rust Raw Input unavailable')
        super().start()
    def _sync_epoch(self,clear=False):
        collector=getattr(self,'_rust_collector',None)
        if collector is not None:collector.set_epoch(self.accepting,self.geometry,self.last_cursor,clear)
    def _invalidate(self,reason):
        super()._invalidate(reason);self._sync_epoch(clear=True)
    def reset(self):
        with self.lock:
            super().reset();self._sync_epoch(clear=True)
    def set_control_source(self,source):
        with self.lock:
            super().set_control_source(source);self._sync_epoch(clear=True)
    def poll(self,state,clock):
        collector=self._rust_collector
        if collector is None:return super().poll(state,clock)
        from .rust_raw_input import event_value
        from .session import ObservedInput
        with self.lock:
            if self.closed:raise RuntimeError('observer closed')
            if self.error:raise RuntimeError(self.error)
            epoch=self.epoch;accepting=self.accepting
            try:events=collector.drain()
            except (RuntimeError,OSError) as error:
                self.error=str(error);self.accepting=False;self._sync_epoch();raise
            available=self._now()
            for event in events:
                occurred=(event.qpc_ticks-clock.origin_ticks)*1_000_000_000//clock.frequency
                occurred=max(self._native_last_ns,min(available,max(0,occurred)))
                self._native_last_ns=occurred
                kind,channel,value=event_value(event,self.scan_names)
                if kind=='boundary':value=dict(value,control_source=self.control_source)
                if len(self.queue)>=self.queue_limit:
                    self.error='input queue overflow; observation completeness lost';self.accepting=False;self._sync_epoch();raise RuntimeError(self.error)
                self.queue.append(ObservedInput(self.hwnd,self.pid,occurred,available,kind,channel,value,self.action_format))
                if kind in ('boundary','unsupported'):self.accepting=False;self.last_cursor=None
            result=super().poll(state,clock)
            if self.epoch!=epoch or self.accepting!=accepting:self._sync_epoch()
            if result:self._native_last_ns=max(self._native_last_ns,result[-1].occurred_ns)
            return result
    def close(self):
        with self.lock:
            collector=self._rust_collector
            if collector is not None:
                self.accepting=False;self._sync_epoch();collector.stop();self._rust_collector=None
            super().close()
    def _read_state(self):
        if self.api is None:return None
        held=[];supported=[]
        for name in PHYSICAL_CHANNELS:
            vk=MOUSE_VKS.get(name) or SPECIAL_VKS.get(name)
            if vk is None:vk=self.api.MapVirtualKeyW(PHYSICAL_SCAN_CODES.get(name,0),3)
            supported.append(bool(vk));held.append(bool(vk and self.api.GetAsyncKeyState(vk)&0x8000) or bool(name=='Pause' and self.api.GetAsyncKeyState(0x03)&0x8000))
        return held,supported
    def handle_raw(self,data):
        if len(data)<C.sizeof(RawHeader):raise ValueError('truncated Raw Input header')
        header=RawHeader.from_buffer_copy(data)
        if header.size!=len(data):raise ValueError('Raw Input size mismatch')
        payload=data[C.sizeof(RawHeader):]
        if header.kind==1:
            if len(payload)<C.sizeof(RawKeyboard):raise ValueError('truncated raw keyboard')
            key=RawKeyboard.from_buffer_copy(payload)
            if key.extra==0x4c474d52:return
            if key.flags&2 and key.scan in (0x2a,0x36) and key.vk in (0x10,0xff):return  # E0 fake-shift framing, not a physical key
            if key.flags&4:
                name='Pause' if key.vk in (0x13,0x03) else None
            else:name=self.scan_names.get(int(key.scan)|(0xe000 if key.flags&2 else 0))
            if key.vk in (0x15,0x19):name={0x15:'Hangul',0x19:'Hanja'}[key.vk]
            if name is None:self.emit('unsupported',value='unmapped_raw_keyboard');return
            self.emit('up' if key.flags&1 else 'down',name)
        elif header.kind==0:
            if len(payload)<C.sizeof(RawMouse):raise ValueError('truncated raw mouse')
            mouse=RawMouse.from_buffer_copy(payload)
            if mouse.extra==0x4c474d52:return
            if self.motion_profile=='GAME_RAW_COUNTS':
                if mouse.flags&1:self.emit('unsupported',value='absolute_raw_device_not_counts');return
                if mouse.dx or mouse.dy:self.emit('move',value=(int(mouse.dx),int(mouse.dy)))
            else:
                with self.lock:
                    if self.accepting:
                        state=self.backend.status(self.hwnd);point=(state.cursor_x,state.cursor_y)
                        if None in point or not state.cursor_metadata()['cursor_in_client']:self.emit('unsupported',value='cursor_outside_client');return
                        point=(point[0]-state.origin_x,point[1]-state.origin_y)
                        if self.last_cursor is not None:
                            delta=(point[0]-self.last_cursor[0],point[1]-self.last_cursor[1])
                            if any(delta):self.emit('move',value=delta)
                        self.last_cursor=point
            for name,down,up in [('LMB',1,2),('RMB',4,8),('MMB',16,32),('X1',64,128),('X2',256,512)]:
                if mouse.button.flags&down:self.emit('down',name)
                if mouse.button.flags&up:self.emit('up',name)
            wheel=C.c_int16(mouse.button.data).value/120
            if mouse.button.flags&0x400:self.emit('wheel',value=int(wheel) if wheel.is_integer() else wheel)
            if mouse.button.flags&0x800:
                # Current action carrier has only wheel_y. Preserve exact raw value,
                # mask this interval instead of silently relabeling horizontal as vertical.
                self.emit('unsupported',value={'reason':'horizontal_wheel','detents':wheel})
    def _run(self):
        user=C.WinDLL('user32',use_last_error=True);kernel=C.WinDLL('kernel32',use_last_error=True)
        callback=C.WINFUNCTYPE(C.c_ssize_t,W.HWND,W.UINT,W.WPARAM,W.LPARAM)
        class WindowClass(C.Structure):
            _fields_=[('style',W.UINT),('proc',callback),('cbClsExtra',C.c_int),('cbWndExtra',C.c_int),('instance',W.HINSTANCE),('icon',W.HICON),('cursor',W.HANDLE),('background',W.HBRUSH),('menu',W.LPCWSTR),('name',W.LPCWSTR)]
        Device=RawDevice
        user.DefWindowProcW.argtypes=[W.HWND,W.UINT,W.WPARAM,W.LPARAM];user.DefWindowProcW.restype=C.c_ssize_t
        user.GetRawInputData.argtypes=[W.HANDLE,W.UINT,C.c_void_p,C.POINTER(W.UINT),W.UINT];user.GetRawInputData.restype=W.UINT
        user.RegisterRawInputDevices.argtypes=[C.POINTER(Device),W.UINT,W.UINT];user.RegisterRawInputDevices.restype=W.BOOL
        user.RegisterClassW.argtypes=[C.POINTER(WindowClass)];user.RegisterClassW.restype=W.ATOM
        user.CreateWindowExW.argtypes=[W.DWORD,W.LPCWSTR,W.LPCWSTR,W.DWORD,C.c_int,C.c_int,C.c_int,C.c_int,W.HWND,W.HMENU,W.HINSTANCE,C.c_void_p];user.CreateWindowExW.restype=W.HWND
        user.DestroyWindow.argtypes=[W.HWND];user.UnregisterClassW.argtypes=[W.LPCWSTR,W.HINSTANCE]
        user.GetMessageW.argtypes=[C.POINTER(W.MSG),W.HWND,W.UINT,W.UINT];user.GetMessageW.restype=C.c_int
        user.DispatchMessageW.argtypes=[C.POINTER(W.MSG)];user.DispatchMessageW.restype=C.c_ssize_t
        user.TranslateMessage.argtypes=[C.POINTER(W.MSG)]
        user.MapVirtualKeyW.argtypes=[W.UINT,W.UINT];user.MapVirtualKeyW.restype=W.UINT
        user.GetAsyncKeyState.argtypes=[C.c_int];user.GetAsyncKeyState.restype=C.c_int16
        kernel.GetModuleHandleW.argtypes=[W.LPCWSTR];kernel.GetModuleHandleW.restype=W.HMODULE
        kernel.GetCurrentThreadId.restype=W.DWORD
        instance=kernel.GetModuleHandleW(None);name=f'leGamerRaw-{id(self)}';registered=False;raw_registered=False
        def proc(hwnd,message,wp,lp):
            if message==0xff:
                try:
                    size=W.UINT();header_size=C.sizeof(RawHeader)
                    if user.GetRawInputData(lp,0x10000003,None,C.byref(size),header_size)==0xffffffff:raise OSError('GetRawInputData size failed')
                    if not header_size<=size.value<=65536:raise ValueError('invalid raw packet size')
                    buf=C.create_string_buffer(size.value)
                    if user.GetRawInputData(lp,0x10000003,buf,C.byref(size),header_size)!=size.value:raise OSError('GetRawInputData copy failed')
                    self.handle_raw(buf.raw)
                except Exception as error:self.error=str(error);self.accepting=False
            return user.DefWindowProcW(hwnd,message,wp,lp)
        self.callbacks=[callback(proc)];wc=WindowClass(0,self.callbacks[0],0,0,instance,None,None,None,None,name)
        try:
            self.api=user;self.thread_id=kernel.GetCurrentThreadId()
            if any(d.page==1 and d.usage in (2,6) for d in _registered_raw_devices(user)):raise OSError('Raw Input mouse/keyboard registration already owned')
            if not user.RegisterClassW(C.byref(wc)):raise C.WinError(C.get_last_error())
            registered=True
            self.raw_hwnd=user.CreateWindowExW(0,name,name,0,0,0,0,0,C.c_void_p(-3),None,instance,None)
            if not self.raw_hwnd:raise C.WinError(C.get_last_error())
            devices=(Device*2)(Device(1,2,0x100,self.raw_hwnd),Device(1,6,0x100,self.raw_hwnd))
            if not user.RegisterRawInputDevices(devices,2,C.sizeof(Device)):raise C.WinError(C.get_last_error())
            raw_registered=True
            self.ready.set();msg=W.MSG()
            while not self.closing.is_set():
                result=user.GetMessageW(C.byref(msg),None,0,0)
                if result==0:break
                if result<0:raise C.WinError(C.get_last_error())
                user.TranslateMessage(C.byref(msg));user.DispatchMessageW(C.byref(msg))
            if not self.closing.is_set():self.error='Raw Input message loop ended'
        except Exception as error:self.error=str(error);self.ready.set()
        finally:
            if self.raw_hwnd:
                try:
                    if raw_registered:
                        owned=[Device(d.page,d.usage,1,None) for d in _registered_raw_devices(user) if d.page==1 and d.usage in (2,6) and d.target==self.raw_hwnd]
                        if owned and not user.RegisterRawInputDevices((Device*len(owned))(*owned),len(owned),C.sizeof(Device)):raise OSError('Raw Input unregister failed')
                except OSError as error:self.error=str(error);self.accepting=False
                finally:user.DestroyWindow(self.raw_hwnd);self.raw_hwnd=None
            if registered:user.UnregisterClassW(name,instance)
