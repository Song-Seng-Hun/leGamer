"""Lazy ABI1 bridge. Import never loads a DLL or registers physical input."""
import ctypes as C
import os
from ..exec.spline import _load_native as _runtime


class RawInputEventC(C.Structure):
    _fields_=[('qpc_ticks',C.c_int64),('kind',C.c_uint8),('subkind',C.c_uint8),
        ('flags',C.c_uint16),('scan_or_btn',C.c_uint16),('vk',C.c_uint16),
        ('dx',C.c_int32),('dy',C.c_int32),('wheel',C.c_int16),
        ('cursor_x',C.c_int32),('cursor_y',C.c_int32),('extra',C.c_uint32)]


def _load_native():
    lib=_runtime()
    if lib is None:return None
    if not hasattr(lib,'legamer_rt_raw_input_version'):return None  # Older ABI1 motor-only installation.
    lib.legamer_rt_raw_input_version.argtypes=[];lib.legamer_rt_raw_input_version.restype=C.c_uint32
    if lib.legamer_rt_raw_input_version()!=1:raise RuntimeError('unsupported Raw Input ABI; rebuild runtime')
    i=C.c_int32;u=C.c_uint32;p=C.POINTER
    lib.legamer_raw_parse_packet.argtypes=[p(C.c_uint8),u,i,i,i,i,i,i,i,i,i,i,p(RawInputEventC),u,p(u),p(i),p(i),p(i)]
    lib.legamer_raw_parse_packet.restype=i
    lib.legamer_raw_input_start.argtypes=[C.c_size_t,u,i,i,u,p(C.c_size_t)];lib.legamer_raw_input_start.restype=i
    lib.legamer_raw_input_set_epoch.argtypes=[C.c_size_t]+[i]*9;lib.legamer_raw_input_set_epoch.restype=i
    lib.legamer_raw_input_drain.argtypes=[C.c_size_t,p(RawInputEventC),u,p(u),p(i),p(i)];lib.legamer_raw_input_drain.restype=i
    lib.legamer_raw_input_stop.argtypes=[C.c_size_t];lib.legamer_raw_input_stop.restype=i
    return lib


def parse_packet_native(data,*,motion_profile='UI_PIXEL',cursor=(0,0),last_cursor=None,geometry=(1,1,0,0),capacity=14):
    """Pure parser; geometry is WindowState.geometry: (width,height,origin_x,origin_y)."""
    if motion_profile not in ('UI_PIXEL','GAME_RAW_COUNTS') or not 0<=capacity<=14:raise ValueError('invalid parser config')
    lib=_load_native()
    if lib is None:raise RuntimeError('Rust Raw Input unavailable')
    data=bytes(data)
    if len(data)>65536:raise ValueError('packet too large')
    buf=(C.c_uint8*len(data)).from_buffer_copy(data);out=(RawInputEventC*capacity)()
    count=C.c_uint32();x=C.c_int32();y=C.c_int32();valid=C.c_int32()
    w,h,ox,oy=geometry
    code=lib.legamer_raw_parse_packet(buf,len(data),int(motion_profile=='GAME_RAW_COUNTS'),*cursor,int(last_cursor is not None),*(last_cursor or (0,0)),ox,oy,w,h,out,capacity,C.byref(count),C.byref(x),C.byref(y),C.byref(valid))
    if code:raise ValueError(f'Raw Input packet rejected ({code})')
    return tuple(out[:count.value]),(x.value,y.value) if valid.value else None


class RustRawInputCollector:
    """One process-wide mouse/keyboard owner; native failures are never hidden."""
    def __init__(self,lib,queue_limit=8192):
        self.lib=lib;self.queue_limit=queue_limit;self.handle=0
        self.buffer=(RawInputEventC*queue_limit)()
    @classmethod
    def available(cls,queue_limit=8192):
        lib=_load_native()
        return cls(lib,queue_limit) if lib is not None else None
    def start(self,hwnd,pid,motion_profile,monitor_mode):
        if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):raise PermissionError('native input observation prohibited in tests/headless')
        if self.handle:raise RuntimeError('collector already started')
        handle=C.c_size_t()
        code=self.lib.legamer_raw_input_start(hwnd,pid,int(motion_profile=='GAME_RAW_COUNTS'),int(monitor_mode),self.queue_limit,C.byref(handle))
        if code:raise OSError(f'Rust Raw Input start failed ({code})')
        self.handle=handle.value
    def set_epoch(self,accepting,geometry,last_cursor,clear=False):
        w,h,ox,oy=geometry or (0,0,0,0)
        code=self.lib.legamer_raw_input_set_epoch(self.handle,int(accepting),ox,oy,w,h,int(last_cursor is not None),*(last_cursor or (0,0)),int(clear))
        if code:raise OSError(f'Rust Raw Input epoch failed ({code})')
    def drain(self):
        count=C.c_uint32();overflow=C.c_int32();error=C.c_int32()
        code=self.lib.legamer_raw_input_drain(self.handle,self.buffer,self.queue_limit,C.byref(count),C.byref(overflow),C.byref(error))
        if code:raise OSError(f'Rust Raw Input drain failed ({code})')
        if overflow.value:raise RuntimeError('input queue overflow; observation completeness lost')
        if error.value:raise RuntimeError(f'Rust Raw Input observation failed ({error.value}); observation completeness lost')
        return tuple(RawInputEventC.from_buffer_copy(event) for event in self.buffer[:count.value])
    def stop(self):
        if not self.handle:return
        code=self.lib.legamer_raw_input_stop(self.handle)
        if code in (-3,-47):self.handle=0  # Native owner was freed after join; cleanup failure remains explicit.
        if code:raise RuntimeError(f'Rust Raw Input teardown pending ({code})')
        self.handle=0


def event_value(event,scan_names):
    """Map the decoder's identities through the existing public registry."""
    if event.kind in (1,2):
        name={1:'Pause',2:'Hangul',3:'Hanja'}.get(event.subkind)
        if name is None:
            if event.subkind==10 or event.vk or event.scan_or_btn>4:name=scan_names.get(event.scan_or_btn)
            else:name=('LMB','RMB','MMB','X1','X2')[event.scan_or_btn]
        return ('up' if event.kind==2 else 'down',name,None) if name else ('unsupported','','unmapped_raw_keyboard')
    if event.kind==3:return 'move','',(event.dx,event.dy)
    wheel=event.wheel/120
    wheel=int(wheel) if wheel.is_integer() else wheel
    if event.kind==4:return 'wheel','',wheel
    if event.kind==6:return 'boundary','',{'reason':{1:'focus_lost',2:'geometry_changed',3:'window_closed_or_replaced',4:'hidden',5:'minimized',6:'empty_client',7:'cursor_outside_monitor'}.get(event.extra,'focus_or_geometry_invalid')}
    if event.kind==5:
        if event.subkind==6:return 'unsupported','',{'reason':'horizontal_wheel','detents':wheel}
        return 'unsupported','',{4:'unmapped_raw_keyboard',5:'absolute_raw_device_not_counts',7:'cursor_outside_client',9:'overflow'}.get(event.subkind,'focus_or_geometry_invalid')
    raise RuntimeError('unknown native input event')
