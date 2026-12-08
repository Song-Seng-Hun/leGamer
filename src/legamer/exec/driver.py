"""Opt-in OS driver. Importing this module does not arm or open native APIs."""
from dataclasses import dataclass
from typing import Protocol
import ctypes as C
import os,math
from ..core.codec import CHANNELS,MODIFIERS,SCAN_CODES,ActionConflict
from ..core.native_channels import SCANS_V2,SPECIAL_VKS,MOUSE_VKS

TAG=0x4C474D52
U32=C.c_uint32;I32=C.c_int32;U16=C.c_uint16;UPTR=C.c_size_t
class MOUSEINPUT(C.Structure):
    _fields_=[('dx',I32),('dy',I32),('mouseData',U32),('dwFlags',U32),('time',U32),('dwExtraInfo',UPTR)]
class KEYBDINPUT(C.Structure):
    _fields_=[('wVk',U16),('wScan',U16),('dwFlags',U32),('time',U32),('dwExtraInfo',UPTR)]
class HARDWAREINPUT(C.Structure):_fields_=[('uMsg',U32),('wParamL',U16),('wParamH',U16)]
class INPUTUNION(C.Union):_fields_=[('mi',MOUSEINPUT),('ki',KEYBDINPUT),('hi',HARDWAREINPUT)]
class INPUT(C.Structure):_anonymous_=('data',);_fields_=[('type',U32),('data',INPUTUNION)]


def client_to_absolute(x,y,geometry,virtual_screen):
    w,h,ox,oy=geometry;vx,vy,vw,vh=virtual_screen
    if not (0<=x<w and 0<=y<h) or vw<2 or vh<2:raise ActionConflict('out_of_bounds')
    sx,sy=ox+x,oy+y
    if not (vx<=sx<vx+vw and vy<=sy<vy+vh):raise ActionConflict('out_of_bounds')
    # Choose the centre of the destination pixel's absolute-coordinate interval.
    if vw>65536 or vh>65536:raise ActionConflict('unsupported_desktop_geometry')
    return int((sx-vx+.5)*65536/vw),int((sy-vy+.5)*65536/vh)


@dataclass(frozen=True)
class CleanupResult:
    calls:tuple=()
    pending:tuple=()
    transferred:tuple=()
    errors:tuple=()


class InputDriver(Protocol):
    dry_run:bool
    owned:set
    supported:tuple
    def move_client(self,x,y): ...
    def button_down(self,channel): ...
    def button_up(self,channel): ...
    def key_down(self,channel): ...
    def key_up(self,channel): ...
    def wheel(self,amount): ...
    def release_channels(self,channels,*,foreign=()): ...


class RecordingFakeDriver:
    kind='fake';dry_run=False
    def __init__(self,*,supported=None,fail_once=None,action_format='action-v1'):
        if action_format not in ('action-v1','action-v2'):raise ValueError('unknown driver action format')
        from ..core.action_registry import CHANNELS_V2,MOUSE_V2
        self.action_format=action_format;self.channels=CHANNELS if action_format=='action-v1' else CHANNELS_V2
        self.mouse_channels=('LMB','RMB','MMB') if action_format=='action-v1' else MOUSE_V2
        self.supported=tuple(supported if supported is not None else [True]*len(self.channels))
        if len(self.supported)!=len(self.channels) or any(type(x) is not bool for x in self.supported):raise ValueError(f'{len(self.channels)} boolean supported channels required')
        self.owned=set();self.foreign=set();self.calls=[];self.cancel_event=None;self.fail_once=fail_once
        self.cursor=(0.,0.)
    def _guard(self,channel=None,*,cleanup=False):
        if self.cancel_event is not None and self.cancel_event.is_set() and not cleanup:raise ActionConflict('stopped')
        if channel is not None and (channel not in self.channels or not self.supported[self.channels.index(channel)]):raise ActionConflict('disallowed_channel')
    def _call(self,kind,channel='',*,cleanup=False,**values):
        self._guard(channel or None,cleanup=cleanup)
        if self.fail_once==kind:self.fail_once=None;raise OSError('injected driver failure')
        row=dict(kind=kind,channel=channel,driver=self.kind,**values);self.calls.append(row);return row
    def move_client(self,x,y):
        row=self._call('move',x=x,y=y);self.cursor=(x,y);return row
    def _down(self,channel):
        if channel in self.foreign:raise ActionConflict('foreign_hold')
        row=self._call('down',channel);self.owned.add(channel);return row
    def _up(self,channel,*,cleanup=False):
        if channel not in self.owned or channel in self.foreign:raise ActionConflict('foreign_hold')
        row=self._call('up',channel,cleanup=cleanup);self.owned.remove(channel);return row
    def button_down(self,channel):return self._down(channel)
    def button_up(self,channel):return self._up(channel)
    def key_down(self,channel):return self._down(channel)
    def key_up(self,channel):return self._up(channel)
    def wheel(self,amount):return self._call('wheel',amount=amount)
    def physical_snapshot(self):return None
    def release_channels(self,channels,*,foreign=()):
        calls=[];errors=[];transferred=[];self.foreign.update(foreign)
        order=sorted(set(channels)&self.owned,key=lambda c:(self.channels.index(c) in MODIFIERS,self.channels.index(c)))
        for channel in order:
            if channel in self.foreign:self.owned.remove(channel);transferred.append(channel);continue
            try:calls.append(self._up(channel,cleanup=True))
            except (OSError,ActionConflict) as e:errors.append(str(e))
        return CleanupResult(tuple(calls),tuple(sorted(self.owned)),tuple(transferred),tuple(errors))


class DryRunDriver(RecordingFakeDriver):
    kind='dry_run';dry_run=True
    def _call(self,*args,**kwargs):raise RuntimeError('dry-run must never dispatch')


class Win32SendInputDriver(RecordingFakeDriver):
    kind='win32';dry_run=False
    def __init__(self,*,hwnd,pid,geometry,backend,armed=False,api=None,supported=None,action_format='action-v1',motion_profile='UI_PIXEL'):
        if armed is not True or type(hwnd) is not int or hwnd<=0 or type(pid) is not int or pid<=0:raise PermissionError('explicit armed=True, HWND and PID required')
        super().__init__(supported=supported,action_format=action_format)
        self.hwnd,self.pid,self.geometry,self.backend=hwnd,pid,tuple(geometry),backend
        self.armed=True;self.expected_positions=[]
        if motion_profile not in ('UI_PIXEL','GAME_RAW_COUNTS') or (motion_profile=='GAME_RAW_COUNTS' and action_format!='action-v2'):raise ValueError('invalid native motion profile')
        self.motion_profile=motion_profile
        self.scan_codes=SCANS_V2 if action_format=='action-v2' else SCAN_CODES
        self.motion_profiles=('UI_PIXEL','GAME_RAW_COUNTS') if action_format=='action-v2' else ('UI_PIXEL',)
        if api is None:
            if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1':raise PermissionError('native input prohibited by test guard')
            if os.name!='nt':raise OSError('SendInput requires Windows')
            api=C.WinDLL('user32',use_last_error=True)
            api.SendInput.argtypes=[U32,C.POINTER(INPUT),C.c_int];api.SendInput.restype=U32
            api.GetSystemMetrics.argtypes=[C.c_int];api.GetSystemMetrics.restype=C.c_int
            api.GetAsyncKeyState.argtypes=[C.c_int];api.GetAsyncKeyState.restype=C.c_int16
            api.MapVirtualKeyW.argtypes=[U32,U32];api.MapVirtualKeyW.restype=U32
        self.api=api
        # Host emergency STOP is Ctrl+Alt+Pause; Esc is a policy channel.
        self.supported=tuple(x and (c in self.mouse_channels or c in self.scan_codes or c in SPECIAL_VKS) for c,x in zip(self.channels,self.supported))
        self._guard()
        state=backend.status(hwnd)
        if motion_profile=='UI_PIXEL' and (state.cursor_x is None or state.cursor_y is None):raise ActionConflict('cursor_unavailable')
        self.cursor=(state.cursor_x-state.origin_x,state.cursor_y-state.origin_y) if state.cursor_x is not None and state.cursor_y is not None else (0.,0.)
        self.expected_positions=[self.cursor]
    def _guard(self,channel=None,*,cleanup=False):
        if not self.armed:raise PermissionError('driver unarmed')
        super()._guard(channel,cleanup=cleanup)
        # Only _up of our owned, non-foreign channels uses cleanup. Releasing a
        # global key state must remain possible after focus/target loss.
        if cleanup:return None
        state=self.backend.status(self.hwnd)
        reason=state.rejection(self.pid)
        if reason:raise ActionConflict(reason)
        if state.geometry!=self.geometry:raise ActionConflict('geometry_changed')
        return state
    def _send(self,packet,kind,channel='',*,cleanup=False,**values):
        self._guard(channel or None,cleanup=cleanup)
        with self.backend.dpi():
            if self.api.SendInput(1,C.byref(packet),C.sizeof(INPUT))!=1:raise OSError('SendInput did not insert the event (UIPI or driver failure possible)')
        row=dict(kind=kind,channel=channel,driver=self.kind,extra_info=TAG,**values);self.calls.append(row);return row
    def move_client(self,x,y):
        x,y=round(x),round(y)
        self._guard()
        with self.backend.dpi():screen=tuple(self.api.GetSystemMetrics(i) for i in (76,77,78,79))
        ax,ay=client_to_absolute(x,y,self.geometry,screen)
        previous=self.cursor;self.expected_positions=[previous,(x,y)]
        packet=INPUT(type=0);packet.mi=MOUSEINPUT(ax,ay,0,0x0001|0x8000|0x4000,0,TAG)
        row=self._send(packet,'move',x=x,y=y);self.cursor=(x,y);return row
    def _physical_packet(self,channel,up):
        packet=INPUT()
        if channel in self.mouse_channels:
            packet.type=0
            flags={'LMB':(0x2,0x4),'RMB':(0x8,0x10),'MMB':(0x20,0x40),'X1':(0x80,0x100),'X2':(0x80,0x100)}[channel]
            packet.mi=MOUSEINPUT(0,0,{'X1':1,'X2':2}.get(channel,0),flags[int(up)],0,TAG)
        else:
            if channel in SPECIAL_VKS:
                packet.type=1;packet.ki=KEYBDINPUT(SPECIAL_VKS[channel],0,0x2 if up else 0,0,TAG);return packet
            if channel not in self.scan_codes:raise ActionConflict('disallowed_channel')
            scan=self.scan_codes[channel];packet.type=1
            packet.ki=KEYBDINPUT(0,scan&0xff,0x8|(0x2 if up else 0)|(0x1 if scan&0xe000 else 0),0,TAG)
        return packet
    def _down(self,channel):
        self._guard(channel)
        if channel in self.foreign:raise ActionConflict('foreign_hold')
        vk=self._vk(channel)
        if vk and self.api.GetAsyncKeyState(vk)&0x8000 and channel not in self.owned:raise ActionConflict('foreign_hold')
        if channel in self.mouse_channels:self._mouse_inside()
        row=self._send(self._physical_packet(channel,False),'down',channel);self.owned.add(channel);return row
    def _up(self,channel,*,cleanup=False):
        if channel not in self.owned or channel in self.foreign:raise ActionConflict('foreign_hold')
        row=self._send(self._physical_packet(channel,True),'up',channel,cleanup=cleanup);self.owned.remove(channel);return row
    def _mouse_inside(self):
        state=self._guard();x=state.cursor_x;y=state.cursor_y
        if self.motion_profile=='GAME_RAW_COUNTS':return
        if x is None or y is None or not (state.origin_x<=x<state.origin_x+state.width and state.origin_y<=y<state.origin_y+state.height):raise ActionConflict('out_of_bounds')
        if math.dist((x-state.origin_x,y-state.origin_y),self.cursor)>1.:raise ActionConflict('cursor_move_unconfirmed')
    def wheel(self,amount):
        self._mouse_inside();packet=INPUT(type=0);packet.mi=MOUSEINPUT(0,0,(amount*120)&0xffffffff,0x0800,0,TAG)
        return self._send(packet,'wheel',amount=amount)
    def _vk(self,channel):
        if channel in MOUSE_VKS:return MOUSE_VKS[channel]
        if channel in SPECIAL_VKS:return SPECIAL_VKS[channel]
        scan=self.scan_codes.get(channel)
        return int(self.api.MapVirtualKeyW(scan,3)) if scan is not None else 0
    def move_relative(self,dx,dy):
        if self.action_format!='action-v2' or any(type(v) is not int or not -2**31<=v<2**31 for v in (dx,dy)):raise ValueError('v2 signed32 relative counts required')
        packet=INPUT(type=0);packet.mi=MOUSEINPUT(dx,dy,0,0x1,0,TAG)
        return self._send(packet,'move_relative',dx=dx,dy=dy,submitted=(dx,dy),observed=None)
    def wheel_horizontal(self,amount):
        self._mouse_inside();packet=INPUT(type=0);packet.mi=MOUSEINPUT(0,0,(amount*120)&0xffffffff,0x1000,0,TAG)
        return self._send(packet,'wheel_horizontal',amount=amount)
    def physical_snapshot(self):
        state=self.backend.status(self.hwnd)
        held={c for c in self.channels if (vk:=self._vk(c)) and self.api.GetAsyncKeyState(vk)&0x8000}
        if self.action_format=='action-v2' and self.api.GetAsyncKeyState(0x03)&0x8000:held.add('Pause')
        cursor=None if state.cursor_x is None or state.cursor_y is None else (state.cursor_x-state.origin_x,state.cursor_y-state.origin_y)
        stop=all(self.api.GetAsyncKeyState(vk)&0x8000 for vk in (0x11,0x12)) and any(self.api.GetAsyncKeyState(vk)&0x8000 for vk in (0x13,0x03))
        return dict(held=held,cursor=cursor,escape=bool(stop),stop_binding='Ctrl+Alt+Pause')


class RecordingRelativeDriver(RecordingFakeDriver):
    """CPU relative-count contract only. Native FPS injection is unsupported."""
    kind='fake_relative'
    def __init__(self,**kwargs):
        super().__init__(action_format='action-v2',**kwargs)
    def move_relative(self,dx,dy):
        if any(type(v) is not int for v in (dx,dy)):raise ValueError('integer relative counts required')
        return self._call('move_relative',dx=dx,dy=dy,submitted=(dx,dy),observed=None)
