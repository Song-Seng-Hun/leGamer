"""Win32 UI protection/hotkeys and read-only input preview. No input synthesis."""
import ctypes as C
from ctypes import wintypes as W
from dataclasses import dataclass
import os,time
from ..core.action_registry import PHYSICAL_CHANNELS
from ..core.native_channels import MOUSE_VKS, PHYSICAL_SCAN_CODES, SPECIAL_VKS

WDA_EXCLUDEFROMCAPTURE=0x11
WS_EX_NOACTIVATE=0x08000000
WS_EX_TRANSPARENT=0x20
WS_EX_LAYERED=0x80000
WS_EX_TOPMOST=0x8
# Prefer explicit virtual-key values for these read-only HUD polls.
# Wheel notches are not pollable (they would need a hook), so the HUD wheel flash has no live source yet.
PREVIEW_VKS={'X1':0x05,'X2':0x06,'CapsLock':0x14,**{f'F{n}':0x6f+n for n in range(5,13)}}
# prefs.SideButtonMode value -> polled button: upper = X2 (forward), lower = X1 (back).
SIDE_BUTTON_VKS={'upper':PREVIEW_VKS['X2'],'lower':PREVIEW_VKS['X1']}

TRAY_MUTEX='Local\\leGamerTray'
ERROR_ALREADY_EXISTS=183

def single_instance(name=TRAY_MUTEX):
    """Named mutex held for the process lifetime. Returns the handle, or None when another process already holds the name.
    Not an input/display resource, so it is allowed under the test guards."""
    kernel=C.WinDLL('kernel32',use_last_error=True)
    kernel.CreateMutexW.argtypes=[C.c_void_p,W.BOOL,W.LPCWSTR];kernel.CreateMutexW.restype=W.HANDLE
    kernel.CloseHandle.argtypes=[W.HANDLE];kernel.CloseHandle.restype=W.BOOL
    handle=kernel.CreateMutexW(None,False,name);error=C.get_last_error()
    if not handle:raise C.WinError(error)
    if error==ERROR_ALREADY_EXISTS:kernel.CloseHandle(handle);return None
    return handle

def native_allowed():
    return os.name=='nt' and os.environ.get('LEGAMER_TEST_NO_OS_INPUT')!='1' and os.environ.get('QT_QPA_PLATFORM') not in ('offscreen','minimal')

class NativeUiApi:
    def __init__(self):
        if not native_allowed():raise RuntimeError('native UI resources disabled in headless/tests')
        self.u=C.WinDLL('user32',use_last_error=True)
        for name,args,result in (
            ('SetWindowDisplayAffinity',[W.HWND,W.DWORD],W.BOOL),('GetWindowDisplayAffinity',[W.HWND,C.POINTER(W.DWORD)],W.BOOL),
            ('SetWindowPos',[W.HWND,W.HWND,C.c_int,C.c_int,C.c_int,C.c_int,W.UINT],W.BOOL),
            ('GetWindowThreadProcessId',[W.HWND,C.POINTER(W.DWORD)],W.DWORD),
            ('RegisterHotKey',[W.HWND,C.c_int,W.UINT,W.UINT],W.BOOL),('UnregisterHotKey',[W.HWND,C.c_int],W.BOOL),
            ('GetAsyncKeyState',[C.c_int],C.c_int16),('MapVirtualKeyW',[W.UINT,W.UINT],W.UINT)):
            fn=getattr(self.u,name);fn.argtypes=args;fn.restype=result
        self.get_style=getattr(self.u,'GetWindowLongPtrW' if C.sizeof(C.c_void_p)==8 else 'GetWindowLongW')
        self.set_style=getattr(self.u,'SetWindowLongPtrW' if C.sizeof(C.c_void_p)==8 else 'SetWindowLongW')
        self.get_style.argtypes=[W.HWND,C.c_int];self.get_style.restype=C.c_ssize_t
        self.set_style.argtypes=[W.HWND,C.c_int,C.c_ssize_t];self.set_style.restype=C.c_ssize_t
    def __getattr__(self,name):return getattr(self.u,name)

@dataclass(frozen=True)
class ProtectionResult:
    ok:bool
    reason:str=''

class OverlayProtection:
    def __init__(self,api=None):self.api=api if api is not None else NativeUiApi()
    def apply(self,hwnd):
        api=self.api;pid=W.DWORD();api.GetWindowThreadProcessId(hwnd,C.byref(pid))
        if pid.value!=os.getpid():return ProtectionResult(False,'HUD HWND is not owned by this process')
        style=api.get_style(hwnd,-20);desired=style|WS_EX_NOACTIVATE|WS_EX_TRANSPARENT|WS_EX_LAYERED|WS_EX_TOPMOST
        C.set_last_error(0);old=api.set_style(hwnd,-20,desired)
        if old==0 and C.get_last_error():return ProtectionResult(False,'click-through style failed')
        if not api.SetWindowPos(hwnd,-1,0,0,0,0,0x13):return ProtectionResult(False,'non-activating topmost placement failed')
        required=WS_EX_NOACTIVATE|WS_EX_TRANSPARENT|WS_EX_LAYERED|WS_EX_TOPMOST
        if api.get_style(hwnd,-20)&required!=required:
            return ProtectionResult(False,'click-through style readback failed')
        return exclude_from_capture(hwnd,api)

def exclude_from_capture(hwnd,api=None):
    """WDA_EXCLUDEFROMCAPTURE with readback. Overlays get it via OverlayProtection; ordinary windows that show secrets
    (settings: phone pairing QR and token) get only this part, so they stay clickable."""
    api=api if api is not None else NativeUiApi()
    if not api.SetWindowDisplayAffinity(hwnd,WDA_EXCLUDEFROMCAPTURE):return ProtectionResult(False,'capture exclusion failed')
    value=W.DWORD()
    if not api.GetWindowDisplayAffinity(hwnd,C.byref(value)) or value.value!=WDA_EXCLUDEFROMCAPTURE:
        return ProtectionResult(False,'capture exclusion readback failed')
    return ProtectionResult(True)

def parse_feedback_hotkey(text):
    """Ctrl/Alt/Shift/Win + F1..F24 or A..Z/0..9. None/empty disables."""
    if text is None or text=='':return None
    if not isinstance(text,str):raise ValueError('hotkey must be a string or None')
    parts=[part.strip().upper() for part in text.split('+')];key=parts.pop()
    modifiers={'CTRL':2,'ALT':1,'SHIFT':4,'WIN':8};mods=0
    for part in parts:
        if part not in modifiers or mods&modifiers[part]:raise ValueError('invalid hotkey modifier')
        mods|=modifiers[part]
    if key.startswith('F') and key[1:].isdigit() and 1<=int(key[1:])<=24:vk=0x6f+int(key[1:])
    elif len(key)==1 and key.isascii() and key.isalnum():vk=ord(key)
    else:raise ValueError('unsupported hotkey key')
    return mods|0x4000,vk


class GlobalHotkeys:
    KEYS={1:0x78,2:0x79,3:0x7a,4:0x7b}  # Ctrl+Shift+F9/F10/F11/F12.
    RECORD_ID=5  # the user's own record key: no modifiers, MOD_NOREPEAT only.
    def __init__(self,hwnd,api=None,record_vk=None,*,good_hotkey=None,mistake_hotkey=None):
        self.quality_keys={i:binding for i,text in ((6,good_hotkey),(7,mistake_hotkey)) if (binding:=parse_feedback_hotkey(text)) is not None}
        used=[(0x2|0x4|0x4000,vk) for vk in self.KEYS.values()]+list(self.quality_keys.values())
        if len(set(used))!=len(used):raise ValueError('feedback hotkey conflicts with another tray shortcut')
        self.hwnd=hwnd;self.api=api or NativeUiApi();self.registered=[];self.errors=[];self.record_vk=record_vk
    def register(self):
        for key,vk in self.KEYS.items():
            if self.api.RegisterHotKey(self.hwnd,key,0x2|0x4|0x4000,vk):self.registered.append(key)
            else:self.errors.append(key)
        for key,(mods,vk) in self.quality_keys.items():
            if self.api.RegisterHotKey(self.hwnd,key,mods,vk):self.registered.append(key)
            else:self.errors.append(key)
        if self.record_vk is not None:self.set_record_key(self.record_vk)
        return not self.errors
    @property
    def record_key_failed(self):return self.RECORD_ID in self.errors
    def release_record_key(self):
        """Give the key back (e.g. while the capture prompt needs to see it)."""
        if self.RECORD_ID in self.registered:self.api.UnregisterHotKey(self.hwnd,self.RECORD_ID);self.registered.remove(self.RECORD_ID)
        self.errors=[key for key in self.errors if key!=self.RECORD_ID]
    def set_record_key(self,vk):
        """(Re)register the record key; False when another app owns it."""
        self.release_record_key();self.record_vk=vk
        if self.api.RegisterHotKey(self.hwnd,self.RECORD_ID,0x4000,vk):self.registered.append(self.RECORD_ID);return True
        self.errors.append(self.RECORD_ID);return False
    def close(self):
        for key in self.registered:self.api.UnregisterHotKey(self.hwnd,key)
        self.registered.clear()

class SideButtonToggle:
    """Polled record/save toggle on a mouse side button. Read-only: no hook, the game still gets the click.
    Fires once per up->down edge, then ignores edges for LOCKOUT_NS so a bounce or quick double press can't undo it."""
    LOCKOUT_NS=400_000_000
    def __init__(self,api,clock=time.monotonic_ns):self.api=api;self.clock=clock;self.choice=None;self.was_down=None;self.locked_until=0
    def poll(self,choice):
        """`choice` is a SideButtonMode value. True when the caller should toggle recording now."""
        if choice!=self.choice:self.choice=choice;self.was_down=None   # a button already held when chosen is not a press
        if choice=='off':return False
        down=bool(self.api.GetAsyncKeyState(SIDE_BUTTON_VKS[choice])&0x8000)
        edge=down and self.was_down is False;self.was_down=down
        if not edge:return False
        now=self.clock()
        if now<self.locked_until:return False
        self.locked_until=now+self.LOCKOUT_NS;return True

class ReadOnlyInputPreview:
    """Polling visualizer only. No hook and no training labels/raw input persistence."""
    def __init__(self,backend,api=None):self.backend=backend;self.api=api or NativeUiApi();self.last_cursor=None
    def poll(self,hwnd,pid):
        state=self.backend.status(hwnd)
        if state.rejection(pid):self.last_cursor=None;return dict(pressed=set(),motion=(0,0),focused=False)
        pressed=set()
        for name in PHYSICAL_CHANNELS:
            vk=PREVIEW_VKS.get(name) or MOUSE_VKS.get(name) or SPECIAL_VKS.get(name)
            scan=PHYSICAL_SCAN_CODES.get(name)
            if vk is None and scan is not None:vk=self.api.MapVirtualKeyW(scan,3)
            if vk and self.api.GetAsyncKeyState(vk)&0x8000:pressed.add(name)
        cursor=(state.cursor_x,state.cursor_y) if state.cursor_metadata()['cursor_valid'] else None
        motion=(cursor[0]-self.last_cursor[0],cursor[1]-self.last_cursor[1]) if cursor and self.last_cursor else (0,0)
        after=self.backend.status(hwnd)
        if after.rejection(pid) or after.geometry!=state.geometry:
            self.last_cursor=None;return dict(pressed=set(),motion=(0,0),focused=False)
        self.last_cursor=cursor
        return dict(pressed=pressed,motion=motion,focused=True)
