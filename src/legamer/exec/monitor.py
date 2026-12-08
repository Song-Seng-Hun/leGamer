"""Opt-in low-level takeover hooks; callbacks only signal, never inject or log text."""
import ctypes as C
from ctypes import wintypes as W
import os,threading
from ..core.codec import SCAN_CODES
from ..core.native_channels import SCANS_V2,SPECIAL_VKS
from .driver import TAG,U32,UPTR

class KBDLLHOOKSTRUCT(C.Structure):
    _fields_=[('vkCode',U32),('scanCode',U32),('flags',U32),('time',U32),('dwExtraInfo',UPTR)]
class MSLLHOOKSTRUCT(C.Structure):
    _fields_=[('pt',W.POINT),('mouseData',U32),('flags',U32),('time',U32),('dwExtraInfo',UPTR)]

class Win32TakeoverMonitor:
    def __init__(self,controller,*,armed=False,api=None):
        if armed is not True or (controller.driver.kind!='win32' and api is None):raise PermissionError('native takeover monitor requires an explicitly armed native controller')
        self.controller=controller;self.api=api;self.thread=None;self.thread_id=None;self.error=None
        self.ready=threading.Event();self.closing=threading.Event();self.callbacks=[]
        self.scan_names={scan:name for name,scan in (SCANS_V2 if getattr(controller.driver,'action_format','action-v1')=='action-v2' else SCAN_CODES).items()}
    def handle_keyboard(self,message,event):
        if self.controller.stop_event.is_set():return
        if event.dwExtraInfo==TAG and event.flags&0x10:return
        if message in (0x100,0x104):
            if event.vkCode in (0x13,0x03) and self.api is not None and hasattr(self.api,'GetAsyncKeyState') and all(self.api.GetAsyncKeyState(vk)&0x8000 for vk in (0x11,0x12)):
                self.controller.request_stop('stopped');return
            scan=int(event.scanCode)|(0xe000 if event.flags&1 else 0)
            name=self.scan_names.get(scan)
            if getattr(self.controller.driver,'action_format','action-v1')=='action-v2':
                if event.vkCode in (0x13,0x03):name='Pause'
                elif event.vkCode in (0x15,0x19):name={0x15:'Hangul',0x19:'Hanja'}[event.vkCode]
            self.controller.notify_user_input(channel=name)
        elif message in (0x101,0x105):self.controller.notify_user_input()
    def handle_mouse(self,message,event):
        if self.controller.stop_event.is_set():return
        if event.dwExtraInfo==TAG and event.flags&1:return
        xbutton='X1' if (int(event.mouseData)>>16)&0xffff==1 else 'X2'
        down={0x201:'LMB',0x204:'RMB',0x207:'MMB',0x20b:xbutton if getattr(self.controller.driver,'action_format','action-v1')=='action-v2' else None}
        if message in down:self.controller.notify_user_input(channel=down[message])
        elif message in (0x200,0x202,0x205,0x208,0x20a,0x20e,0x20c):self.controller.notify_user_input()
    def start(self):
        if self.thread is not None:raise RuntimeError('monitor already started')
        if self.api is not None:raise RuntimeError('stub monitor parsing tests never install hooks')
        if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1':raise PermissionError('native hooks prohibited by test guard')
        if os.name!='nt':raise OSError('Windows required')
        self.thread=threading.Thread(target=self._run,daemon=True,name='legamer-physical-takeover');self.thread.start()
        if not self.ready.wait(2.) or self.error:
            self.close();raise OSError('takeover monitor not armed: '+str(self.error))
    def _run(self):
        user=C.WinDLL('user32',use_last_error=True);kernel=C.WinDLL('kernel32',use_last_error=True)
        result_type=C.c_ssize_t;callback_type=C.WINFUNCTYPE(result_type,C.c_int,W.WPARAM,W.LPARAM)
        user.SetWindowsHookExW.argtypes=[C.c_int,callback_type,W.HINSTANCE,W.DWORD];user.SetWindowsHookExW.restype=W.HANDLE
        user.CallNextHookEx.argtypes=[W.HANDLE,C.c_int,W.WPARAM,W.LPARAM];user.CallNextHookEx.restype=result_type
        user.UnhookWindowsHookEx.argtypes=[W.HANDLE];user.UnhookWindowsHookEx.restype=W.BOOL
        user.GetMessageW.argtypes=[C.POINTER(W.MSG),W.HWND,W.UINT,W.UINT];user.GetMessageW.restype=C.c_int
        user.PeekMessageW.argtypes=[C.POINTER(W.MSG),W.HWND,W.UINT,W.UINT,W.UINT];user.PeekMessageW.restype=W.BOOL
        user.TranslateMessage.argtypes=[C.POINTER(W.MSG)];user.DispatchMessageW.argtypes=[C.POINTER(W.MSG)];user.DispatchMessageW.restype=result_type
        user.GetAsyncKeyState.argtypes=[C.c_int];user.GetAsyncKeyState.restype=C.c_int16
        kernel.GetCurrentThreadId.restype=W.DWORD;kernel.GetModuleHandleW.argtypes=[W.LPCWSTR];kernel.GetModuleHandleW.restype=W.HMODULE
        hooks=[]
        try:
            self.api=user
            self.thread_id=kernel.GetCurrentThreadId();msg=W.MSG();user.PeekMessageW(C.byref(msg),None,0,0,0)
            def key(code,message,pointer):
                if code>=0:
                    try:self.handle_keyboard(message,C.cast(pointer,C.POINTER(KBDLLHOOKSTRUCT)).contents)
                    except Exception:self.controller.request_stop('monitor_error')
                return user.CallNextHookEx(None,code,message,pointer)
            def mouse(code,message,pointer):
                if code>=0:
                    try:self.handle_mouse(message,C.cast(pointer,C.POINTER(MSLLHOOKSTRUCT)).contents)
                    except Exception:self.controller.request_stop('monitor_error')
                return user.CallNextHookEx(None,code,message,pointer)
            self.callbacks=[callback_type(key),callback_type(mouse)]
            for kind,callback in zip((13,14),self.callbacks):
                if self.closing.is_set():raise RuntimeError('monitor closing')
                hook=user.SetWindowsHookExW(kind,callback,kernel.GetModuleHandleW(None),0)
                if not hook:raise C.WinError(C.get_last_error())
                hooks.append(hook)
            self.ready.set()
            while not self.closing.is_set():
                received=user.GetMessageW(C.byref(msg),None,0,0)
                if received==0:break
                if received<0:raise C.WinError(C.get_last_error())
                user.TranslateMessage(C.byref(msg));user.DispatchMessageW(C.byref(msg))
        except Exception as error:
            self.error=str(error);self.controller.request_stop('monitor_failed');self.ready.set()
        finally:
            for hook in hooks:user.UnhookWindowsHookEx(hook)
    def close(self):
        self.closing.set()
        if self.thread is None:return
        if self.thread.is_alive() and self.thread_id:
            user=C.WinDLL('user32',use_last_error=True)
            user.PostThreadMessageW.argtypes=[W.DWORD,W.UINT,W.WPARAM,W.LPARAM];user.PostThreadMessageW.restype=W.BOOL
            user.PostThreadMessageW(self.thread_id,0x12,0,0)
        self.thread.join(1.)
        if self.thread.is_alive():self.error='hook teardown pending';self.controller.request_stop('monitor_failed')
        else:self.thread=None;self.thread_id=None;self.callbacks.clear()
