"""Physical set1 keyboard identities; v1 public registry is unchanged."""
from .codec import SCAN_CODES
from .action_registry import CHANNELS_V2,MOUSE_V2

SCANS_V2=dict(SCAN_CODES)
SCANS_V2.update({f'F{i}':0x3f+i-5 for i in range(5,11)})
SCANS_V2.update(F11=0x57,F12=0x58,Grave=0x29,Minus=0x0c,Equal=0x0d,LBracket=0x1a,RBracket=0x1b,
    Backslash=0x2b,Semicolon=0x27,Apostrophe=0x28,Comma=0x33,Period=0x34,Slash=0x35,CapsLock=0x3a,
    Insert=0xe052,PrintScreen=0xe037,ScrollLock=0x46,LWin=0xe05b,RWin=0xe05c,Menu=0xe05d,NumLock=0x45,
    Numpad0=0x52,Numpad1=0x4f,Numpad2=0x50,Numpad3=0x51,Numpad4=0x4b,Numpad5=0x4c,Numpad6=0x4d,
    Numpad7=0x47,Numpad8=0x48,Numpad9=0x49,NumpadDivide=0xe035,NumpadMultiply=0x37,NumpadSubtract=0x4a,
    NumpadAdd=0x4e,NumpadDecimal=0x53,NumpadEnter=0xe01c,Hangul=0xf2,Hanja=0xf1,IntlBackslash=0x56)
SPECIAL_VKS={'Pause':0x13,'Hangul':0x15,'Hanja':0x19}
MOUSE_VKS={'LMB':1,'RMB':2,'MMB':4,'X1':5,'X2':6}
CAPABILITIES_V2=tuple(c in MOUSE_V2 or c in SCANS_V2 or c in SPECIAL_VKS for c in CHANNELS_V2)
