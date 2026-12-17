"""Physical set-1 keyboard identities for Action."""
from .codec import SCAN_CODES
from .action_registry import PHYSICAL_CHANNELS,PHYSICAL_MOUSE_BUTTONS

PHYSICAL_SCAN_CODES=dict(SCAN_CODES)
PHYSICAL_SCAN_CODES.update({f'F{i}':0x3f+i-5 for i in range(5,11)})
PHYSICAL_SCAN_CODES.update(F11=0x57,F12=0x58,Grave=0x29,Minus=0x0c,Equal=0x0d,LBracket=0x1a,RBracket=0x1b,
    Backslash=0x2b,Semicolon=0x27,Apostrophe=0x28,Comma=0x33,Period=0x34,Slash=0x35,CapsLock=0x3a,
    Insert=0xe052,PrintScreen=0xe037,ScrollLock=0x46,LWin=0xe05b,RWin=0xe05c,Menu=0xe05d,NumLock=0x45,
    Numpad0=0x52,Numpad1=0x4f,Numpad2=0x50,Numpad3=0x51,Numpad4=0x4b,Numpad5=0x4c,Numpad6=0x4d,
    Numpad7=0x47,Numpad8=0x48,Numpad9=0x49,NumpadDivide=0xe035,NumpadMultiply=0x37,NumpadSubtract=0x4a,
    NumpadAdd=0x4e,NumpadDecimal=0x53,NumpadEnter=0xe01c,Hangul=0xf2,Hanja=0xf1,IntlBackslash=0x56)
SPECIAL_VKS={'Pause':0x13,'Hangul':0x15,'Hanja':0x19}
MOUSE_VKS={'LMB':1,'RMB':2,'MMB':4,'X1':5,'X2':6}
PHYSICAL_CAPABILITIES=tuple(c in PHYSICAL_MOUSE_BUTTONS or c in PHYSICAL_SCAN_CODES or c in SPECIAL_VKS for c in PHYSICAL_CHANNELS)
