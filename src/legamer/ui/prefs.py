"""Qt-free recording preferences. Mic and game audio are wired (saved as FLAC); webcam remains a preference."""
from dataclasses import dataclass,field
from enum import Enum
from pathlib import Path
import json,os,secrets
from ..dataset.mixed import sanitize_game_name

class SystemAudioMode(str,Enum):
    OFF='off';ON='on'

class MicMode(str,Enum):
    OFF='off';TEXT_ONLY='text_only';AUDIO_AND_TEXT='audio_and_text'

class WebcamMode(str,Enum):
    OFF='off';FACE_RIG_ONLY='face_rig_only';VIDEO_AND_FACE_RIG='video_and_face_rig'

class SideButtonMode(str,Enum):
    UPPER='upper';LOWER='lower';OFF='off'

FIELDS={'system_audio':SystemAudioMode,'mic':MicMode,'webcam':WebcamMode}   # media modes ("기록할 항목")
ALL_FIELDS={**FIELDS,'side_button_record':SideButtonMode}
PREFS_VERSION=1
# Mouse side button that toggles 녹화 / 정지하고 저장. Polling only (no hook), so the click also reaches the app in front.
SIDE_BUTTON_MODES={'upper':('위','마우스 옆 버튼 중 위쪽(앞으로, X2)으로 녹화 시작 / 정지하고 저장. 클릭이 앞에 있는 앱에도 전달됩니다(예: 앞으로 가기).'),
    'lower':('아래','마우스 옆 버튼 중 아래쪽(뒤로, X1)으로 녹화 시작 / 정지하고 저장. 클릭이 앞에 있는 앱에도 전달됩니다(예: 뒤로 가기).'),
    'off':('끔','옆 버튼으로 녹화하지 않습니다.')}
# Single source of the user-facing mode labels: field -> title, field -> value -> (label, what would be saved).
MODE_TITLES={'system_audio':'시스템 소리','mic':'마이크','webcam':'웹캠'}
MODES={
    'system_audio':{'off':('끔','시스템 소리를 기록하지 않습니다.'),'on':('켬','선택하거나 자동 추적한 창의 프로세스 소리를 별도 무손실 오디오 파일에 기록합니다. 창이 없으면 오디오만 대기하며 전체 화면 녹화는 계속됩니다. 지원하지 않는 Windows에서는 경고합니다.')},
    'mic':{'off':('끔','마이크를 쓰지 않습니다.'),
        'text_only':('텍스트용 녹음','현재는 후처리 STT용 마이크 녹음(FLAC)을 저장합니다(다음 녹화부터). 자동 STT·원음 삭제는 아직 연결되지 않았습니다.'),
        'audio_and_text':('음성+텍스트','마이크 녹음(FLAC)을 저장합니다(다음 녹화부터). STT 텍스트는 후처리 정렬이 필요합니다.')},
    'webcam':{'off':('끔','웹캠을 쓰지 않습니다.'),
        'face_rig_only':('얼굴 리그만','현재는 설정만 저장합니다. 얼굴 리그 추출은 아직 연결되지 않았습니다.'),
        'video_and_face_rig':('영상+리그','현재는 설정만 저장합니다. 웹캠 영상·리그 캡처는 아직 연결되지 않았습니다.')}}

# One keyboard key (no modifiers) that toggles record / save through RegisterHotKey, so only leGamer gets it.
VK_PAUSE=0x13
RECORD_KEY_TITLE='녹화 키 정하기'
RECORD_KEY_PROMPT='원하는 키를 눌러 주세요 · 게임에서 쓰지 않는 키를 고르세요 · Esc 취소'
_MODIFIER_REASON='Shift, Ctrl, Alt는 혼자 쓸 수 없어요.'
_REFUSED=[(range(0x10,0x13),_MODIFIER_REASON),(range(0xA0,0xA6),_MODIFIER_REASON),(range(0x5B,0x5D),'Windows 키는 쓸 수 없어요.'),
    (range(0x41,0x5B),'글자 키는 입력과 겹쳐서 쓸 수 없어요.'),(range(0x30,0x3A),'숫자 키는 입력과 겹쳐서 쓸 수 없어요.'),
    (range(0x78,0x7C),'F9~F12는 Ctrl+Shift 단축키에 쓰고 있어요.'),
    ((0x0D,),'Enter는 쓸 수 없어요.'),((0x20,),'Space는 쓸 수 없어요.'),((0x09,),'Tab은 쓸 수 없어요.'),((0x1B,),'Esc는 쓸 수 없어요.')]
_KEY_NAMES={0x08:'Backspace',0x13:'Pause',0x14:'CapsLock',0x21:'PageUp',0x22:'PageDown',0x23:'End',0x24:'Home',0x25:'←',0x26:'↑',0x27:'→',0x28:'↓',
    0x2C:'PrintScreen',0x2D:'Insert',0x2E:'Delete',0x5D:'Menu',0x90:'NumLock',0x91:'ScrollLock',
    0xBA:';',0xBB:'=',0xBC:',',0xBD:'-',0xBE:'.',0xBF:'/',0xC0:'`',0xDB:'[',0xDC:'\\',0xDD:']',0xDE:"'",
    **{0x60+n:f'Num{n}' for n in range(10)},0x6A:'Num*',0x6B:'Num+',0x6D:'Num-',0x6E:'Num.',0x6F:'Num/',**{0x6F+n:f'F{n}' for n in range(1,25)}}

def record_key_problem(vk):
    """Plain Korean reason why `vk` cannot be the record key, or '' when it can."""
    if isinstance(vk,bool) or not isinstance(vk,int) or not 0x08<=vk<=0xFE:return '이 키는 쓸 수 없어요.'
    return next((reason for keys,reason in _REFUSED if vk in keys),'')

def record_key_name(vk):return _KEY_NAMES.get(vk,f'키 0x{vk:02X}')

PHONE_REMOTE_PORT=18765   # LAN phone remote; off unless the user turns it on in settings

def new_phone_token():return secrets.token_urlsafe(24)

def default_prefs_path():
    base=os.environ.get('LOCALAPPDATA') or str(Path.home()/'AppData'/'Local')
    return Path(base)/'legamer'/'recording_prefs.json'

@dataclass
class RecordingPrefs:
    system_audio:SystemAudioMode=SystemAudioMode.OFF
    mic:MicMode=MicMode.OFF
    webcam:WebcamMode=WebcamMode.OFF
    side_button_record:SideButtonMode=SideButtonMode.OFF
    record_key:int=VK_PAUSE
    recent_game_names:tuple[str,...]=()
    exe_aliases:dict[str,str]=field(default_factory=dict)
    phone_remote:bool=False
    phone_remote_token:str=''
    phone_remote_port:int=PHONE_REMOTE_PORT
    sound_cues:bool=True          # record start/stop chimes (ui.sound_cues); never in the recording
    capture_target:str='monitor'
    feedback_bridge_port:int | None=None
    def __post_init__(self):
        self.set_capture_target(self.capture_target)
        self.set_feedback_bridge_port(self.feedback_bridge_port)
        recent=self.recent_game_names;aliases=self.exe_aliases
        if not isinstance(self.sound_cues,bool):raise ValueError('sound cues switch must be bool')
        if not isinstance(self.phone_remote,bool) or not isinstance(self.phone_remote_token,str):raise ValueError('phone remote needs a bool switch and a text token')
        if isinstance(self.phone_remote_port,bool) or not isinstance(self.phone_remote_port,int) or not 1024<=self.phone_remote_port<=65535:raise ValueError('phone remote port must be 1024..65535')
        if not isinstance(recent,(tuple,list)) or any(not isinstance(n,str) or not n.strip() for n in recent):raise ValueError('recent names must be nonempty strings')
        if not isinstance(aliases,dict) or any(not isinstance(k,str) or not k.strip() or not isinstance(v,str) or not v.strip() for k,v in aliases.items()):raise ValueError('exe aliases require nonempty string names')
        self.recent_game_names=tuple(dict.fromkeys(sanitize_game_name(n) for n in recent))[:8]
        normalized={}
        for key,value in aliases.items():
            key=sanitize_game_name(key);value=sanitize_game_name(value)
            if key in normalized and normalized[key]!=value:raise ValueError('conflicting normalized exe aliases')
            normalized[key]=value
        self.exe_aliases=normalized
    def remember_game_name(self,name):
        if not isinstance(name,str):raise ValueError('game name must be text')
        if not name.strip():return None
        name=sanitize_game_name(name);self.recent_game_names=(name,)+tuple(n for n in self.recent_game_names if n!=name)[:7];return name
    def set_exe_alias(self,exe_name,game_name):
        if not isinstance(exe_name,str) or not exe_name.strip() or not isinstance(game_name,str) or not game_name.strip():raise ValueError('exe and game names required')
        self.exe_aliases[sanitize_game_name(exe_name)]=sanitize_game_name(game_name)
    def remove_exe_alias(self,exe_name):
        self.exe_aliases.pop(sanitize_game_name(exe_name),None)
    def set_record_key(self,vk):
        problem=record_key_problem(vk)
        if problem:raise ValueError(problem)
        self.record_key=vk;return vk
    def set_phone_remote(self,on):
        """Turning it on makes a token when there is none yet."""
        if not isinstance(on,bool):raise ValueError('phone remote switch must be bool')
        self.phone_remote=on
        if on and not self.phone_remote_token:self.phone_remote_token=new_phone_token()
    def rotate_phone_token(self):self.phone_remote_token=new_phone_token();return self.phone_remote_token
    def set_capture_target(self,target):
        if target not in ('monitor','active_window'):raise ValueError('capture target must be monitor or active_window')
        self.capture_target=target
    def set_feedback_bridge_port(self,port):
        self.feedback_bridge_port=self.effective_feedback_bridge_port(port) if port is not None else None

    def effective_feedback_bridge_port(self,override=None):
        port=self.feedback_bridge_port if override is None else override
        if port is not None and (type(port) is not int or not 1024<=port<=65535):
            raise ValueError('feedback bridge port must be 1024..65535 or disabled')
        return port

    def set_sound_cues(self,on):
        if not isinstance(on,bool):raise ValueError('sound cues switch must be bool')
        self.sound_cues=on
    def choose(self,name,value):
        """Set one mode; unknown field -> KeyError, unknown value -> ValueError."""
        if name=='record_key':return self.set_record_key(value)
        mode=ALL_FIELDS[name](value);setattr(self,name,mode);return mode
    def to_dict(self):return {'version':PREFS_VERSION,**{name:getattr(self,name).value for name in ALL_FIELDS},'record_key':self.record_key,'recent_game_names':list(self.recent_game_names),'exe_aliases':dict(self.exe_aliases),
        'phone_remote':self.phone_remote,'phone_remote_token':self.phone_remote_token,'phone_remote_port':self.phone_remote_port,'sound_cues':self.sound_cues,'capture_target':self.capture_target,'feedback_bridge_port':self.feedback_bridge_port}
    @classmethod
    def from_dict(cls,data):
        """Missing fields keep their defaults (older files); unknown values raise ValueError."""
        if data.get('version')!=PREFS_VERSION:raise ValueError(f"unsupported recording prefs version {data.get('version')!r}")
        prefs=cls(**{name:kind(data[name]) for name,kind in ALL_FIELDS.items() if name in data},recent_game_names=data.get('recent_game_names',()),exe_aliases=data.get('exe_aliases',{}),
            phone_remote=data.get('phone_remote',False),phone_remote_token=data.get('phone_remote_token',''),phone_remote_port=data.get('phone_remote_port',PHONE_REMOTE_PORT),sound_cues=data.get('sound_cues',True),capture_target=data.get('capture_target','monitor'),feedback_bridge_port=data.get('feedback_bridge_port'))
        if 'record_key' in data:prefs.set_record_key(data['record_key'])
        return prefs
    @classmethod
    def load(cls,path,*,default_capture_target='monitor'):
        path=Path(path)
        if not path.exists():return cls(capture_target=default_capture_target)
        data=json.loads(path.read_text(encoding='utf-8'))
        data.setdefault('capture_target',default_capture_target)
        return cls.from_dict(data)
    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(self.to_dict(),indent=2),encoding='utf-8');os.replace(temp,path)
