"""Qt-free recording-mode preferences. Stored only; media capture pipelines are not connected yet."""
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import json,os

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
# Mouse side button that toggles 녹화 / 정지하고 저장. The game still receives the click (polling only, no hook).
SIDE_BUTTON_TITLE='옆 버튼으로 녹화'
SIDE_BUTTON_MODES={'upper':('위','마우스 옆 버튼 중 위쪽(앞으로, X2)으로 녹화 시작 / 정지하고 저장. 게임에도 그대로 전달됩니다.'),
    'lower':('아래','마우스 옆 버튼 중 아래쪽(뒤로, X1)으로 녹화 시작 / 정지하고 저장. 게임에도 그대로 전달됩니다.'),
    'off':('끔','옆 버튼으로 녹화하지 않습니다.')}
# Single source of the user-facing mode labels: field -> title, field -> value -> (label, what would be saved).
MODE_TITLES={'system_audio':'시스템 소리','mic':'마이크','webcam':'웹캠'}
MODES={
    'system_audio':{'off':('끔','시스템 소리를 기록하지 않습니다.'),'on':('켬','게임/시스템 소리를 기록합니다.')},
    'mic':{'off':('끔','마이크를 쓰지 않습니다.'),
        'text_only':('텍스트만','음성을 자막(STT) 텍스트로만 남기고 오디오 파일(.flac)은 저장하지 않습니다.'),
        'audio_and_text':('음성+텍스트','마이크 오디오와 STT 텍스트를 함께 저장합니다.')},
    'webcam':{'off':('끔','웹캠을 쓰지 않습니다.'),
        'face_rig_only':('얼굴 리그만','시선/표정 수치만 남기고 원본 영상(.mp4)은 저장하지 않습니다.'),
        'video_and_face_rig':('영상+리그','웹캠 영상과 얼굴 리그를 함께 저장합니다.')}}
NOT_CONNECTED='설정만 저장 · 다음 단계에서 연결'

def default_prefs_path():
    base=os.environ.get('LOCALAPPDATA') or str(Path.home()/'AppData'/'Local')
    return Path(base)/'legamer'/'recording_prefs.json'

@dataclass
class RecordingPrefs:
    system_audio:SystemAudioMode=SystemAudioMode.OFF
    mic:MicMode=MicMode.OFF
    webcam:WebcamMode=WebcamMode.OFF
    side_button_record:SideButtonMode=SideButtonMode.UPPER
    def choose(self,name,value):
        """Set one mode; unknown field -> KeyError, unknown value -> ValueError."""
        mode=ALL_FIELDS[name](value);setattr(self,name,mode);return mode
    def to_dict(self):return {'version':PREFS_VERSION,**{name:getattr(self,name).value for name in ALL_FIELDS}}
    @classmethod
    def from_dict(cls,data):
        """Missing fields keep their defaults (older files); unknown values raise ValueError."""
        if data.get('version')!=PREFS_VERSION:raise ValueError(f"unsupported recording prefs version {data.get('version')!r}")
        return cls(**{name:kind(data[name]) for name,kind in ALL_FIELDS.items() if name in data})
    @classmethod
    def load(cls,path):
        path=Path(path)
        if not path.exists():return cls()
        return cls.from_dict(json.loads(path.read_text(encoding='utf-8')))
    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(self.to_dict(),indent=2),encoding='utf-8');os.replace(temp,path)
