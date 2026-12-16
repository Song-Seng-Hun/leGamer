"""Settings window opened from the tray's 설정… item: one calm scrolling page, status on top, then sections.
A view only: every change goes out as a signal; TrayApp applies it, saves prefs and calls refresh()."""
from dataclasses import dataclass
from PySide6.QtCore import Qt,QRectF,Signal
from PySide6.QtGui import QPainter,QColor,QPen,QFont,QFontMetrics,QGuiApplication
from PySide6.QtWidgets import (QDialog,QWidget,QFrame,QLabel,QPushButton,QComboBox,QScrollArea,QButtonGroup,
    QHBoxLayout,QVBoxLayout,QSizePolicy,QSpinBox)
from .icons import UI_FONT
from .prefs import FIELDS,MODES,MODE_TITLES,SIDE_BUTTON_MODES,record_key_name
from .qr import qr_matrix
from .native import ProtectionResult,exclude_from_capture,native_allowed

BG,SURF,LINE,DIVIDER='#151a22','#1c2330','#2c3646','#232b38'
TEXT,MUTED,FAINT='#e8ecf3','#9aa4b5','#6b7586'
BLUE,GREEN,AMBER='#2f80ff','#46d39a','#ffb238'
MONO='Consolas'
TITLE='leGamer 설정'
AUTO_NAME='자동 (exe 이름)'
# Fixed shortcuts registered by native.GlobalHotkeys, keyed by its hotkey id; feedback keys (ids 6/7) come from SettingsInfo.
FIXED_HOTKEYS=((1,'재개','Ctrl+Shift+F9','긴급 정지 뒤에만'),(3,'지금 구간 버리기','Ctrl+Shift+F11','저장하지 않음'),
    (4,'긴급 정지','Ctrl+Shift+F12','AI 실행도 멈춤'))
HOTKEY_FAILED='등록 실패 · 다른 앱이 사용 중'
SOUND_CUES_NOTE='시작(올라가는 음) / 종료(내려가는 음) · 녹음에는 포함되지 않습니다.'
KILL_NOTE='AI가 실행 중일 때는 녹화 키({key})가 긴급 정지로 동작합니다.'
PHONE_NOTE=("한 번 QR을 찍고 브라우저에서 '홈 화면에 추가'를 해 두면 다음부터 아이콘으로 바로 열려요. "
    "처음 켤 때 Windows 방화벽 창이 뜨면 '개인 네트워크'만 허용하세요. PC 주소(IP)가 바뀌면 QR을 다시 찍으세요. "
    "토큰을 재발급하면 예전 QR과 아이콘은 더 이상 동작하지 않아요. "
    "집처럼 믿을 수 있는 네트워크에서만 켜 주세요. 같은 와이파이의 다른 기기가 토큰을 엿볼 수 있어요.")
STYLE=f"""
QDialog#settings,QWidget#page{{background:{BG};}}
QLabel{{color:{TEXT};background:transparent;}}
QLabel[role="muted"]{{color:{MUTED};}}
QLabel[role="faint"]{{color:{FAINT};}}
QFrame[role="divider"]{{background:{DIVIDER};border:none;}}
QFrame#choice{{background:#11161d;border:1px solid {LINE};border-radius:6px;}}
QFrame#choice QPushButton{{border:none;border-radius:4px;padding:3px 12px;color:{MUTED};background:transparent;}}
QFrame#choice QPushButton:checked{{background:{BLUE};color:#ffffff;}}
QFrame#choice QPushButton:hover:!checked{{color:{TEXT};}}
QPushButton[role="plain"]{{background:{SURF};border:1px solid {LINE};border-radius:6px;padding:3px 14px;color:{TEXT};}}
QPushButton[role="plain"]:hover{{border-color:#3d4859;}}
QPushButton[role="link"]{{background:transparent;border:none;padding:2px 4px;color:{MUTED};}}
QPushButton[role="link"]:hover{{color:{TEXT};}}
QComboBox{{background:{SURF};border:1px solid {LINE};border-radius:6px;padding:3px 10px;color:{TEXT};min-width:150px;}}
QComboBox:disabled{{color:{FAINT};}}
QComboBox::drop-down{{border:none;width:18px;}}
QComboBox QAbstractItemView{{background:{SURF};color:{TEXT};border:1px solid {LINE};selection-background-color:{BLUE};}}
QScrollArea{{background:{BG};border:none;}}
QScrollBar:vertical{{background:{BG};width:8px;margin:4px 2px;}}
QScrollBar::handle:vertical{{background:#323c4c;border-radius:2px;min-height:40px;}}
QScrollBar::add-line,QScrollBar::sub-line{{height:0;}}
"""

@dataclass(frozen=True)
class SettingsInfo:
    """Read-only values shown next to the prefs; built by TrayApp.settings_info()."""
    prefs_path:str|None          # None: demo, nothing is written
    prefs_error:str              # last save/load failure, '' when fine
    output_dir:str
    ffmpeg:str                   # resolved executable, or why none was accepted
    ffmpeg_ok:bool|None          # None: the background probe has not answered yet
    ffmpeg_from_env:bool         # LEGAMER_FFMPEG chose it
    action_format:str
    capture:str
    motion:str                   # '' for action-v1
    record_key_failed:bool
    cli_record_audio:bool
    auto_game_dir:bool
    game_name_override:str|None
    feedback_keys:tuple          # ((hotkey id, label, 'Ctrl+Alt+F9', note), ...)
    failed_hotkeys:frozenset     # GlobalHotkeys ids RegisterHotKey refused
    phone_allowed:bool           # False in --demo-hud: the phone remote never starts there
    phone_url:str                # pairing URL with the token fragment while the server runs, else ''
    phone_error:str              # why the server could not start, '' when fine

def font(size,bold=False,mono=False):
    f=QFont(MONO if mono else UI_FONT);f.setPointSizeF(size);f.setBold(bold);return f

def label(text='',size=10,role=None,bold=False,mono=False,wrap=False):
    w=QLabel(text);w.setFont(font(size,bold,mono));w.setWordWrap(wrap)
    if role:w.setProperty('role',role)
    return w

def button(text,role='plain'):
    b=QPushButton(text);b.setFont(font(9.5));b.setProperty('role',role);b.setCursor(Qt.PointingHandCursor);b.setAutoDefault(False);return b

def divider():
    f=QFrame();f.setFixedHeight(1);f.setProperty('role','divider');return f

class Dot(QWidget):
    """Small status dot: green when fine, amber when something needs a look, faint while still checking (None)."""
    def __init__(self):super().__init__();self.setFixedSize(8,8);self.ok=True
    def set_ok(self,ok):self.ok=ok;self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);p.setPen(Qt.NoPen);p.setBrush(QColor(FAINT if self.ok is None else GREEN if self.ok else AMBER));p.drawEllipse(QRectF(0,0,8,8))

class Keycap(QWidget):
    """A drawn key: neutral face over a darker skirt."""
    def __init__(self,text=''):
        super().__init__();self.font_=font(9,True);self.set_text(text)
    def set_text(self,text):
        self.text=text;self.setFixedSize(max(30,QFontMetrics(self.font_).horizontalAdvance(text)+18),24);self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);r=QRectF(.5,.5,self.width()-1,self.height()-1)
        p.setPen(Qt.NoPen);p.setBrush(QColor('#0d1117'));p.drawRoundedRect(r,5,5)
        top=QRectF(r.x()+1,r.y()+1,r.width()-2,r.height()-4)
        p.setBrush(QColor('#252e3d'));p.setPen(QPen(QColor('#3a4455'),1));p.drawRoundedRect(top,4,4)
        p.setPen(QColor('#d3d9e3'));p.setFont(self.font_);p.drawText(top,Qt.AlignCenter,self.text)

def keys_row(combo):
    box=QWidget();row=QHBoxLayout(box);row.setContentsMargins(0,0,0,0);row.setSpacing(3)
    for i,name in enumerate(combo.split('+')):
        if i:row.addWidget(label('+',8.5,'faint'))
        row.addWidget(Keycap(name))
    return box

class PathLabel(QLabel):
    """One-line path, elided in the middle to fit; the full text stays in `full` and the tooltip."""
    def __init__(self):
        super().__init__();self.full='';self.setFont(font(9,mono=True));self.setProperty('role','muted')
        self.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred);self.setTextInteractionFlags(Qt.TextSelectableByMouse)
    def set_path(self,text):self.full=text;self.setToolTip(text);self.fit()
    def resizeEvent(self,event):super().resizeEvent(event);self.fit()
    def fit(self):self.setText(self.fontMetrics().elidedText(self.full,Qt.ElideMiddle,max(60,self.width())))

class QrView(QWidget):
    """The pairing QR on a white card: whole-pixel modules, 4-module quiet zone. Encodes only when the text changes."""
    def __init__(self,side=188):super().__init__();self.text='';self.matrix=None;self.setFixedSize(side,side)
    def set_text(self,text):
        if text==self.text:return
        self.text=text;self.matrix=qr_matrix(text) if text else None;self.update()
    def paintEvent(self,event):
        if not self.matrix:return
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);p.setPen(Qt.NoPen);p.setBrush(QColor('#ffffff'))
        p.drawRoundedRect(QRectF(0,0,self.width(),self.height()),8,8);p.setRenderHint(QPainter.Antialiasing,False)
        n=len(self.matrix);cell=self.width()//(n+8);x0=y0=(self.width()-cell*n)//2;ink=QColor('#11161d')
        for y,row in enumerate(self.matrix):
            for x,dark in enumerate(row):
                if dark:p.fillRect(x0+x*cell,y0+y*cell,cell,cell,ink)

class Choice(QFrame):
    """Segmented exclusive choice; `picked` fires only on a user click that changes the value."""
    picked=Signal(str)
    def __init__(self,options):
        super().__init__();self.setObjectName('choice');self.value=None;self.buttons={}
        row=QHBoxLayout(self);row.setContentsMargins(2,2,2,2);row.setSpacing(2);group=QButtonGroup(self);group.setExclusive(True)
        for value,text in options.items():
            b=QPushButton(text);b.setCheckable(True);b.setFont(font(9.5));b.setMinimumHeight(26);b.setCursor(Qt.PointingHandCursor);b.setAutoDefault(False)
            group.addButton(b);row.addWidget(b);self.buttons[value]=b;b.clicked.connect(lambda checked=False,v=value:self.click(v))
        self.setSizePolicy(QSizePolicy.Fixed,QSizePolicy.Fixed)
    def click(self,value):
        if value!=self.value:self.value=value;self.picked.emit(value)
    def set_value(self,value):self.value=value;self.buttons[value].setChecked(True)

class SettingsDialog(QDialog):
    mode_chosen=Signal(str,str)      # prefs field, mode value
    record_key_requested=Signal()
    game_name_requested=Signal()
    game_name_chosen=Signal(object)  # name, or None for automatic
    exe_alias_removed=Signal(str)
    folder_requested=Signal()
    phone_remote_chosen=Signal(bool)
    phone_token_requested=Signal()
    sound_cues_chosen=Signal(bool)
    feedback_port_chosen=Signal(object)
    def __init__(self,parent=None,capture_api=None):
        super().__init__(parent);self.setObjectName('settings');self.setWindowTitle(TITLE);self.setModal(False)
        self.capture_api=capture_api;self.capture_excluded=False;self.capture_error=''   # capture_api: native.NativeUiApi seam for tests
        self.setStyleSheet(STYLE);self.setFont(font(10));self.resize(640,700);self.setMinimumWidth(560)
        self.choices={};self.help={};self.alias_rows=[];self.storage_key=None
        outer=QVBoxLayout(self);outer.setContentsMargins(0,0,0,0);outer.setSpacing(0)
        self.scroll=QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setFrameShape(QFrame.NoFrame)
        page=QWidget();page.setObjectName('page');self.body=QVBoxLayout(page);self.body.setContentsMargins(32,26,30,28);self.body.setSpacing(0)
        self.build_summary();self.build_record();self.build_input();self.build_phone();self.build_storage();self.build_info();self.body.addStretch()
        self.scroll.setWidget(page);outer.addWidget(self.scroll,1)
        footer=QFrame();footer.setObjectName('footer');footer.setStyleSheet(f'#footer{{background:{BG};border-top:1px solid {DIVIDER};}}')
        bar=QHBoxLayout(footer);bar.setContentsMargins(32,10,30,12)
        self.saved_note=label('',9,'faint');bar.addWidget(self.saved_note);bar.addStretch()
        close=button('닫기');close.clicked.connect(self.close);bar.addWidget(close);outer.addWidget(footer)
    def showEvent(self,event):
        """Keep the window out of screen recordings: it shows the phone pairing QR and token."""
        super().showEvent(event)
        if self.capture_api is None and not native_allowed():return   # headless/tests: no native window to protect
        try:result=exclude_from_capture(int(self.winId()),self.capture_api)
        except (OSError,RuntimeError) as error:result=ProtectionResult(False,str(error))
        self.capture_excluded=result.ok;self.capture_error=result.reason
    # ---- layout helpers
    def heading(self,text,caption=''):
        self.body.addSpacing(30);self.body.addWidget(label(text,12,bold=True))
        if caption:self.body.addSpacing(4);self.body.addWidget(label(caption,9,'muted',wrap=True))
        self.body.addSpacing(12)
    def row(self,title,control=None,help_key=None,first=False):
        if not first:self.body.addSpacing(12);self.body.addWidget(divider());self.body.addSpacing(12)
        line=QHBoxLayout();line.setSpacing(12);line.addWidget(label(title,10));line.addStretch()
        if control is not None:line.addWidget(control,0,Qt.AlignVCenter)
        self.body.addLayout(line)
        if help_key:help_=label('',9,'faint',wrap=True);self.help[help_key]=help_;self.body.addSpacing(5);self.body.addWidget(help_)
    def choice(self,field,options):
        c=Choice({value:text for value,(text,_) in options.items()});c.picked.connect(lambda value,f=field:self.mode_chosen.emit(f,value))
        self.choices[field]=c;return c
    # ---- sections
    def build_summary(self):
        self.body.addWidget(label('설정',16,bold=True));self.body.addSpacing(4)
        self.body.addWidget(label('바뀐 값은 바로 저장됩니다. 녹화 중이면 다음 녹화부터 적용됩니다.',9.5,'muted',wrap=True));self.body.addSpacing(16)
        self.status={}
        for key in ('ffmpeg','record_key','prefs'):
            line=QHBoxLayout();line.setSpacing(9);dot=Dot();text=label('',9.5,'muted')
            line.addWidget(dot,0,Qt.AlignVCenter);line.addWidget(text,1);self.body.addLayout(line);self.body.addSpacing(6);self.status[key]=(dot,text)
    def build_record(self):
        self.heading('기록','화면·입력과 함께 남길 것을 고릅니다.')
        for i,field in enumerate(FIELDS):self.row(MODE_TITLES[field],self.choice(field,MODES[field]),field,first=i==0)
        self.sound_choice=Choice({'off':'끔','on':'켬'});self.sound_choice.picked.connect(lambda value:self.sound_cues_chosen.emit(value=='on'))
        self.row('녹화 시작/끝 알림음',self.sound_choice,'sound_cues')
    def build_input(self):
        self.heading('단축키·입력')
        key=QWidget();line=QHBoxLayout(key);line.setContentsMargins(0,0,0,0);line.setSpacing(10)
        self.record_keycap=Keycap();change=button('변경');change.clicked.connect(self.record_key_requested.emit);self.change_key=change
        line.addWidget(self.record_keycap);line.addWidget(change)
        self.row('녹화 / 정지하고 저장',key,'record_key',first=True)
        self.row('마우스 옆 버튼으로 녹화',self.choice('side_button_record',SIDE_BUTTON_MODES),'side_button_record')
        self.body.addSpacing(26);self.body.addWidget(label('고정 단축키',9.5,'muted',bold=True));self.body.addSpacing(6)
        self.hotkey_box=QVBoxLayout();self.hotkey_box.setSpacing(0);self.body.addLayout(self.hotkey_box);self.hotkey_rows=None
        self.body.addSpacing(12);self.kill_note=label('',9,'muted',wrap=True);self.body.addWidget(self.kill_note)
    def set_hotkeys(self,rows):
        if rows==self.hotkey_rows:return
        self.hotkey_rows=rows
        while self.hotkey_box.count():
            item=self.hotkey_box.takeAt(0)
            if item.widget():item.widget().deleteLater()
        for name,combo,note,failed in rows:
            w=QWidget();line=QHBoxLayout(w);line.setContentsMargins(0,7,0,7);line.setSpacing(10);line.addWidget(label(name,10))
            if failed:dot=Dot();dot.set_ok(False);line.addWidget(dot,0,Qt.AlignVCenter);line.addWidget(label(HOTKEY_FAILED,9,'muted'))
            else:line.addWidget(label(note,9,'faint'))
            line.addStretch();line.addWidget(keys_row(combo))
            self.hotkey_box.addWidget(w)
    def build_phone(self):
        self.heading('폰 리모컨','폰 브라우저에 큰 녹화 버튼 하나를 띄웁니다. PC와 같은 와이파이에서만 열립니다.')
        self.phone_choice=Choice({'off':'끔','on':'켬'});self.phone_choice.picked.connect(lambda value:self.phone_remote_chosen.emit(value=='on'))
        self.row('폰 리모컨',self.phone_choice,first=True)
        line=QHBoxLayout();line.setSpacing(9);self.phone_dot=Dot();self.phone_status=label('',9.5,'muted',wrap=True)
        line.addWidget(self.phone_dot,0,Qt.AlignVCenter);line.addWidget(self.phone_status,1);self.body.addSpacing(8);self.body.addLayout(line)
        self.pairing=QWidget();pair=QHBoxLayout(self.pairing);pair.setContentsMargins(0,16,0,0);pair.setSpacing(20)
        self.qr=QrView();pair.addWidget(self.qr,0,Qt.AlignTop)
        side=QVBoxLayout();side.setSpacing(8);self.phone_url=PathLabel()
        copy=button('주소 복사');copy.clicked.connect(lambda:QGuiApplication.clipboard().setText(self.phone_url.full))
        rotate=button('토큰 재발급');rotate.clicked.connect(self.phone_token_requested.emit);self.rotate_token=rotate
        buttons=QHBoxLayout();buttons.setSpacing(8);buttons.addWidget(copy);buttons.addWidget(rotate);buttons.addStretch()
        side.addWidget(self.phone_url);side.addLayout(buttons);side.addSpacing(4);side.addWidget(label(PHONE_NOTE,9,'faint',wrap=True));side.addStretch()
        pair.addLayout(side,1);self.body.addWidget(self.pairing)
    def build_storage(self):
        self.heading('저장·폴더')
        names=QWidget();line=QHBoxLayout(names);line.setContentsMargins(0,0,0,0);line.setSpacing(8)
        self.game_names=QComboBox();self.game_names.setFont(font(9.5));self.game_names.activated.connect(self.pick_game_name)
        self.manual_name=button('직접 입력…');self.manual_name.clicked.connect(self.game_name_requested.emit)
        line.addWidget(self.game_names);line.addWidget(self.manual_name)
        self.row('폴더 이름',names,'game_name',first=True)
        self.row('exe 별명',None,'aliases')
        self.alias_box=QVBoxLayout();self.alias_box.setSpacing(0);self.body.addSpacing(6);self.body.addLayout(self.alias_box)
        open_=button('열기');open_.clicked.connect(self.folder_requested.emit)
        self.row('출력 폴더',open_);self.output_path=PathLabel();self.body.addSpacing(5);self.body.addWidget(self.output_path)
    def build_info(self):
        self.heading('환경·정보')
        from ..runtime.feedback_bridge import ANTI_CHEAT_NOTICE
        self.feedback_port = QSpinBox()
        self.feedback_port.setRange(0, 65535)
        self.feedback_port.setSpecialValueText('끔')
        self.feedback_port.setToolTip(ANTI_CHEAT_NOTICE)
        apply_port = button('저장')
        apply_port.clicked.connect(self.save_feedback_port)
        controls = QWidget()
        inline = QHBoxLayout(controls)
        inline.setContentsMargins(0, 0, 0, 0)
        inline.addWidget(self.feedback_port)
        inline.addWidget(apply_port)
        self.row('로컬 피드백 포트', controls, 'feedback_port', first=True)
        self.help['feedback_port'].setText('0은 끔. 1024–65535를 설정하면 다음 실행부터 127.0.0.1에서 수신합니다. 안티치트 게임에는 사용하지 마세요.')
        self.info={}
        for i,(key,title) in enumerate((('prefs','설정 파일'),('ffmpeg','ffmpeg'),('action_format','행동 형식'),('motion','움직임'),('capture','캡처'))):
            if i:self.body.addSpacing(10)
            line=QHBoxLayout();line.setSpacing(12);name=label(title,9.5,'muted');name.setFixedWidth(84);value=PathLabel()
            line.addWidget(name);line.addWidget(value,1);self.body.addLayout(line);self.info[key]=value
    # ---- values
    def save_feedback_port(self):
        port = self.feedback_port.value()
        if 0 < port < 1024:
            self.help['feedback_port'].setText('0 또는 1024–65535를 입력하세요.')
            return
        self.feedback_port_chosen.emit(port or None)

    def pick_game_name(self,index):self.game_name_chosen.emit(self.game_names.itemData(index))
    def remove_alias(self,exe):self.exe_alias_removed.emit(exe)
    def refresh(self,prefs,info):
        """Show `prefs` (RecordingPrefs) and `info` (SettingsInfo). Safe to call any time; emits nothing."""
        if not self.feedback_port.hasFocus():
            self.feedback_port.setValue(prefs.feedback_bridge_port or 0)
        for field,c in self.choices.items():c.set_value(getattr(prefs,field).value)
        for field in FIELDS:self.help[field].setText(MODES[field][getattr(prefs,field).value][1])
        if info.cli_record_audio and prefs.mic.value=='off':self.help['mic'].setText('--record-audio로 실행 중이라 이번 실행 동안 마이크 녹음(FLAC)을 저장합니다. 설정값은 끔으로 남습니다.')
        self.sound_choice.set_value('on' if prefs.sound_cues else 'off')
        self.help['sound_cues'].setText(SOUND_CUES_NOTE if prefs.sound_cues else '알림음 없이 녹화합니다.')
        self.help['side_button_record'].setText(SIDE_BUTTON_MODES[prefs.side_button_record.value][1])
        key=record_key_name(prefs.record_key);self.record_keycap.set_text(key)
        self.help['record_key'].setText('다른 앱이 이 키를 쓰고 있어 등록하지 못했어요. 다른 키로 바꿔 주세요.' if info.record_key_failed else '게임에서 쓰지 않는 키 하나로 녹화를 시작하고, 다시 누르면 저장합니다.')
        self.set_hotkeys(tuple((name,combo,note,id_ in info.failed_hotkeys) for id_,name,combo,note in FIXED_HOTKEYS+tuple(info.feedback_keys)));self.kill_note.setText(KILL_NOTE.format(key=key))
        self.refresh_phone(prefs,info);self.refresh_storage(prefs,info);self.refresh_info(info,key)
    def refresh_phone(self,prefs,info):
        self.phone_choice.set_value('on' if prefs.phone_remote else 'off');self.phone_choice.setEnabled(info.phone_allowed)
        if not info.phone_allowed:ok,text=None,'데모 · 폰 리모컨을 켜지 않습니다'
        elif info.phone_error:ok,text=False,info.phone_error
        elif info.phone_url:ok,text=True,'실행 중 · '+info.phone_url.split('/#')[0]
        else:ok,text=None,'꺼짐'
        self.phone_dot.set_ok(ok);self.phone_status.setText(text)
        self.pairing.setVisible(bool(info.phone_url));self.qr.set_text(info.phone_url)
        if self.phone_url.full!=info.phone_url:self.phone_url.set_path(info.phone_url)
    def refresh_storage(self,prefs,info):
        key=(tuple(prefs.recent_game_names),info.game_name_override,info.auto_game_dir,tuple(sorted(prefs.exe_aliases.items())),info.output_dir)
        if key==self.storage_key:return   # refresh runs on every tray state; rebuilding would close an open combo popup
        self.storage_key=key
        self.game_names.clear();self.game_names.addItem(AUTO_NAME,None)
        for name in prefs.recent_game_names:self.game_names.addItem(name,name)
        self.game_names.setCurrentIndex(max(0,self.game_names.findData(info.game_name_override)) if info.game_name_override else 0)
        self.game_names.setEnabled(info.auto_game_dir);self.manual_name.setEnabled(info.auto_game_dir)
        self.help['game_name'].setText('녹화한 창의 exe 이름으로 폴더를 만듭니다. 바꾸면 다음 녹화부터 적용됩니다.' if info.auto_game_dir else '--no-auto-game-dir로 실행 중이라 출력 폴더에 바로 저장합니다.')
        self.help['aliases'].setText('exe마다 기억한 폴더 이름입니다. 지우면 다음 녹화부터 exe 이름을 씁니다.')
        for w in self.alias_rows:self.alias_box.removeWidget(w);w.deleteLater()
        self.alias_rows=[]
        for exe,name in sorted(prefs.exe_aliases.items()) or [(None,None)]:
            w=QWidget();line=QHBoxLayout(w);line.setContentsMargins(0,4,0,4);line.setSpacing(10)
            if exe is None:line.addWidget(label('저장된 별명이 없습니다.',9,'faint'))
            else:
                line.addWidget(label(f'{exe}  →  {name}',9,'muted',mono=True));line.addStretch()
                remove=button('지우기','link');remove.setFont(font(9));remove.clicked.connect(lambda checked=False,k=exe:self.remove_alias(k));line.addWidget(remove);w.remove=remove
            w.exe=exe;self.alias_box.addWidget(w);self.alias_rows.append(w)
        self.output_path.set_path(info.output_dir)
    def refresh_info(self,info,key):
        self.info['prefs'].set_path(info.prefs_path or '데모 · 파일에 저장하지 않음')
        self.info['ffmpeg'].set_path(info.ffmpeg+('  (LEGAMER_FFMPEG)' if info.ffmpeg_from_env else ''))
        self.info['action_format'].set_path(info.action_format);self.info['motion'].set_path(info.motion or '없음 (action-v1)');self.info['capture'].set_path(info.capture)
        states={'ffmpeg':(info.ffmpeg_ok,'ffmpeg 확인 중' if info.ffmpeg_ok is None else 'ffmpeg 찾음' if info.ffmpeg_ok else 'ffmpeg를 찾지 못함 · 아래 환경·정보를 확인하세요'),
            'record_key':(not info.record_key_failed,f'녹화 키 {key} 등록됨' if not info.record_key_failed else f'녹화 키 {key} 등록 실패 · 다른 앱이 사용 중'),
            'prefs':(bool(info.prefs_path) and not info.prefs_error,info.prefs_error or ('설정 파일에 저장됨' if info.prefs_path else '데모 · 설정을 파일에 저장하지 않음'))}
        for name,(ok,text) in states.items():dot,line=self.status[name];dot.set_ok(ok);line.setText(text)
        self.saved_note.setText('자동 저장 · recording_prefs.json' if info.prefs_path else '데모 · 저장하지 않음')
