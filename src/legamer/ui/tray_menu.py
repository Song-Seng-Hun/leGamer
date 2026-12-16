"""Plain, system-styled tray menu: everyday actions only. Configuration lives in the 설정… window (settings_dialog)."""
from PySide6.QtWidgets import QMenu,QWidget,QWidgetAction,QLabel,QVBoxLayout
from PySide6.QtGui import QActionGroup,QFont
from PySide6.QtCore import Qt,Signal
from .prefs import VK_PAUSE,record_key_name
from .settings_dialog import QrView

STATUS_TEXT={'idle':'대기','recording':'녹화 중','paused_focus':'일시정지','executing':'실행 중','error':'오류'}
# One toggle, same rule as app.toggle_record (record key / side button): 녹화 with no session, 정지 (= save) while a session is open,
# 긴급 정지 while the AI is executing.
TOGGLE_TEXT={False:'녹화',True:'정지'}
WINDOW_FOCUS_WAIT_TEXT='선택 창 포커스 대기'
KILL_TEXT='긴급 정지'
# Shortcut text mirrors native.GlobalHotkeys (Ctrl+Shift+F9); the toggle shows the user's record key.
COMMANDS={'record':('재개','Ctrl+Shift+F9'),'settings':('설정…',''),'folder':('출력 폴더 열기',''),'power':('종료','')}
MONITOR_LABEL='왼쪽 모니터 전체'
TARGET_TITLE='게임·오디오 창 추적'
TITLE_LIMIT=60
QR_SIDE=144                    # whole-pixel modules: 3 px each for the usual LAN pairing URL (v4/v5)
QR_CAPTION='폰 리모컨'

def short(title):
    title=title or '(제목 없음)'
    return title[:TITLE_LIMIT-1]+'…' if len(title)>TITLE_LIMIT else title

class TrayMenu(QMenu):
    selected=Signal(object)      # hwnd of the chosen target window
    def __init__(self,actions,*,window_capture=False):
        """`actions` maps toggle/record/settings/folder/power/pick/monitor to callables."""
        super().__init__();self.setToolTipsVisible(True);self.actions_by_name=actions;self.items={}
        self.titles={};self.key_text='';self.window_capture=window_capture;self.target_title='녹화 대상' if window_capture else TARGET_TITLE;self.state=dict(active=False,status='idle')
        self.status=self.addAction('');self.status.setEnabled(False)
        self.items['toggle']=self.addAction('');self.items['toggle'].triggered.connect(lambda checked=False:self.actions_by_name['toggle']())
        self.add_command('record')
        self.addSeparator()
        self.windows=self.addMenu(self.target_title);self.items['pick']=self.windows.menuAction();self.set_windows(None)
        self.add_command('settings');self.add_command('folder');self.addSeparator();self.add_command('power')
        self.phone_url='';self.add_qr()
        self.set_record_key(VK_PAUSE);self.aboutToShow.connect(self.request_windows);self.set_state(self.state)
    def add_qr(self):
        """Pairing QR at the bottom, one right-click away; shown only by set_state's rule."""
        self.qr_separator=self.addSeparator();box=QWidget();column=QVBoxLayout(box);column.setContentsMargins(12,6,12,8);column.setSpacing(4)
        self.qr=QrView(QR_SIDE);self.qr_caption=QLabel();self.qr_caption.setEnabled(False)   # disabled text: subtle in light and dark menus
        caption_font=QFont(self.qr_caption.font());caption_font.setPointSizeF(8.5);self.qr_caption.setFont(caption_font)
        column.addWidget(self.qr,0,Qt.AlignHCenter);column.addWidget(self.qr_caption,0,Qt.AlignHCenter)
        self.items['qr']=QWidgetAction(self);self.items['qr'].setDefaultWidget(box);self.addAction(self.items['qr'])
    def set_phone_url(self,url):
        """Pairing URL while the phone remote runs, else ''."""
        self.phone_url=url or '';self.set_state(self.state)
    def add_command(self,name):
        text,keys=COMMANDS[name];action=self.addAction(f'{text}\t{keys}' if keys else text)
        action.triggered.connect(lambda checked=False,n=name:self.actions_by_name[n]());self.items[name]=action
    def request_windows(self):
        """Refresh the window list each time the menu opens, while a target may still be chosen."""
        if self.items['pick'].isEnabled():self.actions_by_name['pick']()
    def set_record_key(self,vk,failed=False):
        """Show the record key next to the toggle it drives; a key that failed to register shows nothing."""
        self.key_text='' if failed else record_key_name(vk);self.set_state(self.state)
    def set_windows(self,windows,target=None):
        """Show window choices and the separate full-monitor mode for Action V2."""
        self.windows.clear();group=QActionGroup(self.windows);group.setExclusive(True)
        mode=self.state.get('tracking_mode',self.state.get('target_kind','monitor'))
        follow=self.windows.addAction('최상단 창 (자동)');follow.setCheckable(True)
        follow.setChecked(mode=='active_window' or (not self.window_capture and mode=='monitor'))
        group.addAction(follow);follow.triggered.connect(lambda checked=False:self.actions_by_name['active_window']())
        capture=self.windows.addAction('영상: '+MONITOR_LABEL)
        if self.window_capture:
            capture.setCheckable(True);capture.setChecked(mode=='monitor');group.addAction(capture)
            capture.triggered.connect(lambda checked=False:self.actions_by_name['monitor']())
        else:
            capture.setEnabled(False)
        self.windows.addSeparator()
        if not windows:
            placeholder=self.windows.addAction('창 목록 불러오는 중…' if windows is None else '선택할 창 없음');placeholder.setEnabled(False);return
        window_target=self.state.get('tracking_target',target) if self.state.get('tracking_mode',self.state.get('target_kind'))=='window' else None
        for row in windows:
            self.titles[row['hwnd']]=row['title']
            action=self.windows.addAction(f"{short(row['title'])}  ·  {row['pid']}");action.setCheckable(True);action.setChecked(row['hwnd']==window_target)
            group.addAction(action);action.triggered.connect(lambda checked=False,h=row['hwnd']:self.selected.emit(h))
    def target_label(self):
        if self.state.get('tracking_mode',self.state.get('target_kind'))=='window':
            return short(self.titles.get(self.state.get('tracking_target',self.state.get('target')),'선택한 창'))
        if self.window_capture and self.state.get('tracking_mode',self.state.get('target_kind','monitor'))=='monitor':
            return MONITOR_LABEL
        return short(self.state.get('tracked_window_title') or '최상단 창 (자동)')
    def set_state(self,state):
        self.state=dict(state);active=bool(state.get('active'));status=state.get('status','idle');saving=bool(state.get('saving'))
        ready=state.get('ready',True)
        text='준비 중…' if not ready and status not in ('error','executing') else '저장 중…' if saving else KILL_TEXT if status=='executing' else TOGGLE_TEXT[active]
        self.items['toggle'].setEnabled(not saving and (ready or status=='executing'))
        self.items['toggle'].setText(text+(f'\t{self.key_text}' if self.key_text else ''))
        self.items['record'].setVisible(bool(active and state.get('emergency') and not saving))   # 재개 only after an emergency stop
        self.items['pick'].setEnabled(not active and not saving);self.windows.setTitle(f'{self.target_title}: {self.target_label()}')
        detail=f" · 세그먼트 {state.get('segment_count',0)}" if active else ''
        if status=='recording' and state.get('input_recording') and not saving:
            detail+=' · 입력 상태 확인됨' if state.get('input_state_ready') else ' · 입력 상태 확인 중'
        if (total := state.get('label_ticks',0)) and not active:
            valid=state['valid_label_ticks']
            detail+=f' · 유효 액션 {valid:,}/{total:,}틱 ({valid/total:.1%})'
        if state.get('storage_notice'):detail+=' · '+state['storage_notice']
        if state.get('pending_capture_notice'):detail+=' · '+state['pending_capture_notice']
        status_text=WINDOW_FOCUS_WAIT_TEXT if state.get('waiting_for_window_focus') else STATUS_TEXT.get(status,status)
        self.status.setText(f"● {('저장 중…' if saving else status_text)}{detail}")
        # The menu can land in a whole-monitor capture: the token-bearing QR never shows while recording.
        show_qr=bool(self.phone_url) and not active and not saving
        if show_qr:self.qr.set_text(self.phone_url);self.qr_caption.setText(f"{QR_CAPTION} · {self.phone_url.split('://',1)[-1].split('/',1)[0]}")
        self.qr_separator.setVisible(show_qr);self.items['qr'].setVisible(show_qr)
