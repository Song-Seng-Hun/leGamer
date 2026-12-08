"""Plain, system-styled tray menu: everyday actions only. Configuration lives in the 설정… window (settings_dialog)."""
from PySide6.QtWidgets import QMenu
from PySide6.QtGui import QActionGroup
from PySide6.QtCore import Signal
from .prefs import VK_PAUSE,record_key_name

STATUS_TEXT={'idle':'대기','recording':'녹화 중','paused_focus':'일시정지','executing':'실행 중','error':'오류'}
# One toggle, same rule as app.toggle_record (record key / side button): 녹화 with no session, 정지 (= save) while a session is open,
# 긴급 정지 while the AI is executing.
TOGGLE_TEXT={False:'녹화',True:'정지'}
KILL_TEXT='긴급 정지'
# Shortcut text mirrors native.GlobalHotkeys (Ctrl+Shift+F9); the toggle shows the user's record key.
COMMANDS={'record':('재개','Ctrl+Shift+F9'),'settings':('설정…',''),'folder':('출력 폴더 열기',''),'power':('종료','')}
MONITOR_LABEL='왼쪽 모니터 전체'
TARGET_TITLE='대상'
TITLE_LIMIT=60

def short(title):
    title=title or '(제목 없음)'
    return title[:TITLE_LIMIT-1]+'…' if len(title)>TITLE_LIMIT else title

class TrayMenu(QMenu):
    selected=Signal(object)      # hwnd of the chosen target window
    def __init__(self,actions):
        """`actions` maps toggle/record/settings/folder/power/pick/monitor to callables."""
        super().__init__();self.setToolTipsVisible(True);self.actions_by_name=actions;self.items={}
        self.titles={};self.key_text='';self.state=dict(active=False,status='idle')
        self.status=self.addAction('');self.status.setEnabled(False)
        self.items['toggle']=self.addAction('');self.items['toggle'].triggered.connect(lambda checked=False:self.actions_by_name['toggle']())
        self.add_command('record')
        self.addSeparator()
        self.windows=self.addMenu(TARGET_TITLE);self.items['pick']=self.windows.menuAction();self.set_windows(None)
        self.add_command('settings');self.add_command('folder');self.addSeparator();self.add_command('power')
        self.set_record_key(VK_PAUSE);self.aboutToShow.connect(self.request_windows);self.set_state(self.state)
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
        """Target submenu: the default monitor entry, then windows. `None` means the window list has not arrived yet."""
        self.windows.clear();group=QActionGroup(self.windows);group.setExclusive(True)
        monitor=self.windows.addAction(MONITOR_LABEL);monitor.setCheckable(True);monitor.setChecked(self.state.get('target_kind','monitor')!='window')
        group.addAction(monitor);monitor.triggered.connect(lambda checked=False:self.actions_by_name['monitor']())
        self.windows.addSeparator()
        if not windows:
            placeholder=self.windows.addAction('창 목록 불러오는 중…' if windows is None else '선택할 창 없음');placeholder.setEnabled(False);return
        window_target=target if self.state.get('target_kind')=='window' else None
        for row in windows:
            self.titles[row['hwnd']]=row['title']
            action=self.windows.addAction(f"{short(row['title'])}  ·  {row['pid']}");action.setCheckable(True);action.setChecked(row['hwnd']==window_target)
            group.addAction(action);action.triggered.connect(lambda checked=False,h=row['hwnd']:self.selected.emit(h))
    def target_label(self):
        if self.state.get('target_kind')=='window' and self.state.get('target'):return short(self.titles.get(self.state['target'],''))
        return MONITOR_LABEL
    def set_state(self,state):
        self.state=dict(state);active=bool(state.get('active'));status=state.get('status','idle')
        text=KILL_TEXT if status=='executing' else TOGGLE_TEXT[active]
        self.items['toggle'].setText(text+(f'\t{self.key_text}' if self.key_text else ''))
        self.items['record'].setVisible(bool(active and state.get('emergency')))   # 재개 only after an emergency stop
        self.items['pick'].setEnabled(not active);self.windows.setTitle(f'{TARGET_TITLE}: {self.target_label()}')
        detail=f" · 세그먼트 {state.get('segment_count',0)}" if active else ''
        self.status.setText(f"● {STATUS_TEXT.get(status,status)}{detail}")
