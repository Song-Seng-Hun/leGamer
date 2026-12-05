"""Plain, system-styled tray menu. It opens only from the tray icon; no custom card or stylesheet."""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QMenu
from PySide6.QtGui import QActionGroup
from .prefs import FIELDS,MODES,MODE_TITLES,NOT_CONNECTED,SIDE_BUTTON_TITLE,SIDE_BUTTON_MODES,RECORD_KEY_TITLE,VK_PAUSE,record_key_name

STATUS_TEXT={'idle':'대기','recording':'녹화 중','paused_focus':'일시정지','executing':'실행 중','error':'오류'}
# One toggle, same rule as app.toggle_record (record key / side button): 녹화 with no session, 정지 (= save) while a session is open.
TOGGLE_TEXT={False:'녹화',True:'정지'}
# Shortcut text mirrors native.GlobalHotkeys (Ctrl+Shift+F9/F11/F12); the toggle shows the user's record key.
COMMANDS={'record':('재개','Ctrl+Shift+F9'),'cancel':('지금 구간 버리기','Ctrl+Shift+F11'),'stop':('긴급 정지','Ctrl+Shift+F12'),
    'folder':('출력 폴더 열기',''),'power':('종료','')}
MONITOR_LABEL='왼쪽 모니터 전체'
TARGET_TITLE='대상'
TITLE_LIMIT=60

def short(title):
    title=title or '(제목 없음)'
    return title[:TITLE_LIMIT-1]+'…' if len(title)>TITLE_LIMIT else title

class TrayMenu(QMenu):
    selected=Signal(object)      # hwnd of the chosen target window
    mode_chosen=Signal(str,str)  # prefs field, mode value
    game_name_requested=Signal()
    game_name_chosen=Signal(object)
    exe_alias_removed=Signal(str)
    record_key_requested=Signal()
    def __init__(self,actions):
        """`actions` maps toggle/record/cancel/stop/folder/power/pick/monitor to callables."""
        super().__init__();self.setToolTipsVisible(True);self.actions_by_name=actions;self.items={};self.choice_labels={}
        self.titles={};self.key_text='';self.state=dict(active=False,status='idle')
        self.status=self.addAction('');self.status.setEnabled(False)
        self.items['toggle']=self.addAction('');self.items['toggle'].triggered.connect(lambda checked=False:self.actions_by_name['toggle']())
        for name in ('record','cancel'):self.add_command(name)
        self.addSeparator()
        self.windows=self.addMenu(TARGET_TITLE);self.items['pick']=self.windows.menuAction();self.set_windows(None)
        self.game_names=self.addMenu('저장 폴더 · 자동 (exe)');self.game_group=None;self.game_names_key=None;self.game_name_override=None;self.alias_menu=None
        self.modes=self.addMenu('기록할 항목');self.mode_menus={};self.mode_groups={}
        for field in FIELDS:self.add_choice_menu(self.modes,field,MODE_TITLES[field],MODES[field])
        self.modes.addSeparator();note=self.modes.addAction(NOT_CONNECTED);note.setEnabled(False)
        self.add_choice_menu(self,'side_button_record',SIDE_BUTTON_TITLE,SIDE_BUTTON_MODES)
        self.record_key_item=self.addAction(RECORD_KEY_TITLE);self.record_key_item.triggered.connect(lambda checked=False:self.record_key_requested.emit())
        self.add_command('stop');self.add_command('folder');self.addSeparator();self.add_command('power')
        self.set_record_key(VK_PAUSE);self.aboutToShow.connect(self.request_windows);self.set_state(self.state)
    def add_command(self,name):
        text,keys=COMMANDS[name];action=self.addAction(f'{text}\t{keys}' if keys else text)
        action.triggered.connect(lambda checked=False,n=name:self.actions_by_name[n]());self.items[name]=action
    def add_choice_menu(self,parent,field,title,options):
        """Exclusive-check submenu for one prefs field; `options` maps value -> (label, tooltip)."""
        menu=parent.addMenu(title);menu.setToolTipsVisible(True);group=QActionGroup(menu);group.setExclusive(True)
        for value,(label,detail) in options.items():
            action=menu.addAction(label);action.setCheckable(True);action.setData(value);action.setToolTip(detail);group.addAction(action)
        group.triggered.connect(lambda action,f=field:self.mode_chosen.emit(f,action.data()))
        self.mode_menus[field]=menu;self.mode_groups[field]=group;self.choice_labels[field]=(title,options)
    def request_windows(self):
        """Refresh the window list each time the menu opens, while a target may still be chosen."""
        if self.items['pick'].isEnabled():self.actions_by_name['pick']()
    def set_prefs(self,prefs):
        self.set_game_names(prefs,self.game_name_override)
        for field,group in self.mode_groups.items():
            value=getattr(prefs,field).value
            for action in group.actions():action.setChecked(action.data()==value)
            title,options=self.choice_labels[field];self.mode_menus[field].setTitle(f'{title} · {options[value][0]}')
    def set_game_names(self,prefs,override):
        self.game_name_override=override
        key=(prefs.recent_game_names,tuple(sorted(prefs.exe_aliases.items())),override)
        if key==self.game_names_key:return
        self.game_names_key=key;self.game_names.clear();self.alias_menu=None
        if self.game_group is not None:self.game_group.deleteLater()
        group=QActionGroup(self.game_names);group.setExclusive(True);self.game_group=group
        automatic=self.game_names.addAction('자동 (exe 이름)');automatic.setCheckable(True);automatic.setChecked(override is None);automatic.setData(None);group.addAction(automatic)
        automatic.triggered.connect(lambda checked=False:self.game_name_chosen.emit(None))
        manual=self.game_names.addAction('직접 이름 입력…');manual.triggered.connect(lambda checked=False:self.game_name_requested.emit())
        if prefs.recent_game_names:
            self.game_names.addSeparator()
            for name in prefs.recent_game_names:
                action=self.game_names.addAction(name);action.setCheckable(True);action.setChecked(name==override);action.setData(name);group.addAction(action)
                action.triggered.connect(lambda checked=False,n=name:self.game_name_chosen.emit(n))
        if prefs.exe_aliases:
            self.game_names.addSeparator();aliases=QMenu('저장된 exe 별명 지우기',self.game_names);self.alias_menu=aliases;self.game_names.addMenu(aliases)
            for exe,name in sorted(prefs.exe_aliases.items()):
                action=aliases.addAction(f'{exe} → {name}');action.setData(exe);action.triggered.connect(lambda checked=False,k=exe:self.exe_alias_removed.emit(k))
        self.game_names.setTitle('저장 폴더 · '+(f'{override} (수동)' if override else '자동 (exe)'))
    def set_record_key(self,vk,failed=False):
        """Show the record key in its menu line and next to the toggle it drives."""
        name=record_key_name(vk);self.record_key_item.setText(f'{RECORD_KEY_TITLE} · {name}'+(' · 등록 실패(다른 앱이 사용 중)' if failed else ''))
        self.key_text='' if failed else name;self.set_state(self.state)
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
        self.game_names.setEnabled(state.get('auto_game_dir',True))
        self.game_names.setToolTip('폴더 변경은 다음 녹화부터 적용' if state.get('auto_game_dir',True) else '--no-auto-game-dir: 출력 루트에 직접 저장')
        self.items['toggle'].setText(TOGGLE_TEXT[active]+(f'\t{self.key_text}' if self.key_text else ''))
        self.items['record'].setVisible(bool(active and state.get('emergency')))   # 재개 only after an emergency stop
        for name in ('cancel','stop'):self.items[name].setEnabled(active)
        self.items['pick'].setEnabled(not active);self.windows.setTitle(f'{TARGET_TITLE}: {self.target_label()}')
        detail=f" · 세그먼트 {state.get('segment_count',0)}" if active else ''
        self.status.setText(f"● {STATUS_TEXT.get(status,status)}{detail}")
