"""Plain, system-styled tray menu. It opens only from the tray icon; no custom card or stylesheet."""
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QMenu,QActionGroup
from .prefs import FIELDS,MODES,MODE_TITLES,NOT_CONNECTED,SIDE_BUTTON_TITLE,SIDE_BUTTON_MODES

STATUS_TEXT={'idle':'대기','recording':'녹화 중','paused_focus':'일시정지 · 포커스 밖','executing':'실행 중','error':'오류'}
# Shortcut text mirrors native.GlobalHotkeys (Ctrl+Shift+F9..F12).
COMMANDS={'record':('녹화 / 재개','Ctrl+Shift+F9'),'save':('정지하고 저장','Ctrl+Shift+F10'),
    'cancel':('지금 구간 버리기','Ctrl+Shift+F11'),'stop':('긴급 정지','Ctrl+Shift+F12'),
    'folder':('출력 폴더 열기',''),'power':('종료','')}
TITLE_LIMIT=60

class TrayMenu(QMenu):
    selected=pyqtSignal(object)      # hwnd of the chosen target window
    mode_chosen=pyqtSignal(str,str)  # prefs field, mode value
    def __init__(self,actions):
        """`actions` maps record/save/cancel/stop/folder/power/pick to callables."""
        super().__init__();self.setToolTipsVisible(True);self.actions_by_name=actions;self.items={};self.choice_labels={}
        self.status=self.addAction('');self.status.setEnabled(False)
        for name in ('record','save','cancel'):self.add_command(name)
        self.addSeparator()
        self.windows=self.addMenu('대상 창 선택');self.items['pick']=self.windows.menuAction();self.set_windows(None)
        self.modes=self.addMenu('기록할 항목');self.mode_menus={};self.mode_groups={}
        for field in FIELDS:self.add_choice_menu(self.modes,field,MODE_TITLES[field],MODES[field])
        self.modes.addSeparator();note=self.modes.addAction(NOT_CONNECTED);note.setEnabled(False)
        self.add_choice_menu(self,'side_button_record',SIDE_BUTTON_TITLE,SIDE_BUTTON_MODES)
        self.add_command('stop');self.add_command('folder');self.addSeparator();self.add_command('power')
        self.aboutToShow.connect(self.request_windows);self.set_state(dict(active=False,status='idle'))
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
        for field,group in self.mode_groups.items():
            value=getattr(prefs,field).value
            for action in group.actions():action.setChecked(action.data()==value)
            title,options=self.choice_labels[field];self.mode_menus[field].setTitle(f'{title} · {options[value][0]}')
    def set_windows(self,windows,target=None):
        """`None` means the list has not arrived yet."""
        self.windows.clear()
        if not windows:
            placeholder=self.windows.addAction('창 목록 불러오는 중…' if windows is None else '선택할 창 없음');placeholder.setEnabled(False);return
        group=QActionGroup(self.windows);group.setExclusive(True)
        for row in windows:
            title=row['title'] or '(제목 없음)'
            if len(title)>TITLE_LIMIT:title=title[:TITLE_LIMIT-1]+'…'
            action=self.windows.addAction(f"{title}  ·  {row['pid']}");action.setCheckable(True);action.setChecked(row['hwnd']==target)
            group.addAction(action);action.triggered.connect(lambda checked=False,h=row['hwnd']:self.selected.emit(h))
    def set_state(self,state):
        active=state.get('active',False);status=state.get('status','idle')
        self.items['record'].setEnabled(not active or status=='paused_focus')
        for name in ('save','cancel','stop'):self.items[name].setEnabled(active)
        self.items['pick'].setEnabled(not active)
        detail=f" · 세그먼트 {state.get('segment_count',0)}" if active else ''
        self.status.setText(f"● {STATUS_TEXT.get(status,status)}{detail}")
