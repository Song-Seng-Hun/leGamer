"""PyQt5 shell. Capture/encoding runs on a separate single I/O owner thread."""
import ctypes as C,os,math,time
from ctypes import wintypes as W
from PyQt5.QtCore import Qt,QObject,QThread,QTimer,pyqtSignal,pyqtSlot,QAbstractNativeEventFilter,QUrl
from PyQt5.QtGui import QDesktopServices,QFontDatabase,QCursor
from PyQt5.QtWidgets import QApplication,QSystemTrayIcon,QWidget
from .state import SessionController,TrayStatus,InputHudState,SubtitleState,overlays_wanted
from .icons import tray_icon,app_icon
from .tray_menu import TrayMenu
from .hud import SubtitleOverlay
from .input_hud import InputOverlay
from .prefs import RecordingPrefs,SystemAudioMode,MicMode,WebcamMode,default_prefs_path
from .preview import compose
from .native import native_allowed,GlobalHotkeys,ReadOnlyInputPreview,SideButtonToggle
from ..core.schema import TextEvent

class IoWorker(QObject):
    changed=pyqtSignal(object);windows=pyqtSignal(object);closed=pyqtSignal()
    def __init__(self,controller):super().__init__();self.controller=controller;self.timer=None
    @pyqtSlot()
    def initialize(self):
        from ..capture.backend import Win32Backend
        try:
            self.controller.backend=Win32Backend();self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(50)
        except Exception as e:self.controller.status=TrayStatus.ERROR;self.controller.error=str(e)
        self.changed.emit(self.controller.snapshot())
    @pyqtSlot()
    def tick(self):self.controller.poll();self.changed.emit(self.controller.snapshot())
    @pyqtSlot(str,object)
    def command(self,name,value):
        try:
            if name=='pick':self.windows.emit([w for w in self.controller.list_windows() if w['pid']!=os.getpid() and w['client_rect'][0]>=2 and w['client_rect'][1]>=2])
            elif name=='select':self.controller.select_target(int(value))
            elif name=='record':self.controller.start()
            elif name=='save':self.controller.stop()
            elif name=='cancel':self.controller.cancel()
            elif name=='quit':
                if self.timer:self.timer.stop()
                self.controller.stop();self.closed.emit();return
        except Exception as e:self.controller.status=TrayStatus.ERROR;self.controller.error=str(e)
        self.changed.emit(self.controller.snapshot())

class HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self,registered,callback):super().__init__();self.registered=registered;self.callback=callback
    def nativeEventFilter(self,event_type,message):
        msg=W.MSG.from_address(int(message))
        if msg.message==0x312 and int(msg.wParam) in self.registered.registered:
            self.callback({1:'record',2:'save',3:'cancel',4:'stop'}[int(msg.wParam)]);return True,0
        return False,0

class TrayApp(QObject):
    command=pyqtSignal(str,object)
    def __init__(self,output_dir,*,demo=False,prefs_path=None):
        super().__init__();self.application=QApplication.instance();self.application.setQuitOnLastWindowClosed(False)
        # The Windows offscreen plugin has no system font database. Register
        # installed fonts so exported verification images include real text.
        if os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal') and not QFontDatabase().families():
            from pathlib import Path
            for name in ('malgun.ttf','consola.ttf'):
                font=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/name
                if font.is_file():QFontDatabase.addApplicationFont(str(font))
        self.application.setWindowIcon(app_icon())
        self.output_dir=output_dir;self.demo=demo;self.controller=None;self.thread=None;self.hotkeys=None;self.preview=None;self.side_button=None;self.closing=False;self.hud_failed=False
        self.inputs=InputHudState();self.subtitle=SubtitleState()
        self.subtitle_hud=SubtitleOverlay(self.subtitle);self.input_hud=InputOverlay(self.inputs);self.overlays=(self.subtitle_hud,self.input_hud)
        for overlay in self.overlays:overlay.protection_failed.connect(self.protection_error)
        self.state=dict(status='idle',target=None,target_pid=None,active=False,error='',drop_count=0,segment_count=0)
        # Demo never writes preferences to disk; normal mode keeps them outside the dataset root.
        self.prefs_path=None if demo else (prefs_path or default_prefs_path());self.prefs_error=''
        demo_prefs=RecordingPrefs(SystemAudioMode.ON,MicMode.TEXT_ONLY,WebcamMode.FACE_RIG_ONLY)  # shows every badge kind
        try:self.prefs=RecordingPrefs.load(self.prefs_path) if self.prefs_path else demo_prefs
        except (OSError,ValueError) as error:self.prefs=RecordingPrefs();self.prefs_error=f'기록 설정 파일을 읽지 못해 기본값 사용: {error}'
        actions={name:(lambda checked=False,n=name:self.action(n)) for name in ('record','save','cancel','pick','stop','folder','power')}
        self.menu=TrayMenu(actions);self.menu.set_prefs(self.prefs)
        self.menu.selected.connect(lambda hwnd:self.action('select',hwnd));self.menu.mode_chosen.connect(self.set_mode)
        # Right click opens the context menu natively; a left click opens the same menu at the cursor.
        self.tray=QSystemTrayIcon(tray_icon('idle'),self);self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(lambda why:self.menu.popup(QCursor.pos()) if why==QSystemTrayIcon.Trigger else None)
        if QSystemTrayIcon.isSystemTrayAvailable():self.tray.show()
        self.preview_timer=QTimer(self);self.preview_timer.timeout.connect(self.preview_tick);self.preview_timer.start(20)
        if demo:
            self.demo_count=0;self.demo_timer=QTimer(self);self.demo_timer.timeout.connect(self.demo_tick);self.demo_timer.start(600)
            self.state.update(status='recording',target=1,target_pid=0,active=True);self.demo_tick()
        else:
            if not native_allowed():raise RuntimeError('normal tray mode needs a Windows desktop; use --demo-hud offscreen')
            from ..capture.backend import Win32Backend
            self.preview=ReadOnlyInputPreview(Win32Backend());self.side_button=SideButtonToggle(self.preview.api)
            self.controller=SessionController(output_dir);self.worker=IoWorker(self.controller);self.thread=QThread(self)
            self.worker.moveToThread(self.thread);self.thread.started.connect(self.worker.initialize)
            self.command.connect(self.worker.command,Qt.QueuedConnection);self.worker.changed.connect(self.apply_state);self.worker.windows.connect(lambda rows:self.menu.set_windows(rows,self.state.get('target')))
            self.worker.closed.connect(self.finish_quit);self.thread.start()
            self.hotkey_window=QWidget()  # hidden, plain WM_HOTKEY target
            self.hotkeys=GlobalHotkeys(int(self.hotkey_window.winId()));self.hotkeys.register()
            self.hotkey_filter=HotkeyFilter(self.hotkeys,self.action);self.application.installNativeEventFilter(self.hotkey_filter)
        self.apply_state(self.state);self.application.aboutToQuit.connect(self.cleanup)
    def set_mode(self,name,value):
        """Preference only: media capture pipelines are not connected yet, so nothing starts recording here."""
        self.prefs.choose(name,value)
        if self.prefs_path:self.prefs.save(self.prefs_path)
        self.menu.set_prefs(self.prefs)
    def action(self,name,value=None):
        if name=='power':
            if self.demo:self.application.quit()
            elif not self.closing:self.closing=True;self.controller.request_emergency();self.command.emit('quit',None)
            return
        if name=='folder':
            if not self.demo:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_dir)))
            return
        if self.demo:
            if name=='pick':self.menu.set_windows([dict(hwnd=1,title='데모 창 · 실제 녹화 없음',pid=0)],self.state['target'])
            elif name=='select':self.state['target']=value
            elif name=='record':self.state.update(status='recording',active=True,emergency=False)
            elif name in ('save','cancel'):self.state.update(status='idle',active=False,emergency=False);self.inputs.clear();self.subtitle.clear()
            elif name=='stop':self.state.update(status='paused_focus',active=True,emergency=True);self.inputs.clear()
            self.apply_state(self.state);return
        if name=='stop':self.controller.request_emergency();return
        self.command.emit(name,value)
    @pyqtSlot(object)
    def apply_state(self,state):
        self.state=dict(state);status=TrayStatus(self.state['status']);self.inputs.status=status
        if status==TrayStatus.ERROR:self.closing=False
        self.menu.set_state(self.state);self.tray.setIcon(tray_icon(status.value))
        tip=f"{'데모 · 녹화 없음' if self.demo else status.value} · 세그먼트 {state.get('segment_count',0)} · 드롭 {state.get('drop_count',0)}"
        if state.get('error'):tip+=' · '+state['error']
        if self.hotkeys and self.hotkeys.errors:tip+=' · 일부 단축키 등록 실패'
        if self.prefs_error:tip+=' · '+self.prefs_error
        self.tray.setToolTip(tip)
        if overlays_wanted(self.state):
            for overlay in self.overlays:
                if not overlay.isVisible() and not self.hud_failed:overlay.show_protected()
        else:
            self.inputs.clear();self.subtitle.clear()
            for overlay in self.overlays:overlay.hide()
    def protection_error(self,message):
        self.hud_failed=True
        for overlay in self.overlays:overlay.hide()
        self.tray.setToolTip('HUD 숨김 · 캡처 제외 미확인: '+message)
    def side_button_tick(self):
        """Mouse side button = 녹화 when no session, 정지하고 저장 while recording or paused."""
        if self.side_button is None or self.closing:return
        if self.side_button.poll(self.prefs.side_button_record.value):self.action('save' if self.state.get('active') else 'record')
    def preview_tick(self):
        self.side_button_tick()
        if self.demo or self.preview is None:return
        if not self.state.get('active') or self.state.get('status')!='recording':self.inputs.clear();return
        try:
            packet=self.preview.poll(self.state['target'],self.state['target_pid']);self.inputs.set_pressed(packet['pressed'],time.monotonic_ns());self.inputs.focused=packet['focused']
            dx,dy=packet['motion']
            if dx or dy:self.inputs.motion(dx,dy,time.monotonic_ns())
        except (OSError,RuntimeError):self.inputs.clear()
    @pyqtSlot(object,object)
    def feed_subtitle(self,event,now_ns):
        if self.subtitle.episode_id not in (None,event.episode_id):self.subtitle.clear()
        self.subtitle.set_active(True,now_ns);self.subtitle.feed(event,now_ns);self.subtitle_hud.update()
    def demo_tick(self):
        if not self.state.get('active') or self.state['status']!='recording':return
        n=self.demo_count;self.demo_count+=1;phase=n%4;now=(n+1)*1_000_000_000
        self.inputs.set_pressed({'W','A','LMB'} if n%2==0 else {'D','Space','F5'},time.monotonic_ns())
        self.inputs.motion(16*math.cos(n),-12*math.sin(n+.5),time.monotonic_ns())
        if phase==0:self.subtitle.clear()
        status=('partial','final','corrected','retracted')[phase]
        text=('데모 · 다음 버튼으로…','데모 · 다음 버튼으로 이동합니다.','데모 · 오른쪽 버튼으로 이동합니다.','')[phase]
        event=TextEvent(f'd{n}','demo',f'u{n//4}',phase+1,'live_stt',status,text,0,now,now,supersedes_text_event_id=f'd{n-1}' if phase else None)
        self.feed_subtitle(event,now);self.apply_state(self.state)
    @pyqtSlot()
    def finish_quit(self):self.thread.quit();self.application.quit()
    def cleanup(self):
        self.preview_timer.stop();self.menu.hide();self.tray.hide()
        for overlay in self.overlays:overlay.timer.stop();overlay.hide()
        if self.hotkeys:self.hotkeys.close();self.application.removeNativeEventFilter(self.hotkey_filter);self.hotkey_window.close()
        if self.thread:self.thread.quit();self.thread.wait(1000)
    def export_preview(self,path,subtitle_text='좋아, 다리 건너서 오른쪽 탑으로 바로 올라가 보자.'):
        """Demo-only composite over a painted game scene: tray menu open, W+D+LMB held, mouse moving up-right."""
        if self.demo:self.demo_timer.stop()
        now=time.monotonic_ns();self.inputs.set_pressed({'W','D','LMB'},now);self.inputs.motion(9,-6,now);self.subtitle.clear()
        if subtitle_text:
            event=TextEvent('preview','demo','u-preview',1,'live_stt','final',subtitle_text,0,1,1)
            self.subtitle.set_active(True,1);self.subtitle.feed(event,1)
        self.application.processEvents()
        image=compose(self.menu,self.subtitle_hud,self.input_hud,status=self.state['status'])
        if not image.save(str(path)):raise OSError('preview save failed')
