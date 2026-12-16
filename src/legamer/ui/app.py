"""PySide6 shell. Capture/encoding runs on a separate single I/O owner thread."""
import ctypes as C,os,math,sys,threading,time
from ctypes import wintypes as W
from PySide6.QtCore import Qt,QObject,QThread,QTimer,Signal,Slot,QAbstractNativeEventFilter,QUrl,QMetaObject
from PySide6.QtGui import QDesktopServices,QFontDatabase,QCursor
from PySide6.QtWidgets import QApplication,QDialog,QSystemTrayIcon,QWidget
from .state import SessionController,TrayStatus,InputHudState,SubtitleState,overlays_wanted,recording_folder_name
from .icons import tray_icon,app_icon
from .tray_menu import TrayMenu,WINDOW_FOCUS_WAIT_TEXT
from ..core.frame_stack import FRAME_PERIOD_NS
from ..core.runtime_tuning import runtime_tuning
from .border import CaptureBorder,HoverHold,capture_area,border_label
from .hud import SubtitleOverlay,dodge_toward
from .input_hud import InputOverlay
from .prefs import RecordingPrefs,SystemAudioMode,MicMode,WebcamMode,default_prefs_path,record_key_name
from .key_capture import KeyCaptureDialog
from .preview import compose
from .native import native_allowed,GlobalHotkeys,ReadOnlyInputPreview,SideButtonToggle
from ..core.schema import TextEvent
from ..core.vision_geometry import CANVAS_HW
from ..core.recording_profile import measure,stage

class IoWorker(QObject):
    changed=Signal(object);windows=Signal(object);closed=Signal();target_selected=Signal(str)
    def __init__(self,controller,*,max_long_side=768,game_name=None,exe_aliases=None,capture_target='monitor'):
        super().__init__();self.controller=controller;self.max_long_side=max_long_side;self.timer=None;self.recording_period=None;self.prepared=False;self.initial_game_name=game_name;self.initial_exe_aliases=dict(exe_aliases or {});self.initial_capture_target=capture_target;self.next_monitor_prepare=0.
        self.prewarm_interval_s=runtime_tuning().capture_prewarm_interval_ms/1000
    @Slot()
    def initialize(self):
        from ..capture.backend import Win32Backend
        try:
            from ..capture.monitor import MonitorBackend
            self.controller.set_game_name(self.initial_game_name);self.controller.set_exe_aliases(self.initial_exe_aliases)
            self.controller.backend=Win32Backend(max_long_side=self.max_long_side);self.controller.monitor_backend=MonitorBackend(max_long_side=self.max_long_side)
            if self.max_long_side==max(CANVAS_HW):
                from ..capture.modern import ModernCaptureBackend
                self.controller.backend=ModernCaptureBackend(Win32Backend(frame_size=CANVAS_HW))
                self.controller.monitor_backend=ModernCaptureBackend(MonitorBackend(frame_size=CANVAS_HW),target_kind='monitor')
            from .session import prepare_recording_runtime
            prepare_recording_runtime();self.prepared=True
            if isinstance(self.controller,SessionController):
                from .recording_storage import MIB,pending_capture_usage
                count,size=pending_capture_usage(self.controller.output_dir)
                if count:
                    self.controller.pending_capture_notice=f'시작 시 발견한 미완료 영상 {count}개 · 원본 {size/MIB:.1f} MiB'
            from .monitor_tracking import MonitorTrackingProbe
            self.controller.monitor_tracking_probe=MonitorTrackingProbe()
            if self.initial_capture_target=='active_window':self.controller.select_active_window()
            self.timer=QTimer(self);self.timer.setTimerType(Qt.PreciseTimer);self.timer.timeout.connect(self.tick);self.timer.start(FRAME_PERIOD_NS//1_000_000)
        except Exception as e:self.controller.status=TrayStatus.ERROR;self.controller.error=str(e)
        self.publish_state()
    def recording_timer(self,active):
        """Only the I/O owner enters/exits the shared best-effort WinMM scope."""
        if active and self.recording_period is None:
            from ..runtime.async_pipeline import _timer_period
            self.recording_period=_timer_period();self.recording_period.__enter__()
        elif not active and self.recording_period is not None:
            period=self.recording_period;self.recording_period=None;period.__exit__(None,None,None)
    def publish_state(self):
        state=self.controller.snapshot();state['ready']=self.prepared
        diagnostic=getattr(self.controller,'record_error_snapshot',None)
        if diagnostic is not None:diagnostic(state)
        self.recording_timer(bool(state.get('active')) and state.get('status')!='error' and not state.get('saving'))
        self.changed.emit(state)
    @Slot()
    @stage('io_tick_total')
    def tick(self):
        with measure('controller_poll'):
            try:self.controller.poll()
            except Exception as error:self.controller.status=TrayStatus.ERROR;self.controller.error=str(error)
        with measure('publish_state'):self.publish_state()
        now=time.monotonic()
        if (self.prepared and isinstance(self.controller,SessionController)
                and self.controller.status==TrayStatus.IDLE and self.controller.session is None
                and not self.controller.stop_requested.is_set() and now>=self.next_monitor_prepare):
            controller=self.controller
            if controller.uses_monitor_video():
                backend=controller.monitor_backend
                if hasattr(backend,'prepare_idle_monitor') and not (os.environ.get('LEGAMER_CAPTURE_PROFILE')=='1'
                        and os.environ.get('LEGAMER_PROFILE_COLD_DXGI')=='1'):
                    self.next_monitor_prepare=now+self.prewarm_interval_s
                    backend.prepare_idle_monitor()
            elif controller.target_kind=='active_window' and hasattr(controller.backend,'prepare_idle_window'):
                self.next_monitor_prepare=now+self.prewarm_interval_s
                candidate=controller._follow_foreground()
                controller.backend.prepare_idle_window(candidate.state if candidate is not None else None)

    @Slot(str,object)
    def command(self,name,value):
        cancel_profile=None
        if name=='cancel' and type(value) is int:
            cancel_received=time.perf_counter_ns()
            cancel_profile=getattr(self.controller.session,'performance',None)
        try:
            if name=='display_changed':
                invalidate=getattr(self.controller.monitor_backend,'invalidate_idle_monitor',None)
                if invalidate is not None:invalidate()
                invalidate_window=getattr(getattr(self.controller,'backend',None),'invalidate_idle_window',None)
                if invalidate_window is not None:invalidate_window()
                self.next_monitor_prepare=time.monotonic()+.75
            elif name=='pick':self.windows.emit([w for w in self.controller.list_windows() if w['pid']!=os.getpid() and w['client_rect'][0]>=2 and w['client_rect'][1]>=2])
            elif name=='select':self.controller.select_target(int(value));self.target_selected.emit('active_window')
            elif name=='monitor':self.controller.select_monitor();self.target_selected.emit('monitor')
            elif name=='active_window':self.controller.select_active_window();self.target_selected.emit('active_window')
            elif name=='record_audio':self.controller.set_record_audio(value)
            elif name=='record_game_audio':self.controller.set_record_game_audio(value)
            elif name=='set_game_name':self.controller.set_game_name(value)
            elif name=='set_exe_aliases':self.controller.set_exe_aliases(value)
            elif name=='record':
                previous=getattr(self.controller,'session',None)
                self.recording_timer(True)
                self.controller.start()
                if previous is None and getattr(self.controller,'session',None) is not None and self.controller.status==TrayStatus.RECORDING:
                    if self.timer is not None:self.timer.start(50)
                    self.tick()
                    return
            elif name in ('save','cancel'):
                self.controller.request_finalize();self.publish_state()
                if name=='save':self.controller.stop()
                else:self.controller.cancel()
            elif name=='mark_good':self.controller.mark_feedback(1.,event_tag='good_play')
            elif name=='mark_mistake':self.controller.mark_feedback(-1.,event_tag='mistake')
            elif name=='quit':
                if self.shutdown():self.closed.emit();return
            if name in ('select','monitor'):
                invalidate_window=getattr(getattr(self.controller,'backend',None),'invalidate_idle_window',None)
                if invalidate_window is not None:invalidate_window()
        except Exception as e:self.controller.status=TrayStatus.ERROR;self.controller.error=str(e)
        self.publish_state()
        if cancel_profile is not None:
            ended=time.perf_counter_ns()
            label='cancel_request_to_error' if self.controller.status==TrayStatus.ERROR else 'cancel_request_to_complete'
            cancel_profile.add(label,(ended-value)/1e9)
            cancel_profile.add('cancel_request_to_worker',(cancel_received-value)/1e9)
            cancel_profile.add('cancel_worker_to_complete',(ended-cancel_received)/1e9)
            cancel_profile.save(drop_count=cancel_profile.last_drop_count)

    @Slot()
    def shutdown(self):
        """Finish capture and drain queued audio saves before the GUI stops the I/O owner."""
        if self.timer:self.timer.stop()
        try:self.controller.stop()
        except Exception as error:self.controller.status=TrayStatus.ERROR;self.controller.error=str(error);return False
        finally:
            try:
                self.controller.wait_audio_finalizers()
                self.publish_state()
            finally:
                probe=getattr(self.controller,'monitor_tracking_probe',None)
                if probe is not None:probe.close()
                self.recording_timer(False)
        return True

class HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self,registered,callback,display_changed=None):super().__init__();self.registered=registered;self.callback=callback;self.display_changed=display_changed
    def nativeEventFilter(self,event_type,message):
        msg=W.MSG.from_address(int(message))
        if msg.message==0x007e and self.display_changed is not None:  # WM_DISPLAYCHANGE
            self.display_changed()
        if msg.message==0x312 and int(msg.wParam) in self.registered.registered:
            self.callback({1:'record',2:'save',3:'cancel',4:'stop',5:'toggle',6:'mark_good',7:'mark_mistake'}[int(msg.wParam)]);return True,0
        return False,0

class TrayApp(QObject):
    command=Signal(str,object);ffmpeg_found=Signal(bool,str)
    phone_toggle=Signal()   # emitted from phone-remote handler threads; queued onto the GUI thread's toggle_record
    def __init__(self,output_dir,*,demo=False,prefs_path=None,max_long_side=max(CANVAS_HW),auto_game_dir=True,auto_game_delay_s=None,good_hotkey='Ctrl+Alt+F9',mistake_hotkey='Ctrl+Alt+F10',feedback_bridge=None,feedback_bridge_port=None,record_audio=False,audio_source_factory=None,capture_input=True,observer_factory=None,game_name=None,action_format='action-v1',motion=None,live_subtitles=True,live_subtitle_model=None):
        super().__init__();self.application=QApplication.instance();self.application.setQuitOnLastWindowClosed(False)
        # The Windows offscreen plugin has no system font database. Register
        # installed fonts so exported verification images include real text.
        if os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal') and not QFontDatabase.families():
            from pathlib import Path
            for name in ('malgun.ttf','consola.ttf'):
                font=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/name
                if font.is_file():QFontDatabase.addApplicationFont(str(font))
        self.application.setWindowIcon(app_icon())
        self.output_dir=output_dir;self.demo=demo;self.controller=None;self.thread=None;self.hotkeys=None;self.preview=None;self.side_button=None;self.capture=None;self.closing=False;self._saving=False;self.hud_failed=False;self.io_shutdown_complete=False
        self.feedback_bridge=feedback_bridge;self.cli_record_audio=bool(record_audio);self.game_name_dialog=None;self.capture_input=bool(capture_input)
        self.settings=None;self.ffmpeg_status=None;self.ffmpeg_probe=None;self.ffmpeg_found.connect(self.ffmpeg_done);self.action_format=action_format;self.motion=motion;self.max_long_side=max_long_side
        self.phone=None;self.phone_error='';self.phone_host='0.0.0.0';self.phone_toggle.connect(self.toggle_record,Qt.QueuedConnection)
        self.feedback_keys=tuple(row for row in ((6,'좋은 플레이 표시',good_hotkey,'피드백 +1'),(7,'실수 표시',mistake_hotkey,'피드백 -1')) if row[2])  # GlobalHotkeys ids
        from ..dataset.mixed import sanitize_game_name
        self.game_name_override=sanitize_game_name(game_name) if game_name and game_name.strip() else None
        from .native import parse_feedback_hotkey
        parse_feedback_hotkey(good_hotkey);parse_feedback_hotkey(mistake_hotkey)
        self.inputs=InputHudState();self.subtitle=SubtitleState()
        self.subtitle_hud=SubtitleOverlay(self.subtitle);self.input_hud=InputOverlay(self.inputs);self.overlays=(self.subtitle_hud,self.input_hud)
        from .mic_hud import MicOverlay
        from .score_hud import ScoreOverlay
        self.mic_hud=MicOverlay();self.score_hud=ScoreOverlay();self.overlays=(*self.overlays,self.mic_hud,self.score_hud)
        for overlay in self.overlays:overlay.protection_failed.connect(self.protection_error)
        self.border=CaptureBorder();self.border.protection_failed.connect(self.border_protection_error);self.border_error='';self.hover=HoverHold()
        self.dodge={overlay:1. for overlay in self.overlays}   # recording hover-dodge opacity per overlay window
        self.state=dict(ready=bool(demo),saving=False,status='idle',target=None,target_pid=None,target_kind='monitor',capture=None,active=False,error='',drop_count=0,segment_count=0)
        # Demo never writes preferences to disk; normal mode keeps them outside the dataset root.
        self.prefs_path=None if demo else (prefs_path or default_prefs_path());self.prefs_error=''
        demo_prefs=RecordingPrefs(SystemAudioMode.ON,MicMode.TEXT_ONLY,WebcamMode.FACE_RIG_ONLY)  # shows every badge kind
        default_target='active_window' if action_format=='action-v2' else 'monitor'
        try:self.prefs=RecordingPrefs.load(self.prefs_path,default_capture_target=default_target) if self.prefs_path else demo_prefs
        except (OSError,ValueError) as error:self.prefs=RecordingPrefs(capture_target=default_target);self.prefs_error=f'기록 설정 파일을 읽지 못해 기본값 사용: {error}'
        if self.game_name_override:
            self.prefs.remember_game_name(self.game_name_override);self.save_prefs()
        self.state['target_kind']=self.prefs.capture_target if action_format=='action-v2' else 'monitor';self.state['tracking_mode']=self.prefs.capture_target
        actions={name:(lambda checked=False,n=name:self.action(n)) for name in ('record','pick','monitor','active_window','folder','power')}
        self.menu=TrayMenu({**actions,'toggle':self.toggle_record,'settings':self.open_settings},window_capture=action_format=='action-v2')
        self.menu.selected.connect(lambda hwnd:self.action('select',hwnd));self.menu.aboutToShow.connect(self.refresh_menu_qr)
        # Left click toggles recording/save; right click opens the native context menu.
        self.tray=QSystemTrayIcon(tray_icon('idle'),self);self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(lambda why:self.toggle_record() if why==QSystemTrayIcon.Trigger else None)
        if QSystemTrayIcon.isSystemTrayAvailable():self.tray.show()
        self.icon_rect=self.tray.geometry;self.cursor_pos=QCursor.pos   # hover sources for the capture-area border (tests swap these)
        self.preview_timer=QTimer(self);self.preview_timer.timeout.connect(self.preview_tick);self.preview_timer.start(runtime_tuning().preview_poll_ms)
        if demo:
            self.demo_count=0;self.demo_timer=QTimer(self);self.demo_timer.timeout.connect(self.demo_tick);self.demo_timer.start(600)
            self.state.update(status='recording',target=1,target_pid=0,active=True);self.demo_tick()
        else:
            if not native_allowed():raise RuntimeError('normal tray mode needs a Windows desktop; use --demo-hud offscreen')
            from ..capture.backend import Win32Backend
            from ..capture.monitor import MonitorBackend
            self.preview=ReadOnlyInputPreview(Win32Backend());self.side_button=SideButtonToggle(self.preview.api)
            self.monitor_preview=ReadOnlyInputPreview(MonitorBackend(),self.preview.api)
            port = self.prefs.effective_feedback_bridge_port(feedback_bridge_port)
            if self.feedback_bridge is None and port is not None:
                from ..runtime.feedback_bridge import ANTI_CHEAT_NOTICE, LoopbackFeedbackBridge
                print(ANTI_CHEAT_NOTICE, file=sys.stderr)
                try:
                    self.feedback_bridge = LoopbackFeedbackBridge(port=port)
                except OSError as error:
                    self.prefs_error = f'피드백 브리지 시작 실패: {error}'
            self.controller=SessionController(output_dir,auto_game_dir=auto_game_dir,auto_game_delay_s=auto_game_delay_s,feedback_bridge=self.feedback_bridge,record_audio=self.cli_record_audio or self.prefs.mic!=MicMode.OFF,audio_source_factory=audio_source_factory,capture_input=capture_input,observer_factory=observer_factory,action_format=action_format,record_game_audio=self.prefs.system_audio==SystemAudioMode.ON,motion=motion,sound_player=self.play_cue,live_subtitles=live_subtitles,live_subtitle_model=live_subtitle_model);self.worker=IoWorker(self.controller,max_long_side=max_long_side,game_name=self.game_name_override,exe_aliases=self.prefs.exe_aliases,capture_target=self.prefs.capture_target);self.thread=QThread(self)
            self.worker.moveToThread(self.thread);self.thread.started.connect(self.worker.initialize);self.worker.target_selected.connect(self.capture_target_selected)
            self.command.connect(self.worker.command,Qt.QueuedConnection);self.worker.changed.connect(self.apply_state);self.worker.windows.connect(lambda rows:self.menu.set_windows(rows,self.state.get('target')))
            self.worker.closed.connect(self.finish_quit);self.thread.start()
            self.hotkey_window=QWidget()  # hidden, plain WM_HOTKEY target
            self.hotkeys=GlobalHotkeys(int(self.hotkey_window.winId()),record_vk=self.prefs.record_key,good_hotkey=good_hotkey,mistake_hotkey=mistake_hotkey);self.hotkeys.register()
            self.hotkey_filter=HotkeyFilter(self.hotkeys,self.hotkey_command,self.display_changed);self.application.installNativeEventFilter(self.hotkey_filter)
            for screen in self.application.screens():self.watch_display(screen)
            self.application.screenAdded.connect(self.watch_display)
            self.application.screenRemoved.connect(self.display_changed)
        self.menu.set_record_key(self.prefs.record_key,self.record_key_failed())
        self.sync_phone_remote();self.apply_state(self.state);self.application.aboutToQuit.connect(self.cleanup)
    def watch_display(self,screen):
        screen.geometryChanged.connect(self.display_changed)
        screen.refreshRateChanged.connect(self.display_changed)
        self.display_changed()
    def display_changed(self,*_):
        self.command.emit('display_changed',None)
    def set_game_name(self,name,*,remember_exe=False,exe_key=None):
        from ..dataset.mixed import sanitize_game_name
        value=sanitize_game_name(name) if name is not None and name.strip() else None
        key=exe_key or self.state.get('active_exe_key')
        if remember_exe and (not key or not value):raise ValueError('explicit known exe and game name required')
        self.game_name_override=value
        if value:self.prefs.remember_game_name(value)
        if remember_exe:self.prefs.set_exe_alias(key,value)
        self.save_prefs()
        if self.controller is not None:
            self.command.emit('set_game_name',value)
            if remember_exe:self.command.emit('set_exe_aliases',dict(self.prefs.exe_aliases))
        self.apply_state(self.state)
    def remove_exe_alias(self,exe_key):
        self.prefs.remove_exe_alias(exe_key);self.save_prefs()
        if self.controller is not None:self.command.emit('set_exe_aliases',dict(self.prefs.exe_aliases))
        self.apply_state(self.state)
    def open_settings(self):
        """One settings window, shown without blocking; a second open brings it to the front. ffmpeg is probed once per run, off the GUI thread."""
        from .settings_dialog import SettingsDialog
        if self.settings is None:
            dialog=SettingsDialog();self.settings=dialog
            dialog.mode_chosen.connect(self.set_mode);dialog.record_key_requested.connect(self.ask_record_key)
            dialog.game_name_requested.connect(self.ask_game_name);dialog.game_name_chosen.connect(self.set_game_name)
            dialog.exe_alias_removed.connect(self.remove_exe_alias);dialog.folder_requested.connect(lambda:self.action('folder'))
            dialog.phone_remote_chosen.connect(self.set_phone_remote);dialog.phone_token_requested.connect(self.rotate_phone_token)
            dialog.sound_cues_chosen.connect(self.set_sound_cues)
            dialog.feedback_port_chosen.connect(self.set_feedback_bridge_port)
        if self.phone is not None:self.phone.refresh_ip()   # the PC may have changed networks since the server started
        if self.ffmpeg_probe is None:   # ffmpeg -version/-encoders can take seconds; never block hotkeys on it
            self.ffmpeg_probe=threading.Thread(target=lambda:self.ffmpeg_found.emit(*self.find_ffmpeg()),name='ffmpeg-probe',daemon=True);self.ffmpeg_probe.start()
        self.refresh_settings()
        self.settings.show();self.settings.raise_();self.settings.activateWindow()
    def find_ffmpeg(self):
        """(ok, path or reason). The refusal text is shown in the window, so it is caught here at the UI edge."""
        from ..dataset.video import ffmpeg_path
        try:return True,ffmpeg_path()
        except RuntimeError as error:return False,str(error)
    @Slot(bool,str)
    def ffmpeg_done(self,ok,text):self.ffmpeg_status=(ok,text);self.refresh_settings()
    def settings_info(self):
        from .settings_dialog import SettingsInfo
        ok,ffmpeg=self.ffmpeg_status or (None,'확인 중…')
        motion='' if self.motion is None else f'{self.motion.motion_profile} · ±{self.motion.axis_range[0]:g} {self.motion.motion_unit}'
        return SettingsInfo(prefs_path=str(self.prefs_path) if self.prefs_path else None,prefs_error=self.prefs_error,output_dir=str(self.output_dir),
            ffmpeg=ffmpeg,ffmpeg_ok=ok,ffmpeg_from_env='LEGAMER_FFMPEG' in os.environ,action_format=self.action_format,
            capture=f'긴 변 {self.max_long_side} px' if self.max_long_side else '원본 크기',motion=motion,record_key_failed=self.record_key_failed(),
            cli_record_audio=self.cli_record_audio,auto_game_dir=self.state.get('auto_game_dir',True),game_name_override=self.game_name_override,feedback_keys=self.feedback_keys,
            failed_hotkeys=frozenset(self.hotkeys.errors if self.hotkeys else ()),
            phone_allowed=not self.demo,phone_url=self.phone.url() if self.phone is not None else '',phone_error=self.phone_error)
    def refresh_settings(self):
        if self.settings is not None:self.settings.refresh(self.prefs,self.settings_info())
    def ask_game_name(self):
        if self.game_name_dialog is not None:self.game_name_dialog.activateWindow();return
        from .game_name import GameNameDialog
        dialog=GameNameDialog(self.game_name_override,exe_key=self.state.get('active_exe_key'),parent=self.settings);self.game_name_dialog=dialog
        dialog.finished.connect(self.game_name_done);dialog.show()
    def game_name_done(self,result):
        dialog=self.game_name_dialog;self.game_name_dialog=None
        if result==QDialog.Accepted:self.set_game_name(dialog.name_edit.text(),remember_exe=dialog.remember_exe.isChecked(),exe_key=dialog.exe_key)
        dialog.deleteLater()
    def set_mode(self,name,value):
        """Mic applies on the next recording start through the owning I/O worker."""
        self.prefs.choose(name,value);self.save_prefs()
        if name=='mic' and self.controller is not None:self.command.emit('record_audio',self.cli_record_audio or self.prefs.mic!=MicMode.OFF)
        if name=='system_audio' and self.controller is not None:self.command.emit('record_game_audio',self.prefs.system_audio==SystemAudioMode.ON)
        self.apply_state(self.state)
    def save_prefs(self):
        """A failed save keeps the in-memory choice and shows in the tooltip; the next good save clears it."""
        if not self.prefs_path:return
        try:self.prefs.save(self.prefs_path);self.prefs_error=''
        except OSError as error:self.prefs_error=f'기록 설정 저장 실패: {error}'
    def sync_phone_remote(self):
        """Run the LAN phone remote exactly when prefs say so, never in --demo-hud. A bind failure is shown, not raised."""
        if not self.prefs.phone_remote or self.demo:
            if self.phone is not None:self.phone.stop();self.phone=None
            self.phone_error='';return
        if not self.prefs.phone_remote_token:self.prefs.rotate_phone_token();self.save_prefs()
        if self.phone is not None:self.phone.set_token(self.prefs.phone_remote_token);return
        from .phone_remote import PhoneRemote
        phone=PhoneRemote(self.prefs.phone_remote_token,self.phone_toggle.emit,host=self.phone_host,port=self.prefs.phone_remote_port)
        try:phone.start()
        except OSError as error:self.phone_error=f'폰 리모컨을 켜지 못했어요 (포트 {self.prefs.phone_remote_port}): {error}';return
        self.phone=phone;self.phone_error='';phone.set_status(self.state)
    def play_cue(self,name):
        """SessionController's sound player, called on the I/O thread; reads the switch at call time so a settings change applies at once."""
        from .sound_cues import play
        return play(name,enabled=self.prefs.sound_cues,demo=self.demo)
    def set_feedback_bridge_port(self,port):
        self.prefs.set_feedback_bridge_port(port)
        self.save_prefs()
        self.refresh_settings()

    def set_sound_cues(self,on):
        self.prefs.set_sound_cues(on);self.save_prefs();self.apply_state(self.state)
    def refresh_menu_qr(self):
        """The PC may have changed networks since the server started; the menu QR follows, like the settings window."""
        if self.phone is not None:self.phone.refresh_ip();self.menu.set_phone_url(self.phone.url())
    def set_phone_remote(self,on):
        self.prefs.set_phone_remote(on);self.save_prefs();self.sync_phone_remote();self.apply_state(self.state)
    def rotate_phone_token(self):
        """Old QR codes and home-screen icons stop working at once."""
        self.prefs.rotate_phone_token();self.save_prefs();self.sync_phone_remote();self.apply_state(self.state)
    def record_key_failed(self):return bool(self.hotkeys and self.hotkeys.record_key_failed)
    def ask_record_key(self):
        """Open the capture prompt. The key is released meanwhile, or Windows would deliver it to the hotkey instead."""
        if self.capture is not None:self.capture.activateWindow();return
        if self.hotkeys:self.hotkeys.release_record_key()
        self.capture=KeyCaptureDialog();self.capture.finished.connect(self.capture_done);self.capture.show();self.capture.activateWindow()
    def capture_done(self,result):
        dialog=self.capture;self.capture=None;dialog.deleteLater()
        self.set_record_key(dialog.vk if result==QDialog.Accepted else self.prefs.record_key)
    def set_record_key(self,vk):
        """(Re)register the key, then save it; a key owned by another app or a failed save shows in the menu line or tooltip."""
        self.prefs.set_record_key(vk)
        if self.hotkeys:self.hotkeys.set_record_key(vk)
        self.save_prefs()
        self.menu.set_record_key(vk,self.record_key_failed());self.apply_state(self.state)
    def toggle_record(self):
        """Left tray click, menu, side button and record key: record without a session, save while recording/paused,
        and act as the kill switch (emergency stop) while the AI is executing."""
        if self.closing or self._saving:return
        if self.state.get('status')=='executing':self.action('stop')
        else:self.action('save' if self.state.get('active') else 'record')
    def hotkey_command(self,name):
        if name=='toggle':self.toggle_record()
        else:self.action(name)
    def action(self,name,value=None):
        if name=='cancel':value=time.perf_counter_ns()
        if self._saving and name in ('record','save','cancel','pick','monitor','active_window','select'):return
        if name=='record' and not self.state.get('ready',True):return
        if name=='power':
            if self.demo:self.application.quit()
            elif not self.closing:self.closing=True;self.controller.request_emergency();self.command.emit('quit',None)
            return
        if name=='folder':
            if not self.demo:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_dir)))
            return
        if name in ('monitor','active_window','select') and self.state.get('active'):return
        if self.demo:
            if name=='pick':self.menu.set_windows([dict(hwnd=1,title='데모 창 · 실제 녹화 없음',pid=0)],self.state['target'])
            elif name=='select':self.state.update(target=value,target_kind='window' if self.action_format=='action-v2' else 'monitor',tracking_mode='window',tracking_target=value,tracked_target_label=None)
            elif name=='monitor':self.state.update(target=None,target_kind='monitor',tracking_mode='monitor',tracking_target=None,tracked_target_label=None)
            elif name=='active_window':self.state.update(target=None,target_kind='active_window' if self.action_format=='action-v2' else 'monitor',tracking_mode='active_window',tracking_target=None,tracked_target_label=None if self.action_format=='action-v2' else '추적 창 없음')
            elif name=='record':self.state.update(status='recording',active=True,emergency=False)
            elif name in ('save','cancel'):self.state.update(status='idle',active=False,emergency=False);self.inputs.clear();self.subtitle.clear()
            elif name=='stop':self.state.update(status='paused_focus',active=True,emergency=True);self.inputs.clear()
            if name in ('monitor','active_window','select'):self.capture_target_selected('active_window' if name in ('active_window','select') else 'monitor')
            self.apply_state(self.state);return
        if name=='stop':self.controller.request_emergency();return
        if name in ('save','cancel'):
            self.controller.request_finalize();self._saving=True
            self.apply_state(dict(self.state,saving=True))
        self.command.emit(name,value)
    @Slot(str)
    def capture_target_selected(self,target):
        """Persist only an accepted I/O-owner target selection (or successful demo selection)."""
        self.prefs.set_capture_target(target);self.save_prefs()
    @Slot(object)
    def apply_state(self,state):
        state=dict(state)
        if state.get('saving'):self._saving=True
        elif state.get('status') in ('idle','error') and (self.controller is None or not self.controller.stop_requested.is_set()):self._saving=False
        state['saving']=self._saving
        self.state=state;status=TrayStatus(state['status']);self.inputs.status=status
        if status==TrayStatus.ERROR:self.closing=False
        self.menu.phone_url=self.phone.url() if self.phone is not None else ''
        self.menu.set_state(self.state);self.tray.setIcon(tray_icon('idle' if self._saving else status.value))
        status_text=WINDOW_FOCUS_WAIT_TEXT if state.get('waiting_for_window_focus') else status.value
        tip=f"{'데모 · 녹화 없음' if self.demo else status_text} · 세그먼트 {state.get('segment_count',0)} · 드롭 {state.get('drop_count',0)}"
        if state.get('tracked_target_label'):tip=state['tracked_target_label']+' · '+tip
        if state.get('audio_finalize_notice') and status!=TrayStatus.ERROR:tip=state['audio_finalize_notice']+'\n'+tip
        if state.get('pending_audio_jobs'):tip+=f" · 오디오 저장 중 ({state['pending_audio_jobs']}건)"
        if state.get('error'):tip+=' · '+state['error']
        if state.get('notice') and state['notice']!=state.get('audio_finalize_notice'):tip+=' · '+state['notice']
        if not self.demo:tip+=' · 입력 캡처 켜짐' if state.get('input_recording') else ' · 입력 캡처 꺼짐'
        if state.get('audio_recording'):tip+=' · 마이크 녹음 중'
        if self.cli_record_audio and self.prefs.mic==MicMode.OFF:tip+=' · --record-audio 우선 적용'
        if state.get('active') and bool(state.get('audio_recording'))!=bool(state.get('record_audio_next')):tip+=' · 마이크 변경은 다음 녹화부터'
        if self.hotkeys and [key for key in self.hotkeys.errors if key!=self.hotkeys.RECORD_ID]:tip+=' · 일부 단축키 등록 실패'
        if self.record_key_failed():tip+=f' · 녹화 키({record_key_name(self.prefs.record_key)}) 등록 실패: 다른 앱이 사용 중'
        if not state.get('auto_game_dir',True):tip+=' · 폴더: 출력 루트 (고정)'
        else:
            desired=self.game_name_override
            folder=state.get('active_game_name') if state.get('active') else None
            tip+=' · 폴더: '+(folder or desired or '자동 (exe)')+(' (수동)' if desired and (not folder or folder==desired) else '')
            pid=state.get('tracking_pid') if state.get('target_kind','monitor')=='monitor' else state.get('target_pid')
            next_name=recording_folder_name(desired,self.prefs.exe_aliases,state.get('active_exe_key'),pid=pid)
            if state.get('active') and folder and folder!=next_name:tip+=f' · 다음: {next_name} · 폴더 변경은 다음 녹화부터'
        if self.prefs_error:tip+=' · '+self.prefs_error
        if self.phone is not None:self.phone.set_status(self.state);tip+=' · 폰 리모컨 켜짐'
        if self.phone_error:tip+=' · '+self.phone_error
        if self.border_error:tip+=' · 캡처 영역 테두리 숨김 · 캡처 제외 미확인: '+self.border_error
        if state.get('capture_fallback'):tip+=' · GDI 대체: '+state['capture_fallback']
        if state.get('black_frame_active') and not self._saving:
            tip+=' · 검은 화면 감지: 캡처 경로를 확인하세요'
            if not getattr(self,'black_warned',False):self.tray.showMessage('leGamer','검은 화면이 계속됩니다. 전체 화면에서는 테두리가 안 보일 수 있어요.',QSystemTrayIcon.Warning,5000);QApplication.beep()
        self.black_warned=bool(state.get('black_frame_active'))
        storage_level=state.get('storage_level','')
        if state.get('pending_capture_notice'):
            tip=state['pending_capture_notice']+'\n'+tip
        if state.get('storage_notice'):
            tip=state['storage_notice']+'\n'+tip
            if storage_level!=getattr(self,'storage_notice_level',''):
                self.tray.showMessage('leGamer',state['storage_notice'],QSystemTrayIcon.Warning,5000)
        self.storage_notice_level=storage_level
        if self._saving:tip='저장 중… · '+tip;self.border.hide()
        self.tray.setToolTip(tip)
        if overlays_wanted(self.state):
            for overlay in self.overlays:
                wanted=(overlay is not self.input_hud or state.get('input_recording',self.demo and self.capture_input)) and (overlay is not self.mic_hud or state.get('audio_recording',False) or bool(state.get('mic_error'))) and (overlay is not self.score_hud or bool(state.get('score_hud')))
                if overlay is self.mic_hud:self.mic_hud.reading=state.get('mic_meter') or {};self.mic_hud.update()
                if overlay is self.score_hud:self.score_hud.reading=state.get('score_hud')
                if not wanted:overlay.hide()
                elif not overlay.isVisible() and not self.hud_failed:overlay.show_protected()
        else:
            self.inputs.clear();self.subtitle.clear();self.score_hud.reading=None
            for overlay in self.overlays:overlay.hide()
        self.refresh_settings()
    def protection_error(self,message):
        self.hud_failed=True
        for overlay in self.overlays:overlay.hide()
        self.tray.setToolTip('HUD 숨김 · 캡처 제외 미확인: '+message)
    def border_protection_error(self,message):
        """The border alone is withdrawn; the game overlays keep their own protection result."""
        self.border_error=message;self.border.hide();self.apply_state(self.state)
    def current_area(self):
        if self.demo:   # no native backends: the leftmost Qt screen stands in for the monitor target
            screens=QApplication.screens()
            if not screens:return None
            rect=min((s.geometry() for s in screens),key=lambda r:(r.x(),r.y()));return (rect.x(),rect.y(),rect.width(),rect.height())
        return capture_area(self.state,self.preview.backend,self.monitor_preview.backend)
    def border_tick(self):
        """Active recording/execution keeps the frame on; otherwise hover/menu hold or black warning. Protection failure hides it."""
        if self._saving:self.border.hide();return
        storage_warning=bool(self.state.get('active') and self.state.get('storage_backpressure'))
        warning=bool(self.state.get('black_frame_active')) or storage_warning
        label=border_label(self.state,self.menu.titles)
        detail=''
        if self.state.get('recording_monitor_area') is not None and self.state.get('active'):
            folder=self.state.get('active_game_name') or '출력 루트'
            label=f'영상: 이 모니터 전체 · 저장: {folder}'
            pid=self.state.get('tracking_pid')
            window=self.state.get('tracked_window_title') or self.state.get('tracking_process_name')
            detail=f'추적 창: {window or f"PID {pid}"}' if pid else '추적 창: 없음'
        if storage_warning and not self.state.get('black_frame_active'):
            label='저장 지연 · 녹화 일시정지'
        self.border.warning=warning;self.border.set_label(label,detail);self.border.update()
        active=bool(self.state.get('active')) and self.state.get('status') in ('recording','executing')
        if (not (warning or active) and not self.hover.wanted(time.monotonic_ns(),self.icon_rect(),self.cursor_pos(),self.menu.isVisible())) or self.border_error:
            if self.border.isVisible():self.border.hide()
            return
        try:area=self.current_area()
        except (OSError,ValueError):area=None
        if area is None:self.border.hide();return
        if area!=self.border.area:self.border.set_area(area)
        if not self.border.isVisible():self.border.show_protected()
    def dodge_tick(self):
        """Recording only: overlays and the border badge fade to a faint trace near the cursor so the game HUD under them stays readable.
        AI execution (and idle) eases them back to full so the AI's thoughts stay clear. The frame itself never fades.
        The overlays are click-through, so the cursor is polled here rather than read from mouse events."""
        enabled=overlays_wanted(self.state);cursor=self.cursor_pos()
        for overlay in self.overlays:
            value=dodge_toward(self.dodge[overlay],overlay.geometry() if overlay.isVisible() else None,cursor,enabled)
            if value!=self.dodge[overlay]:self.dodge[overlay]=value;overlay.setWindowOpacity(value)
        badge=self.border.badge_rect() if self.border.isVisible() else None
        opacity=dodge_toward(self.border.badge_opacity,badge.translated(self.border.geometry().topLeft()) if badge else None,cursor,enabled)
        self.border.set_badge_opacity(max(.75,opacity) if self.border.detail else opacity)
    def side_button_tick(self):
        if self.side_button is None:return
        if self.side_button.poll(self.prefs.side_button_record.value):self.toggle_record()
    def preview_tick(self):
        self.side_button_tick();self.border_tick();self.dodge_tick();self.subtitle_preview_tick()
        if self.demo or self.preview is None:return
        if self._saving or not self.capture_input or not self.state.get('active') or self.state.get('status')!='recording' or not self.state.get('capture'):self.inputs.clear();return
        try:
            preview=self.monitor_preview if self.state.get('target_kind')=='monitor' else self.preview
            packet=preview.poll(*self.state['capture']);self.inputs.set_pressed(packet['pressed'],time.monotonic_ns());self.inputs.focused=packet['focused']
            dx,dy=packet['motion']
            if dx or dy:self.inputs.motion(dx,dy,time.monotonic_ns())
        except (OSError,RuntimeError):self.inputs.clear()
    def subtitle_preview_tick(self):
        if self.demo:return
        sidecar=self.controller.audio_sidecar if self.controller is not None else None
        preview=getattr(sidecar,'live_preview',None)
        if preview is not None and overlays_wanted(self.state) and self.state.get('status')=='recording':
            self.subtitle.show_preview(preview.poll());self.subtitle_hud.update()
        elif self.state.get('status')!='executing':self.subtitle.clear()
    @Slot(object,object)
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
    @Slot()
    def finish_quit(self):self.io_shutdown_complete=True;self.thread.quit();self.application.quit()
    def cleanup(self):
        if self.game_name_dialog is not None:self.game_name_dialog.reject()
        if self.settings is not None:self.settings.close();self.settings.deleteLater();self.settings=None   # top-level: close() alone leaves it alive
        if self.phone is not None:self.phone.stop();self.phone=None
        self.preview_timer.stop();self.menu.hide();self.tray.hide()
        if self.feedback_bridge:self.feedback_bridge.close()
        for overlay in self.overlays:overlay.timer.stop();overlay.hide()
        self.border.hide()
        if self.hotkeys:self.hotkeys.close();self.application.removeNativeEventFilter(self.hotkey_filter);self.hotkey_window.close()
        if self.thread:
            if self.thread.isRunning() and not self.io_shutdown_complete:QMetaObject.invokeMethod(self.worker,'shutdown',Qt.BlockingQueuedConnection)
            self.thread.quit();self.thread.wait(1000)
        if self.controller is not None:self.controller.wait_audio_finalizers()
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
