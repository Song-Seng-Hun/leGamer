"""Settings window opened from the tray's 설정…: single instance, immediate saves, aliases, diagnostics. Offscreen demo shell."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import json,threading,time
import pytest
from legamer.ui.prefs import RecordingPrefs,SystemAudioMode,MicMode,WebcamMode,SideButtonMode


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def shell(app,tmp_path,monkeypatch):
    from legamer.ui.app import TrayApp
    from PySide6.QtWidgets import QApplication
    monkeypatch.setenv('LEGAMER_FFMPEG',str(tmp_path/'no-ffmpeg.exe'))   # explicit, missing: a real refusal, no PATH search
    tray=TrayApp(tmp_path/'out',demo=True);tray.demo_timer.stop();tray.preview_timer.stop()
    tray.prefs=RecordingPrefs();tray.prefs_path=tmp_path/'prefs.json';tray.action('save')
    yield tray
    from PySide6.QtCore import QEvent
    tray.cleanup();QApplication.processEvents();QApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)   # no exec() loop: deleteLater needs this


def wait_probe(tray):
    from PySide6.QtWidgets import QApplication
    deadline=time.monotonic()+10
    while tray.ffmpeg_status is None:
        assert time.monotonic()<deadline,'ffmpeg probe never answered';QApplication.processEvents();time.sleep(.01)


def test_repo_defaults_stay_off():
    prefs=RecordingPrefs()
    assert (prefs.system_audio,prefs.mic,prefs.webcam,prefs.side_button_record)==(SystemAudioMode.OFF,MicMode.OFF,WebcamMode.OFF,SideButtonMode.OFF)


def test_tray_item_opens_one_non_blocking_window(shell):
    assert shell.settings is None   # built on first use only
    shell.menu.items['settings'].trigger();first=shell.settings
    assert first.isVisible() and not first.isModal()   # show(), not exec(): the tray keeps running
    first.close();assert not first.isVisible()
    shell.menu.items['settings'].trigger();shell.open_settings()
    assert shell.settings is first and first.isVisible()
    from PySide6.QtWidgets import QApplication
    assert sum(w.objectName()=='settings' for w in QApplication.topLevelWidgets())==1


def test_a_click_saves_at_once_through_a_temp_file(shell,tmp_path):
    shell.open_settings();path=tmp_path/'prefs.json';assert not path.exists()
    shell.settings.choices['system_audio'].buttons['on'].click()
    saved=json.loads(path.read_text(encoding='utf-8'))
    assert saved['system_audio']=='on' and saved['mic']=='off' and not path.with_suffix('.json.tmp').exists()
    shell.settings.choices['webcam'].buttons['face_rig_only'].click()
    assert RecordingPrefs.load(path).webcam==WebcamMode.FACE_RIG_ONLY and '설정만 저장' in shell.settings.help['webcam'].text()
    before=path.stat().st_mtime_ns;shell.settings.choices['webcam'].buttons['face_rig_only'].click()
    assert path.stat().st_mtime_ns==before   # clicking the current choice writes nothing


def test_mic_help_names_the_cli_override(shell):
    shell.cli_record_audio=True;shell.open_settings()
    assert '--record-audio' in shell.settings.help['mic'].text()
    shell.settings.choices['mic'].buttons['text_only'].click()
    assert '--record-audio' not in shell.settings.help['mic'].text()


def test_alias_delete_removes_one_row_and_saves(shell,tmp_path):
    shell.prefs.set_exe_alias('retroarch.exe','포켓몬');shell.prefs.set_exe_alias('celeste.exe','Celeste');shell.open_settings()
    rows=shell.settings.alias_rows;assert [w.exe for w in rows]==['celeste','retroarch']   # stored names are sanitized
    rows[1].remove.click()
    assert [w.exe for w in shell.settings.alias_rows]==['celeste']
    assert RecordingPrefs.load(tmp_path/'prefs.json').exe_aliases=={'celeste':'celeste'}
    shell.settings.alias_rows[0].remove.click()
    assert [w.exe for w in shell.settings.alias_rows]==[None] and RecordingPrefs.load(tmp_path/'prefs.json').exe_aliases=={}


def test_record_key_capture_from_the_window(shell,tmp_path):
    shell.open_settings();shell.settings.change_key.click();prompt=shell.capture
    assert prompt is not None and prompt.isVisible()
    prompt.take(0x41);assert shell.capture is prompt and prompt.refusal.text()   # letter keys refused, still waiting
    prompt.take(0x2D)
    assert shell.capture is None and shell.settings.record_keycap.text=='Insert'
    assert RecordingPrefs.load(tmp_path/'prefs.json').record_key==0x2D and 'Insert' in shell.settings.kill_note.text()


def test_diagnostics_show_real_values(shell,tmp_path):
    from legamer.core.action_v2 import MotionSpec
    shell.action_format='action-v2';shell.motion=MotionSpec('UI_PIXEL','physical_px',(8192.,8192.));shell.open_settings();wait_probe(shell)
    info=shell.settings.info;dot,line=shell.settings.status['ffmpeg']
    assert info['prefs'].full==str(tmp_path/'prefs.json') and shell.settings.output_path.full==str(tmp_path/'out')
    assert info['action_format'].full=='action-v2' and info['motion'].full=='UI_PIXEL · ±8192 physical_px' and info['capture'].full=='긴 변 768 px'
    assert 'no-ffmpeg.exe' in info['ffmpeg'].full and '(LEGAMER_FFMPEG)' in info['ffmpeg'].full   # the real refusal from ffmpeg_path()
    assert not dot.ok and 'ffmpeg를 찾지 못함' in line.text()
    hotkeys=[row[:2] for row in shell.settings.hotkey_rows]
    assert hotkeys==[('재개','Ctrl+Shift+F9'),('지금 구간 버리기','Ctrl+Shift+F11'),('긴급 정지','Ctrl+Shift+F12'),('좋은 플레이 표시','Ctrl+Alt+F9'),('실수 표시','Ctrl+Alt+F10')]
    assert '녹화 키(Pause)가 긴급 정지' in shell.settings.kill_note.text()


def test_found_ffmpeg_shows_its_path(shell,monkeypatch):
    from legamer.dataset.video import ffmpeg_path
    monkeypatch.delenv('LEGAMER_FFMPEG')
    try:path=ffmpeg_path()
    except RuntimeError:pytest.skip('no capable ffmpeg on PATH on this machine')
    shell.open_settings();wait_probe(shell);dot,line=shell.settings.status['ffmpeg']
    assert dot.ok and line.text()=='ffmpeg 찾음' and shell.settings.info['ffmpeg'].full==path


def test_demo_window_says_nothing_is_written(app,tmp_path,monkeypatch):
    from legamer.ui.app import TrayApp
    monkeypatch.setenv('LEGAMER_FFMPEG',str(tmp_path/'no-ffmpeg.exe'))
    tray=TrayApp(tmp_path/'out',demo=True);tray.demo_timer.stop()
    try:
        tray.open_settings();dot,line=tray.settings.status['prefs']
        assert not dot.ok and '저장하지 않음' in line.text() and tray.settings.info['prefs'].full.startswith('데모')
    finally:tray.cleanup()


def test_ffmpeg_probe_runs_once_off_the_gui_thread(shell,monkeypatch):
    import legamer.dataset.video as video
    calls=[];release=threading.Event()
    def slow_probe():calls.append(threading.current_thread());release.wait(5);return 'C:/tools/ffmpeg.exe'
    monkeypatch.setattr(video,'ffmpeg_path',slow_probe)
    shell.open_settings();dot,line=shell.settings.status['ffmpeg']
    assert line.text()=='ffmpeg 확인 중' and dot.ok is None   # the window is up before the probe answers
    release.set();wait_probe(shell)
    assert line.text()=='ffmpeg 찾음' and shell.settings.info['ffmpeg'].full.startswith('C:/tools/ffmpeg.exe')
    assert len(calls)==1 and calls[0] is not threading.main_thread()
    shell.settings.close();shell.open_settings()
    assert len(calls)==1 and line.text()=='ffmpeg 찾음'   # a second open reuses the cached answer


def test_hotkey_row_shows_a_failed_registration(shell):
    from PySide6.QtWidgets import QLabel
    from legamer.ui.native import GlobalHotkeys
    from legamer.ui.settings_dialog import HOTKEY_FAILED
    class TakenF12:
        def RegisterHotKey(self,hwnd,key,mods,vk):return key!=4   # another app owns Ctrl+Shift+F12
        def UnregisterHotKey(self,hwnd,key):return True
    shell.hotkeys=GlobalHotkeys(1,TakenF12(),good_hotkey='Ctrl+Alt+F9',mistake_hotkey='Ctrl+Alt+F10');shell.hotkeys.register()
    try:
        shell.open_settings()
        assert [(row[0],row[3]) for row in shell.settings.hotkey_rows]==[('재개',False),('지금 구간 버리기',False),('긴급 정지',True),('좋은 플레이 표시',False),('실수 표시',False)]
        assert sum(w.text()==HOTKEY_FAILED for w in shell.settings.findChildren(QLabel))==1
    finally:shell.hotkeys.close();shell.hotkeys=None


def test_folder_controls_follow_state_after_the_window_opened(shell):
    shell.open_settings();assert shell.settings.game_names.isEnabled()
    shell.apply_state({**shell.state,'auto_game_dir':False})
    assert not shell.settings.game_names.isEnabled() and not shell.settings.manual_name.isEnabled()
    assert '--no-auto-game-dir' in shell.settings.help['game_name'].text()

def test_window_asks_to_stay_out_of_screen_recordings(app):
    """The pairing QR and token must not land in a monitor recording: show() requests WDA_EXCLUDEFROMCAPTURE with readback."""
    from legamer.ui.native import WDA_EXCLUDEFROMCAPTURE
    from legamer.ui.settings_dialog import SettingsDialog
    class FakeUser32:   # the native boundary only
        def __init__(self,ok=True):self.ok=ok;self.affinity={};self.calls=[]
        def SetWindowDisplayAffinity(self,hwnd,value):
            self.calls.append(hwnd)
            if self.ok:self.affinity[hwnd]=value
            return self.ok
        def GetWindowDisplayAffinity(self,hwnd,out):out._obj.value=self.affinity.get(hwnd,0);return True
    api=FakeUser32();dialog=SettingsDialog(capture_api=api)
    try:
        dialog.show()
        assert api.calls==[int(dialog.winId())] and api.affinity[int(dialog.winId())]==WDA_EXCLUDEFROMCAPTURE
        assert dialog.capture_excluded and dialog.capture_error==''
    finally:dialog.close()
    refused=FakeUser32(ok=False);dialog=SettingsDialog(capture_api=refused)
    try:
        dialog.show();assert refused.calls and not dialog.capture_excluded and dialog.capture_error=='capture exclusion failed'
    finally:dialog.close()