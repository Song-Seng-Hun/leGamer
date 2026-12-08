"""User-chosen record key: prefs, RegisterHotKey wiring, WM_HOTKEY toggle and the capture prompt. Only the Win32 API is faked."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import ctypes as C
import json
from ctypes import wintypes as W
import pytest
from legamer.ui.native import GlobalHotkeys
from legamer.ui.prefs import RecordingPrefs,VK_PAUSE,record_key_name,record_key_problem

WM_HOTKEY=0x312


class FakeHotkeyApi:
    """Stands in for user32.RegisterHotKey/UnregisterHotKey; `taken` are (modifiers-free) keys another app owns."""
    def __init__(self,taken=()):self.taken=set(taken);self.calls=[];self.live={}
    def RegisterHotKey(self,hwnd,key,mods,vk):
        self.calls.append((key,mods,vk))
        if vk in self.taken:return False
        self.live[key]=(mods,vk);return True
    def UnregisterHotKey(self,hwnd,key):self.live.pop(key,None);return True


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def shell(app,tmp_path,monkeypatch):
    """Demo shell with a fake hotkey API and the real native event filter."""
    from legamer.ui.app import TrayApp,HotkeyFilter
    monkeypatch.setenv('LEGAMER_FFMPEG',str(tmp_path/'no-ffmpeg.exe'))   # the settings window checks ffmpeg on open
    tray=TrayApp(tmp_path/'out',demo=True);tray.demo_timer.stop();tray.prefs=RecordingPrefs();tray.prefs_path=tmp_path/'prefs.json'
    tray.action('save');tray.api=FakeHotkeyApi();tray.hotkeys=GlobalHotkeys(1,tray.api,record_vk=tray.prefs.record_key);tray.hotkeys.register()
    tray.hotkey_filter=HotkeyFilter(tray.hotkeys,tray.hotkey_command)
    yield tray
    tray.hotkeys.close();tray.hotkeys=None;tray.cleanup()   # the demo shell owns no hotkey window to tear down


def send_hotkey(shell,key_id):
    msg=W.MSG();msg.message=WM_HOTKEY;msg.wParam=key_id
    return shell.hotkey_filter.nativeEventFilter(b'windows_generic_MSG',C.addressof(msg))


def test_prefs_default_save_restore_and_validation(tmp_path):
    path=tmp_path/'prefs.json';prefs=RecordingPrefs();assert prefs.record_key==VK_PAUSE==0x13
    prefs.choose('record_key',0x7C);prefs.save(path);assert RecordingPrefs.load(path).record_key==0x7C   # F13
    for bad in (0x41,0x0D,0x20,0x09,0x1B,0x5B,0x10,0xA2,0x78,0x39,0,0xFF,'x',True,None):
        with pytest.raises(ValueError):prefs.choose('record_key',bad)
        path.write_text(json.dumps({'version':1,'record_key':bad}),encoding='utf-8')
        with pytest.raises(ValueError):RecordingPrefs.load(path)
    assert prefs.record_key==0x7C   # a refused key changes nothing
    path.write_text(json.dumps({'version':1,'mic':'text_only'}),encoding='utf-8')   # file from before the setting existed
    assert RecordingPrefs.load(path).record_key==VK_PAUSE


def test_side_button_default_off_but_saved_value_kept(tmp_path):
    path=tmp_path/'prefs.json';assert RecordingPrefs().side_button_record.value=='off'
    path.write_text(json.dumps({'version':1,'side_button_record':'upper'}),encoding='utf-8')
    assert RecordingPrefs.load(path).side_button_record.value=='upper'


def test_key_names_and_refusal_reasons():
    assert record_key_name(VK_PAUSE)=='Pause' and record_key_name(0x7C)=='F13' and record_key_name(0x2D)=='Insert'
    assert record_key_problem(VK_PAUSE)=='' and record_key_problem(0x2D)==''
    assert 'F9' in record_key_problem(0x78) and 'Windows' in record_key_problem(0x5B)


def test_registers_without_modifiers_and_reports_a_taken_key():
    api=FakeHotkeyApi();hotkeys=GlobalHotkeys(1,api,record_vk=VK_PAUSE);assert hotkeys.register()
    assert api.live[5]==(0x4000,VK_PAUSE)   # MOD_NOREPEAT only
    api=FakeHotkeyApi(taken={VK_PAUSE});hotkeys=GlobalHotkeys(1,api,record_vk=VK_PAUSE)
    assert not hotkeys.register() and hotkeys.record_key_failed and 5 not in hotkeys.registered
    assert sorted(api.live)==[1,2,3,4]   # the Ctrl+Shift keys are unaffected


def test_hotkey_message_toggles_record_then_save(shell):
    assert shell.state['status']=='idle'
    assert send_hotkey(shell,5)==(True,0) and shell.state['status']=='recording' and shell.state['active']
    send_hotkey(shell,5);assert shell.state['status']=='idle' and not shell.state['active']
    shell.action('record');shell.action('stop');assert shell.state['status']=='paused_focus'
    send_hotkey(shell,5);assert shell.state['status']=='idle'   # paused counts as active
    assert send_hotkey(shell,99)==(False,0)   # not one of ours


def change_key(shell):
    """The settings window's 변경 button, as the user reaches it from the tray's 설정…"""
    shell.menu.items['settings'].trigger();shell.settings.change_key.click()


def test_changing_the_key_reregisters_saves_and_updates_the_menu(shell,tmp_path):
    shell.open_settings();shell.set_record_key(0x2D)
    assert shell.api.live[5]==(0x4000,0x2D) and [c for c in shell.api.calls if c[0]==5][-1]==(5,0x4000,0x2D)
    assert RecordingPrefs.load(tmp_path/'prefs.json').record_key==0x2D
    assert shell.settings.record_keycap.text=='Insert' and '녹화 키 Insert 등록됨' in shell.settings.status['record_key'][1].text()
    assert shell.menu.items['toggle'].text()=='녹화\tInsert'
    shell.action('record');assert shell.menu.items['toggle'].text()=='정지\tInsert'


def test_failed_save_still_registers_the_key_and_shows_in_tooltip(shell,tmp_path):
    shell.prefs_path=tmp_path/'blocked';shell.prefs_path.mkdir()   # a folder where the file should go: the save fails
    shell.set_record_key(0x2D)
    assert shell.api.live[5]==(0x4000,0x2D) and shell.menu.items['toggle'].text()=='녹화\tInsert'
    assert '기록 설정 저장 실패' in shell.tray.toolTip()
    shell.prefs_path=tmp_path/'prefs.json';shell.set_record_key(VK_PAUSE)
    assert '저장 실패' not in shell.tray.toolTip() and RecordingPrefs.load(shell.prefs_path).record_key==VK_PAUSE


def test_taken_key_shows_in_settings_and_tooltip(shell):
    shell.open_settings();shell.api.taken.add(0x2D);shell.set_record_key(0x2D)
    dot,text=shell.settings.status['record_key']
    assert shell.hotkeys.record_key_failed and '등록 실패' in text.text() and not dot.ok and shell.menu.items['toggle'].text()=='녹화'
    assert '녹화 키(Insert) 등록 실패' in shell.tray.toolTip()
    shell.api.taken.clear();shell.set_record_key(VK_PAUSE)
    assert not shell.hotkeys.record_key_failed and '등록 실패' not in shell.tray.toolTip()


def test_capture_accepts_a_usable_key(shell):
    change_key(shell);dialog=shell.capture
    assert dialog is not None and 5 not in shell.api.live   # key released so the prompt can see it
    dialog.take(0x2D);assert shell.capture is None
    assert shell.prefs.record_key==0x2D and shell.api.live[5]==(0x4000,0x2D) and shell.settings.record_keycap.text=='Insert'


def test_capture_refuses_unusable_keys_and_esc_cancels(shell):
    change_key(shell);dialog=shell.capture
    for vk in (0x10,0x41,0x0D,0x5B,0x78,0):
        dialog.take(vk);assert shell.capture is dialog and dialog.refusal.text()   # still waiting, with one plain line
    assert shell.prefs.record_key==VK_PAUSE
    dialog.take(0x1B);assert shell.capture is None
    assert shell.prefs.record_key==VK_PAUSE and shell.api.live[5]==(0x4000,VK_PAUSE)   # old key is back


def test_second_change_click_reuses_the_open_prompt(shell):
    change_key(shell);first=shell.capture;shell.settings.change_key.click()
    assert shell.capture is first;first.take(0x1B)
