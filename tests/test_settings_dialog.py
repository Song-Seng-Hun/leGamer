"""Settings window opened from the tray's 설정…: single instance, immediate saves, aliases, diagnostics. Offscreen demo shell."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import json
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
    tray.cleanup();QApplication.processEvents()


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
    shell.action_format='action-v2';shell.motion=MotionSpec('UI_PIXEL','physical_px',(8192.,8192.));shell.open_settings()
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
    shell.open_settings();dot,line=shell.settings.status['ffmpeg']
    assert dot.ok and line.text()=='ffmpeg 찾음' and shell.settings.info['ffmpeg'].full==path


def test_demo_window_says_nothing_is_written(app,tmp_path,monkeypatch):
    from legamer.ui.app import TrayApp
    monkeypatch.setenv('LEGAMER_FFMPEG',str(tmp_path/'no-ffmpeg.exe'))
    tray=TrayApp(tmp_path/'out',demo=True);tray.demo_timer.stop()
    try:
        tray.open_settings();dot,line=tray.settings.status['prefs']
        assert not dot.ok and '저장하지 않음' in line.text() and tray.settings.info['prefs'].full.startswith('데모')
    finally:tray.cleanup()
