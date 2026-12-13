"""Folder containment, explicit alias memory, ROM session priority and offscreen UI."""
from pathlib import Path
import json,re,subprocess,sys
import pytest
from legamer.dataset.mixed import sanitize_game_name,resolve_game_folder
from legamer.ui.prefs import RecordingPrefs
from legamer.ui.state import SessionController
from test_step3 import FakeBackend,FakeClock


def test_unicode_safe_idempotent_names_and_legacy_exe_paths(tmp_path):
    examples={'포켓몬 에메랄드':'포켓몬_에메랄드','EldenRing.exe':'eldenring',r'C:\Games\Hollow Knight.EXE':'hollow_knight','../foo':'foo','...':'unknown_game','ㄱㄴ 게임':'ㄱㄴ_게임','old__name-test.exe':'old__name-test','게임:*?"<>| 이름':'게임_이름'}
    for text,expected in examples.items():
        name=sanitize_game_name(text);assert name==expected and sanitize_game_name(name)==name
        path=resolve_game_folder(tmp_path,text);assert path.parent==tmp_path.resolve() and path.name==name
    for reserved in ('CON','NUL','PRN','AUX','COM1','COM9','LPT1','LPT9','COM¹'):
        name=sanitize_game_name(reserved);assert name!=reserved.lower() and sanitize_game_name(name)==name
    for value in ('..\\..\\escape','../','..','.',':/***',' -- a . ','x'*63+'__', '한'*100):
        name=sanitize_game_name(value);assert 1<=len(name)<=64 and not re.search(r'[\\/:*?"<>|\x00-\x1f]',name) and not name.startswith(('.','_','-')) and not name.endswith(('.','_','-'))
        assert resolve_game_folder(tmp_path,value).parent==tmp_path.resolve()


def test_prefs_legacy_recents_aliases_roundtrip_and_no_override_persistence(tmp_path):
    old=RecordingPrefs.from_dict(dict(version=1,mic='off'));assert old.recent_game_names==() and old.exe_aliases=={}
    for i in range(10):old.remember_game_name(f'게임 {i}')
    assert len(old.recent_game_names)==8 and old.recent_game_names[0]=='게임_9'
    old.remember_game_name('게임 3');assert old.recent_game_names[0]=='게임_3' and len(set(old.recent_game_names))==8
    assert old.exe_aliases=={}
    old.set_exe_alias('RetroArch.exe','포켓몬 에메랄드');assert old.exe_aliases=={'retroarch':'포켓몬_에메랄드'}
    path=tmp_path/'prefs.json';old.save(path);loaded=RecordingPrefs.load(path);assert loaded==old and 'game_name_override' not in json.loads(path.read_text())
    loaded.remove_exe_alias('RETROARCH.EXE');assert not loaded.exe_aliases
    assert not RecordingPrefs().exe_aliases
    with pytest.raises(ValueError):RecordingPrefs.from_dict(dict(version=1,exe_aliases={'RetroArch.exe':'a','retroarch':'b'}))


class Backend(FakeBackend):
    exe='RetroArch.exe'
    def process_name(self,pid):return self.exe
    def foreground_process_name(self,**kw):return self.exe


class Session:
    def __init__(self,root,hwnd,*,backend,clock,**kw):
        self.root=Path(root);self.hwnd=hwnd;self.pid=backend.status(hwnd).pid;self.clock=clock;self.drop_count=0;self.segment_index=0;self.input_enabled=False;self.discontinuity='';self.segment=None
    def close(self):pass


def controller(root,*,auto=True):
    c=FakeClock();b=Backend(c);ctrl=SessionController(root,backend=b,clock_factory=lambda:c,session_factory=Session,auto_game_dir=auto);ctrl.select_target(123);return ctrl,b


def test_manual_alias_auto_priority_and_next_recording_rom_switch(tmp_path):
    ctrl,b=controller(tmp_path);assert ctrl.snapshot()['active_exe_key']=='retroarch'
    ctrl.set_exe_aliases({'RetroArch.exe':'에뮬 기본'});ctrl.set_game_name('포켓몬 에메랄드');ctrl.start()
    assert ctrl.session.root.name=='포켓몬_에메랄드' and ctrl.snapshot()['active_game_name']=='포켓몬_에메랄드'
    ctrl.set_game_name('젤다');assert ctrl.session.root.name=='포켓몬_에메랄드' and ctrl.snapshot()['game_name_override']=='젤다'
    ctrl.stop();assert ctrl.snapshot()['active_game_name'] is None
    ctrl.start();assert ctrl.session.root.name=='젤다';ctrl.stop()
    ctrl.set_game_name(' ');ctrl.start();assert ctrl.session.root.name=='에뮬_기본';ctrl.stop()
    ctrl.set_exe_aliases({});ctrl.start();assert ctrl.session.root.name=='retroarch';ctrl.stop()
    fresh,_=controller(tmp_path);assert fresh.game_name_override is None and not fresh.exe_aliases
    fixed,_=controller(tmp_path/'fixed',auto=False);fixed.set_game_name('무시');fixed.start();assert fixed.session.root==tmp_path/'fixed';fixed.stop()


def test_monitor_alias_and_fallback_stay_root_contained(tmp_path):
    from legamer.capture.monitor import MonitorInfo
    ctrl,b=controller(tmp_path);ctrl.select_monitor();ctrl.set_exe_aliases({'retroarch':'모니터 게임'})
    assert ctrl._resolve_root().name=='모니터_게임'
    b.exe='';assert ctrl._resolve_root().name=='monitor_capture' and ctrl.active_exe_key is None
    ctrl.select_target(123);assert ctrl._resolve_root(ctrl.target_pid).name=='unknown_game'


def test_io_startup_loads_explicit_aliases_without_restoring_manual_name(tmp_path,app,monkeypatch):
    from legamer.ui.app import IoWorker
    import legamer.capture.backend as capture
    import legamer.capture.monitor as monitor
    prefs=RecordingPrefs();prefs.remember_game_name('수동 ROM');prefs.set_exe_alias('RetroArch.exe','명시 별명');path=tmp_path/'prefs.json';prefs.save(path)
    loaded=RecordingPrefs.load(path);ctrl,b=controller(tmp_path/'data')
    from test_step5_monitor_target import FakeMonitors
    monkeypatch.setattr(capture,'Win32Backend',lambda **kwargs:b);monkeypatch.setattr(monitor,'MonitorBackend',lambda **kwargs:FakeMonitors(b.clock))
    worker=IoWorker(ctrl,exe_aliases=loaded.exe_aliases)
    try:
        worker.initialize();assert ctrl.game_name_override is None and ctrl.exe_aliases=={'retroarch':'명시_별명'}
        ctrl.start();assert ctrl.session.root.name=='명시_별명';ctrl.stop()
    finally:
        if worker.timer:worker.timer.stop()
        ctrl.stop()


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_dialog_unchecked_opt_in_unicode_preview_and_no_exe(app):
    from legamer.ui.game_name import GameNameDialog
    for key in (None,'retroarch'):
        d=GameNameDialog('포켓몬 에메랄드',exe_key=key)
        try:
            assert not d.remember_exe.isChecked() and d.remember_exe.isEnabled()==bool(key)
            assert '포켓몬_에메랄드' in d.preview.text()
            d.name_edit.setText('');assert not d.remember_exe.isEnabled() and '자동' in d.preview.text()
        finally:d.close()


def test_tray_recent_one_click_manual_auto_and_explicit_alias_only(tmp_path,app,monkeypatch):
    from legamer.ui.app import TrayApp,IoWorker
    monkeypatch.setenv('LEGAMER_FFMPEG',str(tmp_path/'no-ffmpeg.exe'))
    shell=TrayApp(tmp_path/'data',demo=True);shell.demo_timer.stop();shell.preview_timer.stop();shell.prefs=RecordingPrefs();shell.prefs_path=tmp_path/'prefs.json'
    ctrl,b=controller(tmp_path/'data');shell.controller=ctrl;worker=IoWorker(ctrl);shell.command.connect(worker.command);shell.state.update(ctrl.snapshot())
    shell.open_settings();names=shell.settings.game_names
    def pick(text):names.activated.emit(names.findText(text))   # what a user's combo-box choice emits
    try:
        shell.set_game_name('포켓몬 에메랄드');assert ctrl.game_name_override=='포켓몬_에메랄드' and not shell.prefs.exe_aliases
        shell.set_game_name('젤다');assert shell.prefs.recent_game_names==('젤다','포켓몬_에메랄드')
        assert [names.itemText(i) for i in range(names.count())]==['자동 (exe 이름)','젤다','포켓몬_에메랄드']
        pick('포켓몬_에메랄드');assert ctrl.game_name_override=='포켓몬_에메랄드' and names.currentText()=='포켓몬_에메랄드'
        ctrl.start();shell.state.update(ctrl.snapshot());shell.set_game_name('젤다');assert '다음 녹화부터' in shell.tray.toolTip() and ctrl.session.root.name=='포켓몬_에메랄드'
        pick('자동 (exe 이름)');assert ctrl.game_name_override is None and '다음 녹화부터' in shell.tray.toolTip()
        shell.set_game_name('별명',remember_exe=True,exe_key='retroarch');assert ctrl.exe_aliases=={'retroarch':'별명'}
        row=next(w for w in shell.settings.alias_rows if w.exe=='retroarch');row.remove.click()
        assert not ctrl.exe_aliases and not shell.prefs.exe_aliases and [w.exe for w in shell.settings.alias_rows]==[None]
        saved=json.loads(shell.prefs_path.read_text());assert 'game_name_override' not in saved
        shell.ask_game_name();assert not shell.game_name_dialog.remember_exe.isChecked();shell.game_name_dialog.reject();assert shell.game_name_dialog is None
    finally:ctrl.stop();shell.cleanup()


def test_tray_cli_initial_name_is_session_only_and_help(tmp_path,app):
    from legamer.ui.app import TrayApp
    shell=TrayApp(tmp_path,demo=True,game_name='한글 게임');shell.demo_timer.stop()
    try:assert shell.game_name_override=='한글_게임' and not shell.prefs.exe_aliases and '(수동)' in shell.tray.toolTip()
    finally:shell.cleanup()
    fresh=TrayApp(tmp_path,demo=True);fresh.demo_timer.stop()
    try:assert fresh.game_name_override is None
    finally:fresh.cleanup()
    repo=Path(__file__).resolve().parents[1];p=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/legamer_tray.py'),'--help'],capture_output=True,text=True)
    assert p.returncode==0 and '--game-name' in p.stdout


def test_next_folder_preview_matches_monitor_with_unreadable_exe(tmp_path, app, monkeypatch):
    from legamer.ui.app import TrayApp
    from test_monitor_tracking import setup

    root = tmp_path / 'data'
    controller, _, windows, _ = setup(root)
    windows.current = 123
    monkeypatch.setattr(windows, 'process_name', lambda pid: '')
    shell = TrayApp(root, demo=True, prefs_path=tmp_path / 'prefs.json')
    shell.demo_timer.stop()
    shell.preview_timer.stop()
    try:
        controller.set_game_name('manual')
        controller.start()
        controller.set_game_name(None)
        state = controller.snapshot()
        assert state['target_kind'] == 'monitor' and state['tracking_pid'] == 42
        assert state['active_exe_key'] is None and state['active_game_name'] == 'manual'
        shell.apply_state(state)
        assert '다음: unknown_game' in shell.tray.toolTip()
        assert controller.session.root.name == 'manual'
        controller.stop(cue=False)
        controller.start()
        assert controller.session.root.name == 'unknown_game'
    finally:
        controller.stop(cue=False)
        shell.cleanup()
