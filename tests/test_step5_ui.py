"""Step5 tray menu and cardless input overlay: offscreen widget behaviour."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import pytest
from legamer.ui.state import InputHudState


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    application=QApplication.instance() or QApplication([])
    yield application


def menu_texts(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def test_tray_menu_items_and_enable_rules(app):
    from legamer.ui.tray_menu import TrayMenu
    calls=[];names=('toggle','record','cancel','stop','folder','power','pick','monitor')
    menu=TrayMenu({n:(lambda n=n:calls.append(n)) for n in names})
    def visible():return [a.text() for a in menu.actions() if not a.isSeparator() and a.isVisible()]
    try:
        assert visible()==['● 대기','녹화\tPause',
            '대상: 왼쪽 모니터 전체','저장 폴더 · 자동 (exe)','기록할 항목','옆 버튼으로 녹화','녹화 키 정하기 · Pause','긴급 정지\tCtrl+Shift+F12','출력 폴더 열기','종료']
        assert [a.isSeparator() for a in menu.actions()].count(True)==2 and not menu.status.isEnabled()
        def enabled():return {n:menu.items[n].isEnabled() for n in ('toggle','stop','pick')}
        assert enabled()==dict(toggle=True,stop=False,pick=True)
        assert 'cancel' not in menu.items
        menu.set_state(dict(active=True,status='recording',segment_count=2))
        assert enabled()==dict(toggle=True,stop=True,pick=False) and menu.status.text()=='● 녹화 중 · 세그먼트 2'
        assert 'cancel' not in menu.items and all('저장하지 않고' not in a.text() for a in menu.actions())
        assert menu.items['toggle'].text()=='정지\tPause' and not menu.items['record'].isVisible()
        menu.aboutToShow.emit();assert 'pick' not in calls   # no window refresh while recording
        menu.set_state(dict(active=True,status='paused_focus',emergency=True))
        assert menu.items['record'].isVisible() and menu.items['toggle'].text()=='정지\tPause'   # 재개 shows only after an emergency stop
        menu.items['toggle'].trigger();menu.items['power'].trigger();assert calls==['toggle','power']
        menu.set_state(dict(active=False,status='idle'));menu.aboutToShow.emit();assert calls[-1]=='pick'
        chosen=[];menu.selected.connect(chosen.append)
        menu.set_state(dict(active=False,status='idle',target_kind='window',target=8))
        menu.set_windows([dict(hwnd=7,title='Game',pid=5),dict(hwnd=8,title='',pid=6)],target=8)
        assert menu_texts(menu.windows)==['왼쪽 모니터 전체','Game  ·  5','(제목 없음)  ·  6'] and menu.windows.actions()[3].isChecked()
        assert not menu.windows.actions()[0].isChecked()
        menu.windows.actions()[2].trigger();assert chosen==[7]
        menu.windows.actions()[0].trigger();assert calls[-1]=='monitor'
        menu.set_windows([]);assert menu_texts(menu.windows)==['왼쪽 모니터 전체','선택할 창 없음'] and not menu.windows.actions()[2].isEnabled()
    finally:menu.close()


def test_input_overlay_lights_pressed_keys(app):
    from legamer.ui.input_hud import InputOverlay
    from legamer.ui.preview import widget_image
    from legamer.ui.icons import ACCENT
    from PySide6.QtGui import QColor
    state=InputHudState();widget=InputOverlay(state)
    def accent_pixels():
        image=widget_image(widget);accent=QColor(ACCENT)
        return sum(image.pixelColor(x,y).rgb()==accent.rgb() and image.pixelColor(x,y).alpha()==255 for x in range(image.width()) for y in range(image.height()))
    try:
        idle=accent_pixels()
        for key in ('W','LShift','Space','LMB','CapsLock','X1'):state.press(key)
        assert accent_pixels()>idle+2000
    finally:widget.timer.stop();widget.close()


@pytest.mark.parametrize('variant',['A','B','C'])
def test_input_overlay_paints_no_card(app,variant):
    from legamer.ui.input_hud import InputOverlay
    from legamer.ui.preview import widget_image
    state=InputHudState();widget=InputOverlay(state,variant=variant)
    try:
        state.press('W');image=widget_image(widget);w,h=image.width(),image.height()
        assert all(image.pixelColor(x,y).alpha()==0 for x,y in ((0,0),(w-1,0),(0,h-1),(w-1,h-1),(w//2,1)))
        clear=sum(image.pixelColor(x,y).alpha()==0 for x in range(0,w,2) for y in range(0,h,2))
        assert clear>.4*len(range(0,w,2))*len(range(0,h,2))   # a card would leave no transparent pixels
    finally:widget.timer.stop();widget.close()


def test_input_overlay_fades_when_idle_and_returns_on_press(app):
    import time
    from legamer.ui.input_hud import InputOverlay,FADED,IDLE_AFTER_NS,FADE_NS
    state=InputHudState();widget=InputOverlay(state)
    try:
        now=time.monotonic_ns();state.motion(1,1,now);assert widget.presence(now+IDLE_AFTER_NS-1)==1
        assert widget.presence(now+IDLE_AFTER_NS+FADE_NS)==pytest.approx(FADED)
        state.press('A',now+IDLE_AFTER_NS+FADE_NS+1);assert widget.presence(now+10*IDLE_AFTER_NS)==1
    finally:widget.timer.stop();widget.close()


def test_extra_keys_appear_and_fade(app):
    import time
    from PySide6.QtCore import QRect
    from legamer.ui.input_hud import InputOverlay,CLUSTER,EXTRA_NS
    from legamer.ui.preview import widget_image
    t=1_000_000_000;state=InputHudState()
    state.set_pressed({'W','F5','Enter'},t);rows=state.recent(t,EXTRA_NS,CLUSTER)
    assert sorted(rows)==[('Enter',1.),('F5',1.)]
    state.set_pressed({'W'},t+EXTRA_NS//2);assert sorted(state.recent(t+EXTRA_NS//2,EXTRA_NS,CLUSTER))==[('Enter',.5),('F5',.5)]
    assert state.recent(t+EXTRA_NS,EXTRA_NS,CLUSTER)==[] and 'F5' not in state.seen_ns
    widget=InputOverlay(state)
    def strip_pixels():   # the status line right of the key block, where extras are drawn
        image=widget_image(widget).copy(QRect(widget.width()//2,0,widget.width()//2,widget.status_h+widget.pad))
        return sum(image.pixelColor(x,y).alpha()>0 for x in range(image.width()) for y in range(image.height()))
    try:
        state.clear();state.set_pressed({'W'},time.monotonic_ns());empty=strip_pixels()   # W keeps full opacity throughout
        state.set_pressed({'W','F9'},time.monotonic_ns());shown=strip_pixels();assert shown>empty+20
        state.set_pressed({'W'},time.monotonic_ns());state.seen_ns['F9']-=EXTRA_NS;assert strip_pixels()==empty
    finally:widget.timer.stop();widget.close()


def test_wheel_flash_decays():
    state=InputHudState();assert state.wheel_flash('up',0,100)==0
    state.wheel('up',1000);assert state.wheel_flash('up',1000,100)==1 and state.wheel_flash('up',1050,100)==.5
    assert state.wheel_flash('up',1100,100)==0 and state.wheel_flash('down',1000,100)==0 and state.input_ns==1000
    with pytest.raises(ValueError):state.wheel('left',0)


def test_tray_mode_actions_exclusive_and_persist_prefs(app,tmp_path):
    from legamer.ui.app import TrayApp
    from legamer.ui.prefs import RecordingPrefs,MicMode,NOT_CONNECTED
    # Normal mode needs a Windows desktop; exercise only the prefs path on a demo shell with a prefs file.
    shell=TrayApp(tmp_path/'out',demo=True);shell.prefs=RecordingPrefs();shell.prefs_path=tmp_path/'prefs.json'
    menu=shell.menu
    def mic(value):return next(a for a in menu.mode_groups['mic'].actions() if a.data()==value)
    try:
        assert [m.title().split(' · ')[0] for m in menu.mode_menus.values()]==['시스템 소리','마이크','웹캠','옆 버튼으로 녹화']
        assert menu_texts(menu.modes)[-1]==NOT_CONNECTED and not menu.modes.actions()[-1].isEnabled()
        mic('audio_and_text').trigger()
        assert RecordingPrefs.load(tmp_path/'prefs.json').mic==MicMode.AUDIO_AND_TEXT
        mic('text_only').trigger()
        assert RecordingPrefs.load(tmp_path/'prefs.json').mic==MicMode.TEXT_ONLY
        assert [a.data() for a in menu.mode_groups['mic'].actions() if a.isChecked()]==['text_only']
        assert menu.mode_menus['mic'].title()=='마이크 · 텍스트용 WAV' and not (tmp_path/'out').exists()
    finally:shell.demo_timer.stop();shell.cleanup()


def test_failed_mode_save_keeps_choice_and_shows_in_tooltip(app,tmp_path):
    from legamer.ui.app import TrayApp
    from legamer.ui.prefs import RecordingPrefs,MicMode
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop();shell.prefs=RecordingPrefs()
    shell.prefs_path=tmp_path/'blocked';shell.prefs_path.mkdir()   # a folder where the file should go: the save fails
    def mic(value):return next(a for a in shell.menu.mode_groups['mic'].actions() if a.data()==value)
    try:
        mic('text_only').trigger()
        assert shell.prefs.mic==MicMode.TEXT_ONLY and shell.menu.mode_menus['mic'].title()=='마이크 · 텍스트용 WAV'
        assert '기록 설정 저장 실패' in shell.tray.toolTip()
        shell.prefs_path=tmp_path/'prefs.json';mic('audio_and_text').trigger()
        assert '저장 실패' not in shell.tray.toolTip() and RecordingPrefs.load(shell.prefs_path).mic==MicMode.AUDIO_AND_TEXT
    finally:shell.cleanup()


def test_qt_import_preserves_python_typing_self():
    # Qt <6.9.2 injected an invalid typing.Self on Python3.10, breaking torch.
    import subprocess,sys
    code="import typing; before=getattr(typing,'Self',None); import PySide6.QtWidgets; assert getattr(typing,'Self',None) is before"
    result=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr


@pytest.fixture
def tray_shell(app,tmp_path):
    from legamer.ui.app import TrayApp
    from PySide6.QtWidgets import QApplication
    shell=TrayApp(tmp_path/'tray',demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    shell.apply_state(dict(shell.state,active=False,status='idle'))
    yield shell
    shell.cleanup();QApplication.processEvents()


def test_tray_trigger_records_then_saves_without_menu(tray_shell,monkeypatch):
    from PySide6.QtWidgets import QSystemTrayIcon
    shell=tray_shell;calls=[];original=shell.action
    def action(name,*args):calls.append(name);return original(name,*args)
    monkeypatch.setattr(shell,'action',action)
    monkeypatch.setattr(shell.menu,'popup',lambda *args:pytest.fail('left click must not open menu'))
    assert shell.tray.contextMenu() is shell.menu
    shell.tray.activated.emit(QSystemTrayIcon.Trigger)
    assert shell.state['active'] and calls==['record'] and not shell.menu.isVisible()
    shell.tray.activated.emit(QSystemTrayIcon.Trigger)
    assert not shell.state['active'] and calls==['record','save'] and not shell.menu.isVisible()
    shell.apply_state(dict(shell.state,active=True,status='paused_focus',emergency=True))
    shell.tray.activated.emit(QSystemTrayIcon.Trigger)
    assert not shell.state['active'] and calls==['record','save','save']


@pytest.mark.parametrize('reason',['DoubleClick','MiddleClick','Context'])
def test_tray_nontrigger_does_not_toggle(tray_shell,monkeypatch,reason):
    from PySide6.QtWidgets import QSystemTrayIcon
    calls=[];monkeypatch.setattr(tray_shell,'toggle_record',lambda:calls.append('toggle'))
    tray_shell.tray.activated.emit(getattr(QSystemTrayIcon,reason))
    assert calls==[] and tray_shell.tray.contextMenu() is tray_shell.menu
