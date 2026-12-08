"""Side-button record toggle and record-only overlays, on a demo shell with a fake GetAsyncKeyState."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import json
import pytest
from legamer.ui.native import SideButtonToggle
from legamer.ui.prefs import RecordingPrefs,SideButtonMode

X1,X2=0x05,0x06


class FakeButtons:
    """Stands in for user32.GetAsyncKeyState (the only Win32 boundary the toggle touches)."""
    def __init__(self):self.down=set()
    def GetAsyncKeyState(self,vk):return -32768 if vk in self.down else 0   # c_int16 with the high bit set


class FakeClock:
    def __init__(self):self.ns=10_000_000_000
    def __call__(self):return self.ns
    def advance(self,ms):self.ns+=ms*1_000_000


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def shell(app,tmp_path):
    """Demo shell at idle with a fake side button; demo actions change state synchronously."""
    from legamer.ui.app import TrayApp
    tray=TrayApp(tmp_path/'out',demo=True);tray.demo_timer.stop();tray.prefs=RecordingPrefs(side_button_record=SideButtonMode.UPPER);tray.prefs_path=tmp_path/'prefs.json'
    tray.action('save');buttons=FakeButtons();clock=FakeClock();tray.side_button=SideButtonToggle(buttons,clock)
    tray.buttons=buttons;tray.clock=clock
    yield tray
    tray.cleanup()


def press(shell,vk,hold_ms=60,gap_ms=500):
    """One poll before, during and after a press, as the 20 ms timer would see it."""
    shell.side_button_tick();shell.buttons.down.add(vk);shell.side_button_tick()
    shell.clock.advance(hold_ms);shell.side_button_tick();shell.buttons.down.discard(vk);shell.side_button_tick();shell.clock.advance(gap_ms)


def overlays_visible(shell):return [o.isVisible() for o in (shell.subtitle_hud,shell.input_hud)]


def test_side_button_pref_saved_restored_and_validated(tmp_path):
    path=tmp_path/'prefs.json';assert RecordingPrefs().side_button_record==SideButtonMode.OFF
    prefs=RecordingPrefs();prefs.choose('side_button_record','lower');prefs.save(path)
    assert RecordingPrefs.load(path).side_button_record==SideButtonMode.LOWER
    with pytest.raises(ValueError):prefs.choose('side_button_record','middle')
    path.write_text(json.dumps({'version':1,'side_button_record':'middle'}),encoding='utf-8')
    with pytest.raises(ValueError):RecordingPrefs.load(path)
    path.write_text(json.dumps({'version':1,'mic':'text_only'}),encoding='utf-8')   # file from before the setting existed
    assert RecordingPrefs.load(path).side_button_record==SideButtonMode.OFF


def test_upper_button_toggles_record_then_save(shell):
    assert shell.state['status']=='idle' and not shell.state['active']
    press(shell,X2);assert shell.state['status']=='recording' and shell.state['active']
    press(shell,X2);assert shell.state['status']=='idle' and not shell.state['active']
    press(shell,X1);assert shell.state['status']=='idle'   # the other button does nothing


def test_paused_recording_is_saved_by_the_button(shell):
    shell.action('record');shell.action('stop');assert shell.state['status']=='paused_focus'
    press(shell,X2);assert shell.state['status']=='idle' and not shell.state['active']


def test_holding_and_fast_double_press_toggle_once(shell):
    shell.side_button_tick();shell.buttons.down.add(X2)
    for _ in range(50):shell.side_button_tick();shell.clock.advance(20)   # held for a second
    assert shell.state['status']=='recording'
    shell.buttons.down.discard(X2);shell.side_button_tick()
    shell.clock.advance(1000);press(shell,X2,hold_ms=30,gap_ms=0);press(shell,X2,hold_ms=30,gap_ms=0)   # double click, 60 ms apart
    assert shell.state['status']=='idle'
    shell.clock.advance(500);press(shell,X2);assert shell.state['status']=='recording'   # after the lockout it works again


def test_button_already_held_at_start_is_not_a_press(shell):
    shell.buttons.down.add(X2);shell.side_button_tick();shell.side_button_tick()
    assert shell.state['status']=='idle'


def test_off_ignores_presses_and_lower_uses_x1(shell):
    shell.prefs.choose('side_button_record','off')
    press(shell,X1);press(shell,X2);assert shell.state['status']=='idle'
    shell.prefs.choose('side_button_record','lower')
    press(shell,X2);assert shell.state['status']=='idle'
    press(shell,X1);assert shell.state['status']=='recording'


def test_overlays_only_while_recording(shell):
    assert overlays_visible(shell)==[False,False]
    shell.action('record');assert overlays_visible(shell)==[True,True]
    shell.action('save');assert overlays_visible(shell)==[False,False]
    shell.action('record');shell.action('cancel');assert overlays_visible(shell)==[False,False]
    shell.action('record');shell.action('stop');assert overlays_visible(shell)==[False,False]   # emergency stop
    shell.action('record');assert overlays_visible(shell)==[True,True]   # 녹화 / 재개 after an emergency stop


def test_overlays_follow_controller_snapshots(shell):
    base=dict(target=1,target_pid=2,error='',drop_count=0,segment_count=0)
    def apply(**state):shell.apply_state({**base,**state});return overlays_visible(shell)
    assert apply(status='recording',active=True,emergency=False)==[True,True]
    assert apply(status='paused_focus',active=True,emergency=False)==[True,True]   # focus pause mid-recording
    assert apply(status='paused_focus',active=True,emergency=True)==[False,False]
    assert apply(status='recording',active=True,emergency=False)==[True,True]
    assert apply(status='error',active=True,emergency=False,error='boom')==[False,False]
    assert apply(status='idle',active=False,emergency=False)==[False,False]


def test_side_button_menu_is_exclusive_and_persists(shell,tmp_path):
    menu=shell.menu;group=menu.mode_groups['side_button_record'];shell.menu.set_prefs(shell.prefs)
    assert group.isExclusive() and [a.text() for a in group.actions()]==['위','아래','끔']
    assert menu.mode_menus['side_button_record'].title()=='옆 버튼으로 녹화 · 위'
    assert menu.mode_menus['side_button_record'].menuAction() in menu.actions()   # top level, not under 기록할 항목
    next(a for a in group.actions() if a.data()=='lower').trigger()
    assert [a.data() for a in group.actions() if a.isChecked()]==['lower']
    assert RecordingPrefs.load(tmp_path/'prefs.json').side_button_record==SideButtonMode.LOWER
    assert menu.mode_menus['side_button_record'].title()=='옆 버튼으로 녹화 · 아래'
    next(a for a in group.actions() if a.data()=='off').trigger()
    assert [a.data() for a in group.actions() if a.isChecked()]==['off'] and shell.prefs.side_button_record==SideButtonMode.OFF


def test_demo_preview_still_shows_overlays(app,tmp_path):
    from legamer.ui.app import TrayApp
    tray=TrayApp(tmp_path/'out',demo=True)
    try:assert overlays_visible(tray)==[True,True] and tray.state['status']=='recording'
    finally:tray.demo_timer.stop();tray.cleanup()
