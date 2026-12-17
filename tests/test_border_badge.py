"""Border target badge and recording hover-dodge; offscreen paint/state only, no desktop capture or input."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
from types import SimpleNamespace
import pytest
from PySide6.QtCore import QRect,QPoint
from PySide6.QtGui import QImage,QColor
from PySide6.QtWidgets import QApplication,QWidget


@pytest.fixture(scope='module')
def app():return QApplication.instance() or QApplication([])


@pytest.fixture
def tray(app,tmp_path):
    from legamer.ui.app import TrayApp
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    shell.icon_rect=lambda:QRect();shell.cursor_pos=lambda:QPoint(-5000,-5000);shell.menu.hide();shell.hover.until=0
    yield shell
    shell.cleanup()
    QApplication.processEvents()


@pytest.fixture
def border(app):
    from legamer.ui.border import CaptureBorder
    widget=CaptureBorder();widget.resize(1280,720)
    yield widget
    widget.close()


def paint(widget):
    image=QImage(widget.size(),QImage.Format_ARGB32_Premultiplied);image.fill(0)
    widget.render(image,QPoint(),renderFlags=QWidget.RenderFlag.DrawChildren);return image


def dot_center(widget):
    from legamer.ui.border import BADGE_PAD,BADGE_DOT
    rect=widget.badge_rect();return QPoint(round(rect.left()+BADGE_PAD+BADGE_DOT/2),round(rect.center().y()))


@pytest.mark.parametrize('state,label',[
    (dict(target_kind='monitor',tracked_target_label='모니터 전체'),'모니터 전체'),
    (dict(target_kind='active_window',target=7,tracked_target_label='Celeste · 창'),'Celeste · 창'),
    (dict(target_kind='active_window',target=None,tracked_target_label='활성 창 대기 중'),'활성 창 대기 중'),
    (dict(target_kind='monitor'),'모니터 전체'),
    (dict(target_kind='window',target=1),'데모 창 · 창'),
    (dict(target_kind='window',target=99),'선택한 창')])
def test_border_tick_follows_controller_label(tray,state,label):
    tray.menu.titles={1:'데모 창'}
    tray.apply_state(dict(tray.state,status='recording',active=True,black_frame_active=False,tracked_target_label=None)|state)
    tray.border_tick();assert tray.border.isVisible() and tray.border.label==label


def test_demo_target_switch_drops_stale_label(tray):
    tray.action('save');tray.action('active_window');tray.border_tick();assert tray.border.label=='활성 창 대기 중'
    tray.action('monitor');tray.border_tick();assert tray.border.label=='모니터 전체'


def test_long_title_is_elided_inside_max_width(border):
    from legamer.ui.border import BADGE_MAX_W
    border.set_label('Celeste');short,_=border.badge_text();assert short=='Celeste'
    border.set_label('아주 긴 게임 제목 '*20+'· 창');text,rect=border.badge_text()
    assert '…' in text and text.endswith(' · 창') and rect.width()<=BADGE_MAX_W and rect.left()>0 and rect.top()>0
    border.set_label('x'*400);text,rect=border.badge_text();assert text.endswith('…') and rect.width()<=BADGE_MAX_W
    border.resize(40,200);assert border.badge_rect() is None   # no room: frame only


def test_warning_tints_badge_and_frame_red(border):
    border.set_label('Celeste · 창')
    normal=paint(border).pixelColor(dot_center(border));border.warning=True;warned=paint(border)
    red=warned.pixelColor(dot_center(border));frame=warned.pixelColor(1,360)
    assert normal.blue()>200 and normal.red()<120
    assert red.red()>230 and red.green()<80 and frame.red()>230 and frame.green()<80


def test_empty_label_paints_frame_only(border):
    border.set_label('   ');assert border.label=='' and border.badge_rect() is None
    image=paint(border);assert image.pixelColor(1,360).alpha()==255
    assert all(image.pixelColor(x,y).alpha()==0 for x in range(10,200,7) for y in range(8,32,3))


def visible_recording(tray):
    tray.apply_state(dict(tray.state,status='recording',active=True,emergency=False,black_frame_active=False,tracked_target_label='Celeste · 창'))
    tray.border_tick();assert tray.subtitle_hud.isVisible() and tray.border.isVisible()


def badge_center(tray):
    return tray.border.badge_rect().translated(tray.border.geometry().topLeft()).center().toPoint()


def test_recording_hover_dodge_fades_smoothly_and_returns(tray):
    from legamer.ui.hud import DODGE_OPACITY,DODGE_MARGIN
    visible_recording(tray);subtitle=tray.subtitle_hud
    edge=subtitle.geometry();tray.cursor_pos=lambda:QPoint(edge.left()-DODGE_MARGIN+2,edge.center().y())   # inside the margin, outside the window
    tray.dodge_tick();assert 0.12<tray.dodge[subtitle]<1   # one tick is a step, not a jump
    for _ in range(12):tray.dodge_tick()
    assert tray.dodge[subtitle]==pytest.approx(DODGE_OPACITY) and subtitle.windowOpacity()==pytest.approx(DODGE_OPACITY,abs=.01)
    assert tray.border.badge_opacity==1   # the badge is far from this cursor
    tray.cursor_pos=lambda:QPoint(edge.left()-DODGE_MARGIN-40,edge.center().y())
    for _ in range(12):tray.dodge_tick()
    assert tray.dodge[subtitle]==1 and subtitle.windowOpacity()==1


def test_recording_badge_dodges_but_frame_stays_solid(tray):
    from legamer.ui.hud import DODGE_OPACITY
    visible_recording(tray);tray.cursor_pos=lambda:badge_center(tray)
    for _ in range(12):tray.dodge_tick()
    assert tray.border.badge_opacity==pytest.approx(DODGE_OPACITY)
    image=paint(tray.border);frame=image.pixelColor(1,tray.border.height()//2);dot=image.pixelColor(dot_center(tray.border))
    assert frame.alpha()==255 and frame.blue()>200 and dot.alpha()<60


def test_inference_execution_opts_out_of_hover_dodge(tray):
    visible_recording(tray);tray.cursor_pos=lambda:badge_center(tray)
    for _ in range(12):tray.dodge_tick()
    assert tray.border.badge_opacity<1
    tray.apply_state(dict(tray.state,status='executing',active=True));tray.border_tick();assert tray.border.isVisible()
    for _ in range(12):tray.dodge_tick()
    assert tray.border.badge_opacity==1 and all(value==1 for value in tray.dodge.values())
    for _ in range(5):tray.dodge_tick();assert tray.border.badge_opacity==1   # cursor still on the badge


def test_inference_hud_shows_label_without_dodge(app):
    from legamer.ui.inference_hud import InferenceHUD,inference_label
    hud=InferenceHUD(area=(0,0,800,600),label='Celeste · 추론')
    try:
        hud.show();assert hud.border.label=='Celeste · 추론' and hud.border.badge_opacity==1 and hud.border.badge_rect() is not None
        assert all(w.windowOpacity()==1 for w in hud.overlays)
    finally:
        hud.close()
        for overlay in (*hud.overlays,hud.border):overlay.timer.stop();overlay.close()
    runtime=SimpleNamespace(specs=dict(actuator=SimpleNamespace(kwargs=dict(binding=dict(geometry=(640,480,0,0))))))
    assert inference_label(runtime,None)=='모니터 전체 · 추론' and inference_label(runtime,(0,0,640,480))=='게임 창 · 추론'

def test_idle_repick_drops_last_sessions_game_name(tmp_path):
    from test_active_window_target import setup,frames,finish
    ctrl,clock,backend,cues,clocks=setup(tmp_path)
    try:
        ctrl.select_target(123);ctrl.start();frames(ctrl,clock)
        assert ctrl.snapshot()['tracked_target_label']=='game-a · 창'
    finally:finish(ctrl)
    ctrl.select_target(456);assert ctrl.snapshot()['tracked_target_label']=='game-b · 창'
    backend.process_name=lambda pid:''
    ctrl.select_target(456);assert ctrl.snapshot()['tracked_target_label']=='선택한 창'   # no exe name, no title: never a bare '· 창'


def near(rect,gap):
    """Cursor `gap` px left of the overlay, vertically centred."""
    return QPoint(rect.left()-gap,rect.center().y())


def test_preview_tick_drives_dodge_for_input_overlay_in_paused_focus(tray):
    from legamer.ui.hud import DODGE_OPACITY
    tray.apply_state(dict(tray.state,status='paused_focus',active=True,emergency=False,black_frame_active=False))
    overlay=tray.input_hud;assert overlay.isVisible()
    tray.cursor_pos=lambda:overlay.geometry().center()
    for _ in range(12):tray.preview_tick()   # the real 20 ms tick, not dodge_tick directly
    assert tray.dodge[overlay]==pytest.approx(DODGE_OPACITY) and overlay.windowOpacity()==pytest.approx(DODGE_OPACITY,abs=.01)


def test_cursor_beyond_margin_does_not_dodge(tray):
    from legamer.ui.hud import DODGE_MARGIN
    visible_recording(tray);subtitle=tray.subtitle_hud
    tray.cursor_pos=lambda:near(subtitle.geometry(),DODGE_MARGIN+5)   # ~35 px outside
    for _ in range(5):tray.preview_tick()
    assert tray.dodge[subtitle]==1 and subtitle.windowOpacity()==1


def test_recording_badge_distinguishes_video_window_and_folder(tray):
    from legamer.ui.border import capture_area

    state=dict(tray.state,status='recording',active=True,target_kind='monitor',
               recording_monitor_area=(-1280,-200,1280,1024),tracking_pid=42,
               tracked_window_title='Chrome · '+('긴 탭 제목 '*30),active_game_name='chrome')
    assert capture_area(state,None,None)==(-1280,-200,1280,1024)
    tray.apply_state(state)
    tray.border_tick()
    text,_=tray.border.badge_text()
    scope,window=text.splitlines()
    assert scope=='영상: 이 모니터 전체 · 저장: chrome'
    assert window.startswith('추적 창: Chrome') and window.endswith('…')
    tray.cursor_pos=lambda:badge_center(tray)
    for _ in range(12):
        tray.dodge_tick()
    assert tray.border.badge_opacity>=.75
    tray.apply_state(dict(state,tracked_window_title='',tracking_process_name=''))
    tray.border_tick()
    assert tray.border.detail=='추적 창: PID 42'
    tray.apply_state(dict(state,tracking_pid=None))
    tray.border_tick()
    assert tray.border.detail=='추적 창: 없음'
