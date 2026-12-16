"""Default left-monitor target, red/blue tray icon, single 녹화/정지 toggle, capture-area border, single-instance guard."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import json,subprocess,sys,time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pytest
from legamer.capture.backend import WindowState
from legamer.capture.monitor import MonitorInfo,leftmost_monitor
from legamer.ui.state import SessionController,TrayStatus
from legamer.dataset import list_episodes,ReplayEnv
from test_step3 import FakeClock

REPO=Path(__file__).resolve().parents[1]
LEFT=MonitorInfo(11,-1280,-200,0,824);PRIMARY=MonitorInfo(22,0,0,1920,1080,True)


class FakeMonitors:
    """Two monitors; the one left of the primary has negative x. Never focus-gated."""
    def __init__(self,clock):self.clock=clock;self.rows=[PRIMARY,LEFT];self.captures=0
    def monitors(self):return list(self.rows)
    def status(self,handle):
        m=next((m for m in self.rows if m.handle==handle),None)
        if m is None:return WindowState(handle,0,valid=False)
        return WindowState(handle,os.getpid(),width=m.width,height=m.height,origin_x=m.left,origin_y=m.top)
    def capture_client(self,state):self.captures+=1;self.clock.t+=1000;return np.full((3,256,256),90,np.uint8)


class FakeWindows:
    def status(self,hwnd):return WindowState(hwnd,42,width=640,height=480,origin_x=100,origin_y=50,foreground=False)


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def test_leftmost_monitor_uses_virtual_x_and_breaks_ties_upward():
    assert leftmost_monitor([PRIMARY,LEFT])==LEFT
    upper=MonitorInfo(33,-1280,-1224,0,-200);assert leftmost_monitor([PRIMARY,LEFT,upper])==upper
    assert leftmost_monitor([PRIMARY])==PRIMARY
    with pytest.raises(ValueError):leftmost_monitor([])


def test_tray_icon_distinguishes_idle_recording_pause_and_error(app):
    from PySide6.QtGui import QColor
    from legamer.ui.icons import tray_icon_image,TRAY_RED,TRAY_BLUE,TRAY_PAUSED,TRAY_ERROR
    def look(status):
        """(centre colour, filled share of the mark's bounding box): ~0.79 for a circle, ~1 for a square."""
        image=tray_icon_image(status,128);centre=image.pixelColor(64,64);hits=[(x,y) for x in range(128) for y in range(128) if image.pixelColor(x,y)==centre]
        xs=[x for x,_ in hits];ys=[y for _,y in hits];box=(max(xs)-min(xs)+1)*(max(ys)-min(ys)+1)
        return centre.name(),len(hits)/box
    colour,fill=look('recording');assert colour==QColor(TRAY_RED).name() and .7<fill<.85
    for status,expected in (('idle',TRAY_BLUE),('executing',TRAY_BLUE),('paused_focus',TRAY_PAUSED),('error',TRAY_ERROR)):
        colour,fill=look(status);assert colour==QColor(expected).name() and fill>.9
    assert len({TRAY_BLUE,TRAY_RED,TRAY_PAUSED,TRAY_ERROR})==4


def test_menu_toggle_reads_record_then_stop_and_icon_follows(app,tmp_path):
    from legamer.ui.app import TrayApp
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop()
    def icon_centre():return shell.tray.icon().pixmap(32,32).toImage().pixelColor(16,16).name()
    try:
        shell.action('save');toggle=shell.menu.items['toggle']
        assert toggle.text().split('\t')[0]=='녹화' and shell.state['status']=='idle';blue=icon_centre()
        toggle.trigger();assert shell.state['status']=='recording' and toggle.text().split('\t')[0]=='정지';red=icon_centre()
        assert red!=blue
        shell.action('stop');assert shell.state['status']=='paused_focus' and toggle.text().split('\t')[0]=='정지' and icon_centre() not in (blue,red)
        assert shell.menu.items['record'].isVisible()   # 재개 after an emergency stop
        toggle.trigger();assert shell.state['status']=='idle' and not shell.state['active'] and toggle.text().split('\t')[0]=='녹화'
    finally:shell.cleanup()


def test_target_label_follows_selection(app,tmp_path):
    from legamer.ui.app import TrayApp
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop()
    try:
        shell.action('save');assert shell.menu.windows.title()=='게임·오디오 창 추적: 최상단 창 (자동)'
        shell.action('pick');shell.menu.windows.actions()[3].trigger()
        assert shell.state['target_kind']=='monitor' and shell.state['tracking_mode']=='window' and shell.menu.windows.title()=='게임·오디오 창 추적: 데모 창 · 실제 녹화 없음'
        shell.menu.windows.actions()[0].trigger();assert shell.state['target_kind']=='monitor' and shell.menu.windows.title()=='게임·오디오 창 추적: 최상단 창 (자동)'
    finally:shell.cleanup()


def test_controller_records_leftmost_monitor_without_a_window(tmp_path):
    c=FakeClock();monitors=FakeMonitors(c)
    ctrl=SessionController(tmp_path,backend=None,monitor_backend=monitors,clock_factory=lambda:c)
    assert ctrl.snapshot()['target_kind']=='monitor'
    ctrl.start();assert ctrl.session.hwnd==LEFT.handle and ctrl.snapshot()['capture']==(LEFT.handle,os.getpid())
    for _ in range(3):ctrl.poll();c.t+=50_000_000;assert ctrl.status==TrayStatus.RECORDING   # no focus gating
    ctrl.stop();episodes=list_episodes(tmp_path);assert len(episodes)==1 and monitors.captures==3
    marker=pq.read_table(tmp_path/'meta'/'episodes'/f'{episodes[0]}.parquet').to_pylist()[0]
    capture=json.loads(marker['capture_json'])
    assert marker['source_kind']=='window_capture' and capture['capture_target']=='monitor' and 'hwnd' not in capture
    assert capture['monitor']==dict(left=-1280,top=-200,width=1280,height=1024)
    signals=pq.read_table(tmp_path/'signals'/f'{episodes[0]}.parquet').to_pylist()
    assert signals and not any(r['loss_mask'] for r in signals)   # screen-only: never expert labels
    assert ReplayEnv(tmp_path,episodes[0]).validate()['frame_count']==3
    journal=next((tmp_path/'sessions').glob('*.jsonl')).read_text(encoding='utf-8')
    assert '"capture_target": "monitor"' in journal


def test_monitor_removed_drops_and_selected_window_remains_metadata_only(tmp_path):
    from test_step3 import FakeBackend
    c=FakeClock();monitors=FakeMonitors(c);ctrl=SessionController(tmp_path,backend=FakeBackend(c),monitor_backend=monitors,clock_factory=lambda:c)
    ctrl.start();ctrl.poll();monitors.rows=[PRIMARY];c.t+=50_000_000;ctrl.poll()
    assert ctrl.status==TrayStatus.PAUSED_FOCUS and ctrl.session.drop_count==1
    ctrl.stop()
    ctrl.select_target(123);assert ctrl.target_kind=='window';c.t+=50_000_000;ctrl.start();ctrl.poll()
    assert ctrl.session.hwnd==PRIMARY.handle and ctrl.snapshot()['tracking_pid']==42 and ctrl.status==TrayStatus.RECORDING
    with pytest.raises(RuntimeError):ctrl.select_monitor()
    ctrl.stop();ctrl.select_monitor();assert ctrl.target_kind=='monitor' and ctrl.target is None


def test_black_frames_drop_and_show_one_tooltip_line(app,tmp_path):
    from legamer.capture.monitor import reject_black,BlackFrameError,BLACK_MAX
    from legamer.ui.state import BLACK_NOTICE
    from legamer.ui.app import TrayApp
    with pytest.raises(BlackFrameError):reject_black(np.zeros((3,256,256),np.uint8))
    dim=np.zeros((3,256,256),np.uint8);dim[1,5,5]=BLACK_MAX+1;assert reject_black(dim) is dim   # one lit pixel is enough
    c=FakeClock();monitors=FakeMonitors(c);black=[True]
    def capture(state):
        monitors.captures+=1;c.t+=1000;return reject_black(np.zeros((3,256,256),np.uint8) if black[0] else np.full((3,256,256),90,np.uint8))
    monitors.capture_client=capture
    ctrl=SessionController(tmp_path/'out',monitor_backend=monitors,clock_factory=lambda:c);ctrl.start()
    for _ in range(3):ctrl.poll();c.t+=50_000_000
    assert ctrl.status==TrayStatus.PAUSED_FOCUS and ctrl.session.drop_count==3 and ctrl.snapshot()['notice']==BLACK_NOTICE
    journal=next((tmp_path/'out'/'sessions').glob('*.jsonl')).read_text(encoding='utf-8')
    assert '"reason": "capture_failed_black"' in journal  # First drop is immediately durable.
    black[0]=False;ctrl.poll();assert ctrl.status==TrayStatus.RECORDING and ctrl.snapshot()['notice']==BLACK_NOTICE   # kept for this session
    shell=TrayApp(tmp_path/'tray',demo=True);shell.demo_timer.stop()
    try:
        shell.apply_state(ctrl.snapshot());assert shell.tray.toolTip().count(BLACK_NOTICE)==1
        journal_path = ctrl.session.journal_path
        ctrl.stop()
        rows = [json.loads(line) for line in journal_path.read_text(encoding='utf8').splitlines()]
        assert sum(row['count'] for row in rows
                   if row['kind'] == 'drop' and row.get('reason') == 'capture_failed_black') == 3
        c.t+=50_000_000;ctrl.start();shell.apply_state(ctrl.snapshot());assert BLACK_NOTICE not in shell.tray.toolTip()
    finally:ctrl.stop();shell.cleanup()


CHILD_EXCLUSION=r'''
import json,os,sys,time
from PySide6.QtWidgets import QApplication
app=QApplication([])
from legamer.capture.monitor import MonitorBackend,leftmost_monitor
from legamer.ui.border import CaptureBorder,BORDER_COLOR
from legamer.ui.input_hud import InputOverlay
from legamer.ui.state import InputHudState
from legamer.ui.icons import ACCENT
from PySide6.QtGui import QColor
import numpy as np
backend=MonitorBackend();m=leftmost_monitor(backend.monitors())
area=(m.left+m.width//4,m.top+m.height//4,m.width//2,m.height//2)   # inner rect: the edges sit on ordinary desktop content
def rgb(name):c=QColor(name);return np.array([c.red(),c.green(),c.blue()])
def share(image,rect,colour):
    x,y,w,h=rect;crop=np.asarray(image)[y-m.top:y-m.top+h,x-m.left:x-m.left+w].astype(int)
    return float((np.abs(crop-colour).max(axis=2)<=12).mean())
def edge(x,y,w,h):return (x,y,w,3)   # the top 3 px row of the frame
def look(protected):
    border=CaptureBorder();border.set_area(area);state=InputHudState();hud=InputOverlay(state)
    for key in ('W','A','S','D','LShift','Space','LMB','RMB'):state.press(key)
    if protected:assert border.show_protected() and hud.show_protected(),(border.protection_error,hud.protection_error)
    else:border.anchor();border.show();hud.anchor();hud.show()
    for _ in range(20):app.processEvents();time.sleep(.02)
    hud_rect=hud.geometry();image=backend.grab(backend.status(m.handle))
    inside=m.left<=hud_rect.x() and hud_rect.right()<m.right and m.top<=hud_rect.y() and hud_rect.bottom()<m.bottom
    result=dict(border=share(image,edge(*area),rgb(BORDER_COLOR)),
        hud=share(image,(hud_rect.x(),hud_rect.y(),hud_rect.width(),hud_rect.height()),rgb(ACCENT)) if inside else None)
    border.close();hud.timer.stop();hud.close();app.processEvents();return result
print(json.dumps(dict(protected=look(True),unprotected=look(False))))
'''


@pytest.mark.skipif(os.name!='nt',reason='needs a Windows desktop')
def test_real_gdi_capture_leaves_out_protected_border_and_hud():
    """Real windows on the left monitor, real BitBlt: protected border/HUD absent, the same windows unprotected present. No input is sent."""
    env={k:v for k,v in os.environ.items() if k not in ('QT_QPA_PLATFORM','LEGAMER_TEST_NO_OS_INPUT')}
    env['PYTHONPATH']=str(REPO/'src')
    r=subprocess.run([sys.executable,'-c',CHILD_EXCLUSION],capture_output=True,timeout=60,env=env)
    if r.returncode and b'could not connect to display' in r.stderr:pytest.skip('no interactive desktop')
    assert r.returncode==0,r.stderr.decode('utf-8','replace')
    seen=json.loads(r.stdout.decode().strip().splitlines()[-1]);print(seen)
    assert seen['protected']['border']<.05 and seen['unprotected']['border']>.9
    if seen['protected']['hud'] is not None:   # HUD sits on the primary screen; measured only when that is the left monitor
        assert seen['protected']['hud']<.002 and seen['unprotected']['hud']>.01


def test_capture_area_per_target():
    from legamer.ui.border import capture_area
    c=FakeClock();monitors=FakeMonitors(c)
    assert capture_area(dict(target_kind='monitor'),FakeWindows(),monitors)==(-1280,-200,1280,1024)
    assert capture_area(dict(target_kind='window',target=5),FakeWindows(),monitors)==(100,50,640,480)   # shown even when unfocused
    class Gone:
        def status(self,hwnd):return WindowState(hwnd,0,valid=False)
    assert capture_area(dict(target_kind='window',target=5),Gone(),monitors) is None


def test_hover_hold_rules():
    from PySide6.QtCore import QRect,QPoint
    from legamer.ui.border import HoverHold,HOLD_NS
    hold=HoverHold();icon=QRect(100,100,24,24)
    assert hold.wanted(0,icon,QPoint(110,110),False)
    assert hold.wanted(HOLD_NS-1,icon,QPoint(0,0),False) and not hold.wanted(HOLD_NS,icon,QPoint(0,0),False)
    assert not hold.wanted(10*HOLD_NS,QRect(),QPoint(0,0),False)   # overflow flyout: empty icon rect never hovers
    assert hold.wanted(20*HOLD_NS,QRect(),QPoint(0,0),True)        # but an open menu still shows the border


def test_border_shows_on_hover_or_menu_and_hides_after(app,tmp_path):
    from PySide6.QtCore import QRect,QPoint
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import TrayApp
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    shell.apply_state(dict(shell.state,active=False,status='idle'))  # Hover-only path while not recording.
    cursor=[QPoint(500,500)];icon=[QRect(480,480,32,32)]
    shell.icon_rect=lambda:icon[0];shell.cursor_pos=lambda:cursor[0]
    try:
        shell.border_tick();assert shell.border.isVisible()
        screen=min(QApplication.screens(),key=lambda s:s.geometry().x()).geometry()
        assert shell.border.geometry()==screen and shell.border.area==(screen.x(),screen.y(),screen.width(),screen.height())
        cursor[0]=QPoint(0,0);shell.border_tick();assert shell.border.isVisible()   # held for 0.5 s
        shell.hover.until=0;shell.border_tick();assert not shell.border.isVisible()
        icon[0]=QRect();cursor[0]=QPoint(0,0);shell.border_tick();assert not shell.border.isVisible()   # invalid geometry: no hover
        shell.menu.popup(QPoint(10,10));QApplication.processEvents();shell.border_tick();assert shell.border.isVisible(), (shell.menu.isVisible(),shell.state,shell.border_error,shell.hover.until)
        shell.menu.hide();shell.hover.until=0;shell.border_tick();assert not shell.border.isVisible()
        shell.apply_state(dict(shell.state,active=True,status='recording'))
        shell.border_protection_error('test refusal');shell.menu.popup(QPoint(10,10));shell.border_tick()
        assert not shell.border.isVisible() and '캡처 영역 테두리 숨김' in shell.tray.toolTip()
        assert shell.input_hud.isVisible() and not shell.hud_failed   # only the border is withdrawn
        shell.menu.hide()
    finally:shell.cleanup()


def test_second_tray_launch_is_refused():
    from legamer.ui.native import single_instance
    import ctypes as C
    held=single_instance();owned=held is not None   # None: a real tray is already running, which holds it for us
    try:
        assert single_instance() is None   # same name again is refused
        r=subprocess.run([sys.executable,'-I','-B',str(REPO/'scripts/legamer_tray.py'),'--output-dir',os.devnull],capture_output=True,timeout=30)
        assert r.returncode==3 and 'already running' in r.stderr.decode('utf-8','replace')
    finally:
        if owned:C.WinDLL('kernel32').CloseHandle(held)


@pytest.mark.skipif(os.name!='nt' or not os.environ.get('LEGAMER_FFMPEG'),reason='needs Windows desktop and FFmpeg')
def test_real_left_monitor_capture_writes_a_segment(tmp_path):
    from legamer.capture.monitor import MonitorBackend
    from legamer.capture.backend import QPCClock
    from legamer.ui.session import MonitorCaptureSession
    backend=MonitorBackend();monitor=leftmost_monitor(backend.monitors());clock=QPCClock()
    session=MonitorCaptureSession(tmp_path,monitor.handle,backend=backend,clock=clock)
    start=time.perf_counter();accepted=0
    try:
        while time.perf_counter()-start<1.5:
            tick=time.perf_counter();accepted+=bool(session.poll());time.sleep(max(0,.05-(time.perf_counter()-tick)))
    finally:session.close()
    fps=accepted/(time.perf_counter()-start);print(f'monitor {monitor.width}x{monitor.height} at ({monitor.left},{monitor.top}): {accepted} frames, {fps:.1f} fps')
    episodes=list_episodes(tmp_path);assert len(episodes)==1 and accepted>=10
    assert ReplayEnv(tmp_path,episodes[0]).validate()['frame_count']==accepted
