"""Automatic metadata target fallback; never real capture/hooks."""
import os,json,hashlib
from dataclasses import replace
from pathlib import Path
import pytest
from legamer.capture.backend import Win32Backend,ForegroundWindow,WindowState
from test_monitor_tracking import setup
from test_active_window_target import frames,finish

def native_rows():
    backend=Win32Backend.__new__(Win32Backend)
    names={1:'explorer.exe',2:'game.exe',3:'browser.exe',4:'minimized.exe',5:'tiny.exe'}
    backend.process_name=lambda pid:names.get(pid,'own.exe')
    def row(h,p,x=0,**kw):return dict(hwnd=h,pid=p,title=str(h),client_rect=(320,240,x,0),visible=True,minimized=False)|kw
    backend.list_windows=lambda:[row(9,os.getpid()),row(1,1),row(4,4,minimized=True),
        row(5,5,client_rect=(1,1,0,0)),row(3,3,1920),row(2,2)]
    return backend

def test_native_topmost_filters_and_monitor_preference():
    b=native_rows();assert b.topmost_window().state.pid==3
    assert b.topmost_window(monitor_rect=(0,0,1280,720)).state.pid==2
    # Metadata candidate is deliberately not admitted for window-client video.
    assert b.topmost_window().state.rejection(3)=='focus_lost'
    b.list_windows=lambda:[];assert b.topmost_window() is None

@pytest.mark.parametrize('foreground',[None,800,801])
def test_topmost_behind_tray_is_tracked_without_changing_video(tmp_path,foreground):
    ctrl,clock,win,monitor=setup(tmp_path);win.current=foreground
    behind=ForegroundWindow(replace(win.rows[123],foreground=False),'Game A','topmost')
    win.topmost_window=lambda **kw:behind
    try:
        ctrl.start();frames(ctrl,clock)
        assert ctrl.tracking_pid==42 and ctrl.feedback_root==tmp_path/'game-a'
        assert ctrl.session.backend is monitor and ctrl.snapshot()['status']=='recording'
        assert ctrl.snapshot()['target_kind']=='monitor'
    finally:finish(ctrl)

def test_selected_then_topmost_then_monitor_priority(tmp_path):
    ctrl,clock,win,monitor=setup(tmp_path);win.current=123;ctrl.select_target(123)
    def behind(**kw):return ForegroundWindow(replace(win.rows[456],foreground=False),'Game B','topmost')
    win.topmost_window=behind
    try:
        ctrl.start();frames(ctrl,clock);assert ctrl.tracking_pid==42
        win.rows[123]=replace(win.rows[123],valid=False);win.current=None
        ctrl.poll();clock.t+=400_000_000;ctrl.poll();assert ctrl.tracking_pid==84
        win.topmost_window=lambda **kw:None
        ctrl.poll();clock.t+=400_000_000;ctrl.poll()
        state=ctrl.snapshot()
        assert state['tracking_pid'] is None and state['tracked_target_label']=='모니터 전체'
        assert state['active'] and state['status']=='recording' and not state['error']
        assert ctrl.session.backend is monitor
    finally:finish(ctrl)

def test_live_schema_copy_accepts_correct_profile_and_reports_wrong_command(tmp_path):
    # Original user data is read-only; construct and close against a temporary
    # metadata copy without polling video or starting any input/audio device.
    from legamer.capture.session import CaptureSession
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.core.action_v2 import MotionSpec
    from legamer.core.deployment import DeploymentContract
    from test_step3 import FakeClock
    from test_step5_monitor_target import FakeMonitors
    src=Path('E:/datasets/legamer_ui/chrome/meta/info.json')
    if not src.exists():pytest.skip('local recording metadata absent')
    data=src.read_bytes();before=hashlib.sha256(data).hexdigest()
    info=tmp_path/'meta/info.json';info.parent.mkdir();info.write_bytes(data)
    clock=FakeClock();backend=FakeMonitors(clock);backend.spatial_recipe='aspect-letterbox-448x768-v1'
    with pytest.raises(ValueError,match='stored action-v2.*requested action-v1'):
        CaptureSession(tmp_path,11,backend=backend,clock=clock)
    motion=MotionSpec(axis_range=(768.,768.))
    contract=DeploymentContract.for_capture('monitor',frame_size=(448,768),spatial_recipe=backend.spatial_recipe,motion=motion)
    observer=BufferedInputObserver(11,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format='action-v2')
    session=CaptureSession(tmp_path,11,backend=backend,clock=clock,observer=observer,action_format='action-v2',motion=motion,deployment_contract=contract.to_dict(),goal_source='user')
    session.close()
    assert hashlib.sha256(src.read_bytes()).hexdigest()==before
    assert info.read_bytes()==data


@pytest.mark.parametrize('field,value',[
    ('ex_style',0x80),('ex_style',0x08000000),('ex_style',0x20),
    ('cloaked',True),('cloaked',None),('ex_style',None)])
def test_topmost_rejects_overlay_cloaked_or_unknown_attributes(field,value):
    b=native_rows();rows=b.list_windows()
    rows[-2][field]=value  # browser is the first otherwise-eligible candidate
    b.list_windows=lambda:rows
    assert b.topmost_window().state.pid==2

@pytest.mark.parametrize('style',[0x08,0x00080000])
def test_topmost_or_layered_style_alone_does_not_exclude_real_apps(style):
    b=native_rows();rows=b.list_windows();rows[-2]['ex_style']=style
    b.list_windows=lambda:rows
    assert b.topmost_window().state.pid==3

@pytest.mark.parametrize('hr,style_error,expected_cloak,expected_style',[
    (0,0,True,0),(0,5,True,None),(-1,0,None,0)])
def test_native_enumeration_records_filter_attributes_and_skips_own_title(hr,style_error,expected_cloak,expected_style):
    from types import SimpleNamespace
    import ctypes as C
    b=Win32Backend.__new__(Win32Backend)
    def title_length(hwnd):assert hwnd!=9;return 4
    def title(hwnd,buffer,size):buffer.value='Game';return 4
    def enum(callback,param):callback(9,param);callback(2,param);return True
    def owner(hwnd,code):assert code==4;return 77
    b.u=SimpleNamespace(GetWindowTextLengthW=title_length,GetWindowTextW=title,EnumWindows=enum,GetWindow=owner)
    b.callback_type=lambda fn:fn
    b.status=lambda hwnd:WindowState(hwnd,os.getpid() if hwnd==9 else 42,width=320,height=240)
    def style(hwnd,index):assert index==-20;C.set_last_error(style_error);return 0
    b.get_ex_style=style
    def cloak(hwnd,attribute,ptr,size):assert attribute==14 and size==4;ptr._obj.value=1;return hr
    b.dwm=SimpleNamespace(DwmGetWindowAttribute=cloak)
    rows=b.list_windows()
    assert len(rows)==1 and rows[0]['cloaked'] is expected_cloak and rows[0]['ex_style']==expected_style and rows[0]['owner']==77


@pytest.mark.parametrize('owner,style,expected',[(55,0x08,2),(55,0x40008,3),(55,0x40080,3),(None,0x08,2)])
def test_topmost_owned_card_is_skipped_but_appwindow_override_is_allowed(owner,style,expected):
    b=native_rows();rows=b.list_windows();rows[-2].update(owner=owner,ex_style=style)
    b.list_windows=lambda:rows
    assert b.topmost_window().state.pid==expected

@pytest.mark.parametrize('owner,style,allowed',[(55,0x08,False),(55,0x40008,True),(0,0,True)])
def test_foreground_uses_same_app_window_rule(owner,style,allowed):
    from types import SimpleNamespace
    b=Win32Backend.__new__(Win32Backend)
    b.status=lambda hwnd:WindowState(hwnd,42,width=320,height=240)
    b.process_name=lambda pid:'app.exe'
    b._tracking_attributes=lambda hwnd:dict(owner=owner,ex_style=style,cloaked=False)
    def text(hwnd,out,size):out.value='Game';return 4
    b.u=SimpleNamespace(GetForegroundWindow=lambda:123,GetClassNameW=text,GetWindowTextW=text)
    assert (b.foreground_window() is not None)==allowed

def test_name_fallback_cannot_resurrect_an_ineligible_owned_foreground():
    b=native_rows();b.foreground_window=lambda:None
    rows=b.list_windows();rows[-2].update(owner=99,ex_style=0x08);b.list_windows=lambda:rows
    assert b.foreground_process_name()=='game.exe'
