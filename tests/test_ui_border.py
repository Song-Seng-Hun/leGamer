"""Offscreen state/protection tests; no desktop capture or input injection."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
from types import SimpleNamespace
import pytest
from PySide6.QtCore import QRect,QPoint
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope='module')
def app():return QApplication.instance() or QApplication([])


@pytest.fixture
def tray(app,tmp_path):
    from legamer.ui.app import TrayApp
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    shell.icon_rect=lambda:QRect();shell.cursor_pos=lambda:QPoint(0,0);shell.menu.hide();shell.hover.until=0
    yield shell
    shell.cleanup()
    QApplication.processEvents()  # Finish queued hide/activation events before another popup test.


@pytest.mark.parametrize('status,active,visible',[
    ('recording',True,True),('executing',True,True),('idle',False,False),
    ('paused_focus',True,False),('recording',False,False),('executing',False,False)])
def test_active_recording_and_execution_border_without_hover(tray,status,active,visible):
    tray.apply_state(dict(tray.state,status=status,active=active,black_frame_active=False))
    tray.border_tick();assert tray.border.isVisible() is visible


def test_warning_and_protection_or_missing_area(tray):
    tray.apply_state(dict(tray.state,status='recording',active=True,black_frame_active=True))
    tray.border_tick();assert tray.border.isVisible() and tray.border.warning
    tray.state['black_frame_active']=False;tray.border_tick();assert tray.border.isVisible() and not tray.border.warning
    tray.border_error='denied';tray.border_tick();assert not tray.border.isVisible()
    tray.border_error='';tray.current_area=lambda:None;tray.border_tick();assert not tray.border.isVisible()


def clean(hud):
    hud.close()
    for overlay in (*hud.overlays,hud.border):overlay.timer.stop();overlay.close()
    QApplication.processEvents()


def test_inference_custom_area_and_screen_fallback(app):
    from legamer.ui.inference_hud import InferenceHUD
    for area in ((-400,20,320,180),None):
        hud=InferenceHUD(area=area)
        try:
            hud.show();assert hud.border in hud.overlays and hud.border.isVisible()
            assert hud.border.geometry()==(QRect(*area) if area is not None else hud.border.screen_rect())
            hud.close();assert not any(w.isVisible() for w in hud.overlays)
        finally:clean(hud)


def test_border_specific_protection_failure_hides_every_overlay(app,monkeypatch):
    from legamer.ui.inference_hud import InferenceHUD
    class Protection:
        calls=0
        def apply(self,hwnd):
            self.calls+=1
            return SimpleNamespace(ok=self.calls!=4,reason='border denied' if self.calls==4 else '')
    monkeypatch.delenv('QT_QPA_PLATFORM',raising=False)
    monkeypatch.setattr('legamer.ui.hud.native_allowed',lambda:True)
    protection=Protection();hud=InferenceHUD(protection=protection)
    try:
        with pytest.raises(RuntimeError,match='border denied'):hud.show()
        assert protection.calls==4 and not any(w.isVisible() for w in hud.overlays)
    finally:clean(hud)


def test_inference_border_optout_never_shows_or_protects_it(app,monkeypatch):
    from legamer.ui.inference_hud import InferenceHUD
    hud=InferenceHUD(show_border=False)
    monkeypatch.setattr(hud.border,'show_protected',lambda:pytest.fail('disabled border must not show'))
    try:
        hud.show();assert hud.border not in hud.overlays and not hud.border.isVisible()
        assert all(w.isVisible() for w in hud.overlays)
    finally:clean(hud)


@pytest.mark.parametrize('kind',['stopped','error','deadman'])
def test_runtime_terminal_event_hides_inference_border(app,kind):
    from legamer.ui.inference_hud import InferenceHUD
    hud=InferenceHUD()
    try:
        hud.show();hud.feed(dict(kind=kind));assert not hud.border.isVisible()
    finally:clean(hud)


@pytest.mark.parametrize('area',[(0,0,0,100),(0,0,1.5,100),(0,0,True,100),(0,1,2)])
def test_invalid_explicit_area_refused_before_show(app,area):
    from legamer.ui.inference_hud import InferenceHUD
    with pytest.raises(ValueError,match='area'):InferenceHUD(area=area)


def test_runtime_area_resolution_binding_order_and_missing_metadata(app,monkeypatch):
    from legamer.ui.inference_hud import inference_area
    runtime=SimpleNamespace(specs=dict(capture=SimpleNamespace(kwargs={}),actuator=SimpleNamespace(kwargs=dict(binding=dict(geometry=(640,480,-900,30))))))
    assert inference_area(runtime)==(-900,30,640,480)
    runtime.specs={};assert inference_area(runtime) is None


@pytest.mark.skipif(os.name!='nt',reason='Win32 target geometry')
def test_runtime_area_uses_valid_selected_hwnd_without_input(app,monkeypatch):
    from legamer.ui.inference_hud import inference_area
    from legamer.capture.backend import WindowState
    status=WindowState(12,34,width=800,height=600,origin_x=-800,origin_y=10)
    monkeypatch.setattr('legamer.capture.backend.Win32Backend',lambda **kw:SimpleNamespace(status=lambda hwnd:status))
    runtime=SimpleNamespace(specs={'capture':SimpleNamespace(kwargs=dict(hwnd=12,pid=34))})
    assert inference_area(runtime)==(-800,10,800,600)
    runtime.specs['capture'].kwargs['pid']=99;assert inference_area(runtime) is None



def test_inference_hud_coalesces_only_snapshot_display(app,monkeypatch):
    import threading
    from legamer.ui import inference_hud as mod
    from legamer.core.codec import CHANNELS

    def snapshot(sample,key):
        return dict(kind='snapshot',sampled_ns=sample,held=[k==key for k in CHANNELS],
                    motion=(sample,0),action_format='action-v1')

    snapshots=[snapshot(i,'A' if i<64 else 'B') for i in range(1,65)]
    first=[*snapshots,dict(kind='talk',text='first',at_ns=100),snapshot(63,'C'),
           dict(kind='plan'),dict(kind='talk',text='second',at_ns=101)]
    last=[snapshot(65,'C'),dict(kind='error'),snapshot(66,'D'),
          dict(kind='closed',cleanup_confirmed=True)]
    applied=[];hud_events=[];listener_events=[]
    class TrackingHUD(mod.InferenceHUD):
        def __init__(self,**options):
            super().__init__(**options)
            set_pressed=self.inputs.set_pressed
            def apply(keys,stamp):
                applied.append((keys,stamp))
                set_pressed(keys,stamp)
            monkeypatch.setattr(self.inputs,'set_pressed',apply)

        def feed(self,event):
            hud_events.append(event['kind'])
            super().feed(event)

    class Runtime:
        stop_event=threading.Event()
        processes={}
        def __init__(self):
            self.event_listener=listener_events.append
            self.batches=iter((first,last))
        def _drain(self):
            for event in next(self.batches):
                self.event_listener(event)
                if event['kind']=='closed':self.stop_event.set()
        def stop(self):return 'stopped'

    monkeypatch.setattr(mod,'InferenceHUD',TrackingHUD)
    runtime=Runtime()
    assert mod.run_inference_hud(runtime,1)=='stopped'
    assert applied==[({'B'},64)]
    assert hud_events==['talk','plan','talk','snapshot','error','closed']
    assert listener_events==first+last
    assert runtime.event_listener==listener_events.append
