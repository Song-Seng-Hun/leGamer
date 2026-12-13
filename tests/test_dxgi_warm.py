"""Monitor preparation must never acquire a frame or retain superseded sources."""
import os
from types import SimpleNamespace
import numpy as np
import pytest
from legamer.capture.backend import WindowState
from legamer.capture.modern import ModernCaptureBackend
from legamer.capture.monitor import MonitorInfo


@pytest.mark.parametrize('changed', [
    MonitorInfo(2, 0, 0, 768, 448),
    MonitorInfo(1, -16, -8, 752, 440),
    MonitorInfo(1, 0, 0, 800, 450),
])
def test_idle_prepare_reuse_invalidate_and_rebind(changed):
    monitors=[MonitorInfo(1,0,0,768,448)]
    owners=[]
    def status(handle):
        m=monitors[0]
        return WindowState(handle,os.getpid(),width=m.width,height=m.height,origin_x=m.left,origin_y=m.top)
    class Source:
        def __init__(self):
            self.reads=0
            self.closed=False
        def grab(self,state):
            assert not self.closed
            self.reads+=1
            return np.full((3,state.height,state.width),42,np.uint8)
        def close(self):
            self.closed=True
    def factory(*a,**kw):
        assert not any(not source.closed for source in owners)
        owners.append(Source())
        return owners[-1]
    b=ModernCaptureBackend(SimpleNamespace(monitors=lambda:monitors.copy(),status=status),target_kind='monitor',source_factory=factory)
    try:
        assert b.needs_dxgi_setup(monitors[0])
        assert b.prepare_idle_monitor() and b.prepare_idle_monitor()
        assert not b.needs_dxgi_setup(monitors[0])
        assert len(owners)==1 and owners[0].reads==0
        b.invalidate_idle_monitor()  # same topology, display mode event
        assert owners[0].closed and b.prepare_idle_monitor()
        monitors[0] = changed
        assert b.needs_dxgi_setup(monitors[0])
        assert b.prepare_idle_monitor() and owners[1].closed
        assert len(owners)==3 and all(o.reads==0 for o in owners)
        assert not b.needs_dxgi_setup(changed)
        assert b.capture_client(status(changed.handle)).shape==(3,448,768)
        assert len(owners)==3 and owners[-1].reads==1
        b.invalidate_idle_monitor()
        assert not owners[-1].closed  # active video owns the issued handle
    finally:b.close()
    assert all(o.closed for o in owners)


@pytest.mark.parametrize('closed', [False, True])
def test_expired_warm_session_reopens_once_before_fallback(closed):
    m=MonitorInfo(1,0,0,768,448)
    state=WindowState(1,os.getpid(),width=768,height=448)
    created=[]
    class Source:
        closed=False
        def grab(self,_):
            if self is created[0]:raise RuntimeError('DXGI access lost')
            return np.full((3,448,768),42,np.uint8)
        def close(self):self.closed=True
    def factory(*a,**kw):
        created.append(Source())
        return created[-1]
    b=ModernCaptureBackend(SimpleNamespace(monitors=lambda:[m],status=lambda _:state),target_kind='monitor',source_factory=factory)
    try:
        assert b.prepare_idle_monitor()
        created[0].closed = closed
        assert b.needs_dxgi_setup(m) == closed
        assert b.capture_client(state).shape==(3,448,768)
        assert len(created)==2 and created[0].closed and b.backend_name=='dxgi'
    finally:b.close()

def test_tray_only_prepares_when_ready_and_idle(tmp_path,monkeypatch):
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import IoWorker
    from legamer.ui.state import SessionController, TrayStatus
    app=QApplication.instance() or QApplication([])
    calls=[]
    backend=SimpleNamespace(prepare_idle_monitor=lambda:calls.append('prepare'),
                            invalidate_idle_monitor=lambda:calls.append('invalidate'))
    ctrl=SessionController(tmp_path,monitor_backend=backend)
    worker=IoWorker(ctrl)
    monkeypatch.setenv('LEGAMER_CAPTURE_PROFILE','1')
    monkeypatch.setenv('LEGAMER_PROFILE_COLD_DXGI','1')
    worker.tick()
    assert calls==[]
    worker.prepared=True
    worker.tick()
    assert calls==[]  # Profiling the cold path must leave source creation to Record.
    monkeypatch.delenv('LEGAMER_PROFILE_COLD_DXGI')
    worker.tick()
    assert calls==['prepare']
    worker.command('display_changed',None)
    assert calls==['prepare','invalidate']
    worker.next_monitor_prepare=0
    ctrl.status=TrayStatus.RECORDING
    ctrl.poll=lambda:None
    worker.tick()
    assert calls==['prepare','invalidate']
