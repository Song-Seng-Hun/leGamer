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

def test_wgc_idle_source_starts_only_on_record_and_is_bound_to_same_window():
    from dataclasses import replace
    import threading

    state=WindowState(12,42,width=768,height=448)
    owners=[]
    class Source:
        def __init__(self,*,defer_start):
            assert defer_start
            self.started=threading.Event()
            self.closed=False
            self.reads=0
        def start_window(self):
            assert not self.closed
            self.started.set()
        def grab(self,state):
            assert self.started.is_set() and not self.closed
            self.reads+=1
            return np.full((3,state.height,state.width),42,np.uint8)
        def close(self):self.closed=True
    def factory(_,*,target_kind,defer_start):
        assert target_kind=='window'
        owner=Source(defer_start=defer_start)
        owners.append(owner)
        return owner

    backend=ModernCaptureBackend(SimpleNamespace(status=lambda _:state),source_factory=factory)
    try:
        assert backend.prepare_idle_window(state) and backend.prepare_idle_window(state)
        assert len(owners)==1 and not owners[0].started.is_set() and owners[0].reads==0
        with backend.activate_window_at_record(state) as adopt:
            assert owners[0].started.wait(1)
            adopt(replace(state,hwnd=13),None)
        assert owners[0].closed and backend.source is None and owners[0].reads==0

        assert backend.prepare_idle_window(state)
        backend.invalidate_idle_window()
        assert owners[1].closed and not owners[1].started.is_set()
        with backend.activate_window_at_record(state) as adopt:
            assert owners[2].started.wait(1) and owners[2].reads==0
            adopt(state,None)
        assert backend.source is owners[2] and backend.backend_name=='wgc'
        assert backend.capture_client(state).shape==(3,448,768) and owners[2].reads==1
    finally:backend.close()
    assert all(owner.closed for owner in owners)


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



def test_active_dxgi_retries_on_same_monitor_with_bounded_fallback(tmp_path,monkeypatch):
    import json
    from legamer.capture import modern
    from legamer.core.recording_profile import RecordingProfile, profile_scope

    monitor=MonitorInfo(1,0,0,768,448)
    state=WindowState(1,os.getpid(),width=768,height=448)
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(modern,'time',SimpleNamespace(monotonic=lambda:clock.now))
    sources=[]
    attempts=[]
    gdi=np.full((3,448,768),42,np.uint8)
    native=np.full((3,448,768),123,np.uint8)
    class Source:
        closed=False
        def __init__(self,result):self.result=result
        def grab(self,_):
            assert not self.closed
            if self.result is not None:raise self.result
            return native
        def close(self):self.closed=True

    def factory(selected,*,target_kind,monitor_index):
        assert selected==state and target_kind=='monitor' and monitor_index==1
        assert all(source.closed for source in sources)
        attempts.append(clock.now)
        if len(attempts)==2:raise OSError('output unavailable')
        result={
            1:OSError('DXGI access lost'),
            3:modern.CapturePending('awaiting first frame'),
        }.get(len(attempts))
        sources.append(Source(result))
        return sources[-1]

    metadata=SimpleNamespace(monitors=lambda:[monitor],status=lambda _:state,capture_client=lambda _:gdi)
    backend=ModernCaptureBackend(metadata,target_kind='monitor',source_factory=factory)
    profile=RecordingProfile(tmp_path/'profile.json')
    try:
        with profile_scope(profile):
            for now in (0.,.5,1.,2.,3.,3.5,4.,6.,7.99):
                clock.now=now
                assert np.all(backend.capture_client(state)==42)
                assert backend.backend_name=='gdi'
            assert attempts==[0.,1.,3.]
            assert sources[-1].closed
            clock.now=8.
            assert np.all(backend.capture_client(state)==123)
            assert backend.backend_name=='dxgi' and not backend.fallback_reason
            sources[-1].result=OSError('another device reset')
            clock.now=9.
            assert np.all(backend.capture_client(state)==42)
            clock.now=10.
            assert np.all(backend.capture_client(state)==123)
            assert attempts==[0.,1.,3.,8.,10.]
    finally:backend.close()
    assert all(source.closed for source in sources)
    profile.save(drop_count=0,complete=True)
    transitions=json.loads(profile.path.read_text())['timing_trace']['capture_transitions']
    assert [event for _,event,_ in transitions]==[
        'dxgi_read_failed','dxgi_retry','dxgi_open_failed','dxgi_retry',
        'dxgi_first_frame_failed','dxgi_retry','dxgi_recovered',
        'dxgi_read_failed','dxgi_retry','dxgi_recovered',
    ]
    assert 'DXGI access lost' in transitions[0][2]
