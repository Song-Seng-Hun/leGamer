"""Static-frame/pixel and recording timer regressions; no native capture/input."""
import sys,threading
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from legamer.capture import modern
from legamer.capture.backend import WindowState
from legamer.capture.monitor import BlackFrameError
from legamer.core.vision_geometry import LetterboxTransform
from test_perf_freewins import source


def setup_backend(kind,raw,state=None):
    state=state or WindowState(123,42,width=raw.shape[1],height=raw.shape[0])
    obj=source(raw,state);obj.target_kind=kind;timeouts=[];updates=[raw.copy()]
    if kind=='window':obj._on_frame_arrived(SimpleNamespace(frame_buffer=raw),None)
    else:
        def acquire(**kw):
            timeouts.append(kw['timeout_ms']);image=updates.pop(0) if updates else None
            return SimpleNamespace(to_bgr=lambda:image) if image is not None else None
        obj.capture=SimpleNamespace(acquire_frame=acquire)
    meta=SimpleNamespace(status=lambda h:state,monitors=lambda:[SimpleNamespace(handle=state.hwnd)],capture_client=lambda s:np.full((3,448,768),99,np.uint8))
    backend=modern.ModernCaptureBackend(meta,target_kind=kind,source_factory=lambda *a,**kw:obj)
    return backend,obj,meta,state,updates,timeouts


@pytest.mark.parametrize('kind',['window','monitor'])
def test_static_cache_skips_resize_and_color_but_polls_dxgi_and_owns_output(monkeypatch,kind):
    monkeypatch.setenv('LEGAMER_NO_NATIVE_VISION','1')  # Characterize supported Python-only installations.
    raw=np.random.default_rng(5).integers(16,256,(48,64,4),dtype=np.uint8)
    backend,obj,meta,state,updates,timeouts=setup_backend(kind,raw)
    calls=[];colors=[];apply=LetterboxTransform.apply_hwc;grab=modern.NativeFrames.grab_hwc
    monkeypatch.setattr(LetterboxTransform,'apply_hwc',lambda self,image:(calls.append(True),apply(self,image))[1])
    monkeypatch.setattr(modern.NativeFrames,'grab_hwc',lambda self,*a,**kw:(colors.append(True),grab(self,*a,**kw))[1])
    now=[100.];monkeypatch.setattr(modern.time,'monotonic',lambda:now[0])
    obj.at=99.;first=backend.capture_client(state);expected=first.copy();first[:]=0
    for _ in range(4):now[0]+=1;assert np.array_equal(backend.capture_client(state),expected)
    assert len(calls)==len(colors)==1 and backend.geometry_metadata['source_update_age_ms']>0
    if kind=='monitor':assert timeouts==[1,0,0,0,0]
    changed=raw.copy();changed[:,:,:3]=[99,55,31]
    if kind=='window':obj._on_frame_arrived(SimpleNamespace(frame_buffer=changed),None)
    else:updates.append(changed)
    assert not np.array_equal(backend.capture_client(state),expected) and len(calls)==2
    # Geometry is part of the binding. A fresh source cannot inherit the old cache.
    new_state=replace(state,origin_x=state.origin_x+1);meta.status=lambda h:new_state
    replacement=source(raw,new_state);replacement._on_frame_arrived(SimpleNamespace(frame_buffer=raw),None)
    replacement.target_kind=kind
    if kind=='monitor':replacement.latest=raw.copy();replacement.seq=1;replacement.capture=SimpleNamespace(acquire_frame=lambda **kw:None)
    else:new_state=replace(state,hwnd=456);meta.status=lambda h:new_state
    backend.source_factory=lambda *a,**kw:replacement
    if kind=='monitor':meta.monitors=lambda:[SimpleNamespace(handle=new_state.hwnd)]
    backend.capture_client(new_state);assert len(calls)==3
    backend.close();assert backend.binding is None and backend.source is None


@pytest.mark.parametrize('kind',['window','monitor'])
def test_static_black_counts_every_tick_and_closed_source_never_reuses_cache(kind):
    raw=np.zeros((24,32,4),np.uint8);raw[:,:,3]=255
    backend,obj,meta,state,updates,timeouts=setup_backend(kind,raw);backend.detector=modern.BlackFrameDetector(consecutive=3)
    backend.capture_client(state);backend.capture_client(state)
    with pytest.raises(BlackFrameError):backend.capture_client(state)
    assert backend.detector.count==3
    obj.closed=True
    assert np.all(backend.capture_client(state)==99) and backend.backend_name=='gdi'
    assert not backend.detector.active
    backend.close()


@pytest.mark.parametrize('channels',[3,4])
@pytest.mark.parametrize('fallback',[False,True])
def test_color_conversion_is_exact_for_strided_client_crop(monkeypatch,channels,fallback):
    raw=np.random.default_rng(7).integers(0,256,(40,120,channels),dtype=np.uint8)[:,::2]
    state=WindowState(123,42,width=28,height=24,origin_x=5,origin_y=7)
    obj=source(raw,state);obj._on_frame_arrived(SimpleNamespace(frame_buffer=raw),None)
    if fallback:monkeypatch.setitem(sys.modules,'cv2',None)
    else:
        cv2=pytest.importorskip('cv2');original=cv2.cvtColor;calls=[]
        def convert(image,code):calls.append((image.shape,code));return original(image,code)
        monkeypatch.setattr(cv2,'cvtColor',convert)
    out=obj.grab_hwc(state);assert np.array_equal(out,raw[7:31,5:33,:3][:,:,::-1].copy()) and out.flags.c_contiguous
    if not fallback:assert calls and calls[0][1]==(cv2.COLOR_BGRA2RGB if channels==4 else cv2.COLOR_BGR2RGB)
    obj.close()


def test_seq_is_the_sampled_frame_not_a_later_callback(monkeypatch):
    monkeypatch.setenv('LEGAMER_NO_NATIVE_VISION','1')  # Exercise the RGB compatibility converter race.
    raw=np.full((24,32,4),40,np.uint8);backend,obj,meta,state,_,_=setup_backend('window',raw)
    cv2=pytest.importorskip('cv2');original=cv2.cvtColor;once=[True]
    def convert(image,code):
        if once.pop() if once else False:obj._on_frame_arrived(SimpleNamespace(frame_buffer=np.full_like(raw,90)),None)
        return original(image,code)
    monkeypatch.setattr(cv2,'cvtColor',convert)
    first=backend.capture_client(state);second=backend.capture_client(state)
    assert not np.array_equal(first,second) and np.all(second[:,8:440]>=0)
    backend.close()


@pytest.mark.parametrize('hwc',[False,True])
def test_custom_source_without_seq_stays_uncached(monkeypatch,hwc):
    state=WindowState(123,42,width=32,height=24);calls=[]
    def grab(state):calls.append(1);a=np.full((24,32,3),20+len(calls),np.uint8);return a if hwc else a.transpose(2,0,1)
    obj=SimpleNamespace(close=lambda:None,**({'grab_hwc':grab} if hwc else {'grab':grab}))
    backend=modern.ModernCaptureBackend(SimpleNamespace(status=lambda h:state),source_factory=lambda *a,**kw:obj)
    a=backend.capture_client(state);b=backend.capture_client(state);assert len(calls)==2 and not np.array_equal(a,b)
    backend.close()


@pytest.mark.parametrize('end',['save','cancel','error','shutdown','start_error','poll_error','shutdown_error'])
def test_worker_precise_timer_and_balanced_recording_period(monkeypatch,end):
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    from legamer.ui.app import IoWorker
    from legamer.ui.state import TrayStatus
    import legamer.runtime.async_pipeline as ap
    import legamer.capture.backend as cb
    import legamer.capture.monitor as cm
    app=QApplication.instance() or QApplication([]);trace=[]
    def begin(n):trace.append(('begin',n));return 0
    def finish(n):trace.append(('end',n));return 0
    monkeypatch.setattr(ap,'os',SimpleNamespace(name='nt'))
    monkeypatch.setattr(ap.C,'WinDLL',lambda name:SimpleNamespace(timeBeginPeriod=begin,timeEndPeriod=finish))
    monkeypatch.setattr(cb,'Win32Backend',lambda **kw:SimpleNamespace())
    monkeypatch.setattr(cm,'MonitorBackend',lambda **kw:SimpleNamespace())
    class Controller:
        status=TrayStatus.IDLE;error='';active=False;saving=False
        def set_game_name(self,*a):pass
        def set_exe_aliases(self,*a):pass
        def start(self):
            if end=='start_error':raise OSError('start failed')
            self.active=True;self.status=TrayStatus.RECORDING
        def request_finalize(self):self.saving=True
        def stop(self):self.active=False;self.saving=False;self.status=TrayStatus.IDLE
        cancel=stop
        def poll(self):
            if end=='poll_error':raise OSError('poll failed')
        def snapshot(self):return dict(active=self.active,saving=self.saving,status=self.status.value,error=self.error)
        def wait_audio_finalizers(self):
            if end=='shutdown_error':raise OSError('drain failed')
    ctrl=Controller();worker=IoWorker(ctrl);worker.initialize()
    assert worker.timer.timerType()==Qt.PreciseTimer and trace==[]
    try:
        worker.command('record',None)
        if end=='start_error':assert ctrl.status==TrayStatus.ERROR
        else:
            worker.command('record',None)
            if end in ('save','cancel'):worker.command(end,None)
            elif end=='error':ctrl.status=TrayStatus.ERROR;worker.tick()
            elif end=='poll_error':worker.tick();assert ctrl.status==TrayStatus.ERROR
            elif end=='shutdown':worker.shutdown()
            else:
                with pytest.raises(OSError,match='drain failed'):worker.shutdown()
        assert trace==[('begin',1),('end',1)]
        ctrl.stop();worker.tick();assert trace==[('begin',1),('end',1)]
    finally:worker.timer.stop();ctrl.wait_audio_finalizers=lambda:None;worker.shutdown()


def test_monitor_custom_seq_without_poll_does_not_freeze_updates():
    state=WindowState(123,42,width=32,height=24)
    class Source:
        seq=0
        def grab_hwc(self,state):self.seq+=1;return np.full((24,32,3),30+self.seq,np.uint8)
        def close(self):pass
    backend=modern.ModernCaptureBackend(SimpleNamespace(status=lambda h:state,monitors=lambda:[SimpleNamespace(handle=state.hwnd)]),target_kind='monitor',source_factory=lambda *a,**kw:Source())
    assert not np.array_equal(backend.capture_client(state),backend.capture_client(state));backend.close()


def test_invalid_custom_pixels_raise_instead_of_hiding_contract_error_with_gdi():
    state=WindowState(123,42,width=32,height=24)
    def fallback(s):pytest.fail('invalid RGB contract must not silently become GDI')
    src=SimpleNamespace(grab_hwc=lambda s:np.zeros((24,32,3),np.float32),close=lambda:None)
    backend=modern.ModernCaptureBackend(SimpleNamespace(status=lambda h:state,capture_client=fallback),source_factory=lambda *a,**kw:src)
    with pytest.raises(ValueError,match='uint8'):backend.capture_client(state)
    backend.close()
