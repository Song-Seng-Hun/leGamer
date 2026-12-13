"""Exact image math and synthetic source ownership; never acquires a real screen."""
from types import SimpleNamespace
import hashlib
import numpy as np
import pytest
from legamer.capture.native_vision import available,letterbox
from legamer.core.vision_geometry import LetterboxTransform

requires_native=pytest.mark.skipif(not available(),reason='build pure-image DLL with scripts/build_rust_vision.py')

@pytest.mark.parametrize('hw',[(1,1),(17,31),(48,64),(432,768),(1080,1920),(1081,1919)])
@pytest.mark.parametrize('fmt,channels,reverse',[('bgra8',4,True),('bgr8',3,True),('rgba8',4,False),('rgb8',3,False)])
@pytest.mark.parametrize('pitched',[False,True])
@requires_native
def test_exact_pillow_pixels_and_spool_hash(hw,fmt,channels,reverse,pitched):
    h,w=hw;rng=np.random.default_rng(92)
    image=rng.integers(0,256,(h,w*2+3,channels),dtype=np.uint8)[:,2:2+w*2:2] if pitched else rng.integers(0,256,(h,w,channels),dtype=np.uint8)
    tr=LetterboxTransform.from_source(hw);black,result=letterbox(image,fmt,tr)
    rgb=image[...,:3][...,::-1] if reverse else image[...,:3]
    expected=tr.apply_hwc(rgb)
    assert black==bool(rgb.max()<=8) and np.array_equal(result,expected)
    assert hashlib.sha256(result.transpose(1,2,0).tobytes()).digest()==hashlib.sha256(expected.transpose(1,2,0).tobytes()).digest()
    assert result.transpose(1,2,0).flags.c_contiguous

@requires_native
def test_black_ignores_alpha_and_is_checked_before_resize():
    image=np.zeros((1080,1920,4),np.uint8);image[:,:,3]=255;tr=LetterboxTransform.from_source((1080,1920))
    assert letterbox(image,'bgra8',tr)[0]
    image[0,0,0]=9
    assert not letterbox(image,'bgra8',tr)[0]
    with pytest.raises(ValueError):letterbox(image.astype('f4'),'bgra8',tr)
    with pytest.raises(ValueError):letterbox(image[:,::-1],'bgra8',tr)

@pytest.mark.parametrize('fmt',['bgra8','rgba8'])
@requires_native
def test_real_backend_raw_snapshot_cache_and_output_ownership(fmt,monkeypatch):
    from test_perf_freewins import source
    from legamer.capture.backend import WindowState
    import legamer.capture.modern as mod
    state=WindowState(123,42,width=64,height=48);raw=np.full((48,64,4),[3,29,171,255],np.uint8)
    obj=source(raw,state);obj.target_kind='monitor';updates=[SimpleNamespace(color_format=fmt,to_numpy=lambda:raw,to_bgr=lambda:pytest.fail('unnecessary to_bgr'))]
    obj.capture=SimpleNamespace(acquire_frame=lambda **kw:updates.pop(0) if updates else None)
    meta=SimpleNamespace(status=lambda h:state,monitors=lambda:[SimpleNamespace(handle=123)])
    backend=mod.ModernCaptureBackend(meta,target_kind='monitor',source_factory=lambda *a,**kw:obj)
    calls=[];process=mod.native_letterbox
    def count(*a,**kw):calls.append(1);return process(*a,**kw)
    monkeypatch.setattr(mod,'native_letterbox',count)
    try:
        first=backend.capture_client(state);expected=first.copy()
        assert not np.shares_memory(obj.latest,raw) and obj.latest.shape[-1]==4
        raw[:]=0;first[:]=0
        assert np.array_equal(backend.capture_client(state),expected) and len(calls)==1
        raw[:]=[10,70,150,255];updates.append(SimpleNamespace(color_format=fmt,to_numpy=lambda:raw))
        second=backend.capture_client(state);assert len(calls)==2 and not np.array_equal(second,expected)
    finally:backend.close()

@requires_native
def test_native_cache_keeps_sequence_sampled_before_a_new_callback(monkeypatch):
    from test_perf_recorder_20fps import setup_backend
    import legamer.capture.modern as mod
    raw=np.full((48,64,4),40,np.uint8);backend,obj,_,state,_,_=setup_backend('window',raw)
    process=mod.native_letterbox;once=[True]
    def concurrent_update(*args,**kwargs):
        if once:
            once.pop();obj._on_frame_arrived(SimpleNamespace(frame_buffer=np.full_like(raw,90)),None)
        return process(*args,**kwargs)
    monkeypatch.setattr(mod,'native_letterbox',concurrent_update)
    try:assert not np.array_equal(backend.capture_client(state),backend.capture_client(state))
    finally:backend.close()

@pytest.mark.parametrize('failure',['os','abi','symbol'])
def test_bad_dll_is_attempted_once_and_recording_uses_observable_python_path(failure,monkeypatch):
    import legamer.capture.native_vision as native
    from test_perf_recorder_20fps import setup_backend
    calls=[]
    def load(path):
        calls.append(path)
        if failure=='os':raise OSError('wrong architecture')
        if failure=='symbol':return SimpleNamespace()
        return SimpleNamespace(legamer_vision_version=lambda:2)
    monkeypatch.setattr(native,'_library',None);monkeypatch.setattr(native,'_failure',None)
    monkeypatch.setattr(native,'DLL_PATH',SimpleNamespace(is_file=lambda:True))
    monkeypatch.setattr(native.C,'CDLL',load)
    assert not native.available() and not native.available() and len(calls)==1
    assert native.failure_reason()
    raw=np.full((48,64,4),[13,31,99,255],np.uint8)
    backend,_,_,state,updates,_=setup_backend('monitor',raw)
    expected=LetterboxTransform.from_source((48,64)).apply_hwc(raw[...,:3][...,::-1])
    try:
        assert np.array_equal(backend.capture_client(state),expected)
        updates.append(raw.copy());assert np.array_equal(backend.capture_client(state),expected)
        assert len(calls)==1 and backend.backend_name=='dxgi'
        assert native.failure_reason() in backend.fallback_reason
    finally:backend.close()
