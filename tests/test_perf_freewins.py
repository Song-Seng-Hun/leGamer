"""Synthetic frame and child-lifecycle parity; no real capture/input/model."""
import ctypes as C,threading,queue
from types import SimpleNamespace
import numpy as np
import pytest
from PIL import Image
from legamer.core.recording_profile import RecordingProfile, profile_scope
from legamer.capture.backend import WindowState
from legamer.capture.modern import NativeFrames,ModernCaptureBackend,BlackFrameDetector
from legamer.core.vision_geometry import LetterboxTransform


@pytest.mark.parametrize('hw,resized_hw,pad_xy', [
    ((1080, 1920), (432, 768), (0, 8)),
    ((31, 49), (448, 708), (30, 0)),
    ((40, 40), (448, 448), (160, 0)),
    ((96, 53), (448, 247), (260, 0)),
    ((1, 1), (448, 448), (160, 0)),
])
@pytest.mark.parametrize('strided', [False, True])
def test_hwc_and_chw_match_letterbox_pixels(hw, resized_hw, pad_xy, strided, tmp_path):
    height, width = hw
    step = 2 if strided else 1
    rgb = np.random.default_rng(7).integers(
        0, 256, (height, width * step, 3), dtype=np.uint8,
    )[:, ::step]
    chw = rgb.transpose(2, 0, 1)
    transform = LetterboxTransform.from_source(hw)
    resized_height, resized_width = resized_hw
    left, top = pad_xy
    expected = np.zeros((3, 448, 768), dtype=np.uint8)
    resized = Image.fromarray(rgb).resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    expected[:, top:top + resized_height, left:left + resized_width] = np.asarray(resized).transpose(2, 0, 1)

    profile = RecordingProfile(tmp_path / 'profile.json')
    with profile_scope(profile):
        for result in (transform.apply_hwc(rgb), transform.apply(chw)):
            np.testing.assert_array_equal(result, expected)
            assert result.flags.c_contiguous
    assert {name: sample['count'] for name, sample in profile.samples.items()} == {
        'letterbox_resize_hwc': 1, 'letterbox_resize_chw': 1,
        'resize_filter': 2, 'letterbox_canvas': 2, 'canvas_chw_copy': 2,
    }

    for bad in (rgb.astype(np.float32), rgb[:, :, :2]):
        with pytest.raises(ValueError, match='geometry requires matching uint8 RGB HWC'):
            transform.apply_hwc(bad)
    for bad in (chw.astype(np.float32), chw[:2]):
        with pytest.raises(ValueError, match='geometry requires matching uint8 CHW'):
            transform.apply(bad)


def source(raw,state):
    obj=NativeFrames.__new__(NativeFrames);obj.target_kind='window';obj.latest=None;obj.at=0.;obj.lock=threading.Lock();obj.ready=threading.Event();obj.closed=False;obj.control=None;obj.capture=None
    def bounds(hwnd,attribute,ptr,size):
        ptr._obj.left=0;ptr._obj.top=0;ptr._obj.right=raw.shape[1];ptr._obj.bottom=raw.shape[0];return 0
    obj.dwmapi=SimpleNamespace(DwmGetWindowAttribute=bounds)
    return obj


def test_callback_owns_raw_snapshot_crop_color_and_legacy_grab():
    # Extra row pitch, distinct alpha and client colors; the callback buffer is reused.
    buffer=np.zeros((64,98,4),np.uint8);raw=buffer[:,:96];raw[:]=[3,29,171,255]
    state=WindowState(123,42,width=40,height=24,origin_x=10,origin_y=20)
    obj=source(raw,state);obj._on_frame_arrived(SimpleNamespace(frame_buffer=raw),None)
    assert obj.latest.shape==(64,96,4) and obj.latest.flags.c_contiguous and not np.shares_memory(obj.latest,raw)
    raw[:]=0
    rgb=obj.grab_hwc(state);assert rgb.shape==(24,40,3) and rgb.flags.c_contiguous and np.all(rgb==[171,29,3])
    assert np.array_equal(obj.grab(state),rgb.transpose(2,0,1))
    rgb[:]=1;assert np.all(obj.grab_hwc(state)==[171,29,3])
    obj.close();obj._on_frame_arrived(SimpleNamespace(frame_buffer=raw),None);assert obj.latest is None


def test_native_hwc_backend_keeps_rgb_black_threshold_before_letterbox():
    state=WindowState(123,42,width=32,height=24)
    raw=np.zeros((24,32,4),np.uint8);raw[:,:,3]=255
    holder=[]
    def factory(state,**kw):
        obj=source(raw,state);obj._on_frame_arrived(SimpleNamespace(frame_buffer=raw),None);holder.append(obj);return obj
    def no_fallback(state):pytest.fail('native HWC path unexpectedly fell back')
    backend=ModernCaptureBackend(SimpleNamespace(status=lambda h:state,capture_client=no_fallback),source_factory=factory)
    backend.detector=BlackFrameDetector(consecutive=3)
    assert not backend.capture_client(state).any();assert not backend.capture_client(state).any()
    from legamer.capture.monitor import BlackFrameError
    with pytest.raises(BlackFrameError):backend.capture_client(state)
    raw[5,5,0]=9;holder[0]._on_frame_arrived(SimpleNamespace(frame_buffer=raw),None)
    output=backend.capture_client(state);assert not backend.detector.active
    expected=LetterboxTransform.from_source((24,32)).apply(raw[:,:,:3][:,:,::-1].transpose(2,0,1))
    assert np.array_equal(output,expected);backend.close()


def test_window_dwm_loaded_once_with_fake_native_factory(monkeypatch):
    import sys
    import legamer.capture.modern as mod
    loads=[]
    state=WindowState(123,42,width=32,height=24)
    raw=np.full((24,32,4),12,np.uint8);api=source(raw,state).dwmapi
    def dll(name):loads.append(name);return api
    monkeypatch.setattr(mod.C,'WinDLL',dll);monkeypatch.delenv('LEGAMER_TEST_NO_OS_INPUT',raising=False);monkeypatch.delenv('QT_QPA_PLATFORM',raising=False)
    class Capture:
        def __init__(self,**kw):pass
        def start_free_threaded(self):return SimpleNamespace(stop=lambda:None)
    monkeypatch.setitem(sys.modules,'windows_capture',SimpleNamespace(WindowsCapture=Capture))
    obj=NativeFrames(state,target_kind='window')
    try:
        obj.capture.frame_handler(SimpleNamespace(frame_buffer=raw),None)
        for _ in range(3):assert obj.grab_hwc(state).shape==(24,32,3)
        assert loads==['dwmapi']
    finally:obj.close()


@pytest.mark.parametrize('scenario',['normal','loop_error','create_error','early_return','slot_error','begin_failed','unavailable','non_windows'])
def test_child_timer_is_paired_across_cleanup_and_failures(monkeypatch,scenario):
    import legamer.runtime.async_pipeline as ap
    trace=[]
    def begin(value):trace.append(('begin',value));return 1 if scenario=='begin_failed' else 0
    def end(value):trace.append(('end',value));return 0
    monkeypatch.setattr(ap,'os',SimpleNamespace(name='posix' if scenario=='non_windows' else 'nt'))
    def dll(name):
        if scenario=='unavailable':raise OSError('no WinMM')
        return SimpleNamespace(timeBeginPeriod=begin,timeEndPeriod=end)
    monkeypatch.setattr(ap.C,'WinDLL',dll)
    def create(**kw):
        if scenario=='create_error':raise OSError('factory failed')
        return SimpleNamespace(close=lambda:trace.append(('backend_close',)))
    def loop(*a):
        if scenario=='loop_error':raise RuntimeError('loop failed')
    monkeypatch.setattr(ap,'_capture_loop',loop)
    def slot_close():
        trace.append(('slot_close',))
        if scenario=='slot_error':raise RuntimeError('slot failed')
    stop=threading.Event();events=queue.Queue()
    if scenario=='early_return':stop.set()
    args=('actuator' if scenario=='early_return' else 'capture',SimpleNamespace(create=create),None,(SimpleNamespace(close=slot_close),),stop,threading.Event(),threading.Event(),events,[0]*4)
    if scenario=='slot_error':
        with pytest.raises(RuntimeError,match='slot failed'):ap._child(*args)
    else:ap._child(*args,policy_ready=threading.Event() if scenario=='early_return' else None)
    if scenario in ('non_windows','unavailable'):assert not any(t[0] in ('begin','end') for t in trace)
    elif scenario=='begin_failed':assert trace[0]==('begin',1) and not any(t[0]=='end' for t in trace)
    else:assert trace[0]==('begin',1) and trace[-1]==('end',1) and trace.count(('end',1))==1


def test_dxgi_bgr_snapshot_keeps_colors_when_native_buffer_is_reused():
    state=WindowState(123,42,width=32,height=24)
    bgr=np.empty((24,32,3),np.uint8);bgr[:]=[7,49,201]
    frames=iter((SimpleNamespace(to_bgr=lambda:bgr),None,None))
    obj=NativeFrames.__new__(NativeFrames);obj.target_kind='monitor';obj.latest=None;obj.at=0.;obj.closed=False;obj.control=None
    obj.lock=threading.Lock();obj.ready=threading.Event()
    obj.capture=SimpleNamespace(acquire_frame=lambda **kw:next(frames))
    first=obj.grab_hwc(state);assert np.all(first==[201,49,7])
    bgr[:]=0;assert np.array_equal(obj.grab_hwc(state),first) and np.array_equal(obj.grab(state),first.transpose(2,0,1))
    obj.close()

def test_dxgi_reuses_owned_snapshot_only_by_synchronous_capture_owner():
    state=WindowState(123,42,width=32,height=24)
    pixels=np.zeros((24,37,4),np.uint8)
    raw=pixels[:,:32]
    raw[:]=[4,30,175,255]
    packed=SimpleNamespace(to_numpy=lambda:raw,color_format='bgra8')
    flipped=SimpleNamespace(to_numpy=lambda:raw,color_format='rgba8')
    bigger=SimpleNamespace(to_numpy=lambda:pixels,color_format='rgba8')
    frames=iter((packed,packed,None,flipped,bigger,bigger))
    obj=NativeFrames.__new__(NativeFrames)
    obj.target_kind='monitor';obj.latest=None;obj.at=0.;obj.closed=False;obj.control=None
    obj.lock=threading.Lock();obj.ready=threading.Event()
    obj.capture=SimpleNamespace(acquire_frame=lambda **kw:next(frames))

    obj.poll(_reuse_snapshot=True)
    snapshot=obj.latest
    previous=obj.grab_hwc(state,refresh=False)
    assert np.all(previous==[175,30,4])
    assert snapshot.flags.c_contiguous and not np.shares_memory(snapshot,raw)
    raw[:]=[30,40,190,255]
    obj.poll(_reuse_snapshot=True)
    assert obj.latest is snapshot and obj.seq==2
    assert np.all(previous==[175,30,4])
    assert np.all(obj.grab_hwc(state,refresh=False)==[190,40,30])
    obj.poll(_reuse_snapshot=True)
    assert obj.latest is snapshot and obj.seq==2

    obj.poll(_reuse_snapshot=True)
    assert obj.latest is not snapshot and obj.pixel_format=='rgba8'
    previous_format=obj.latest
    obj.poll(_reuse_snapshot=True)
    assert obj.latest is not previous_format and obj.latest.shape==pixels.shape
    resized=obj.latest
    obj.poll()
    assert obj.latest is not resized
    obj.close()
    assert obj.latest is None and obj.capture is None
