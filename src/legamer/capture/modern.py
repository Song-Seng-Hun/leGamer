"""Selected-target WGC/DXGI acquisition with explicit, observable GDI fallback."""
import ctypes as C
from ctypes import wintypes as W
import os,threading,time
import numpy as np
from .monitor import BlackFrameError, _monitor_capture_state
from ..core.vision_geometry import LetterboxTransform,RECIPE
from ..core.recording_profile import stage,measure,current
from .native_vision import available as native_vision_available,letterbox as native_letterbox
from .native_vision import failure_reason as native_vision_failure_reason

def _capture_binding(state):
    return state.hwnd, state.pid, state.geometry


class CapturePending(OSError):
    drop_reason='capture_pending'

class BlackFrameDetector:
    def __init__(self,threshold=8,consecutive=6):
        if not 0<=threshold<=255 or type(consecutive) is not int or consecutive<1:raise ValueError('invalid black-frame detector')
        self.threshold=threshold;self.consecutive=consecutive;self.count=0;self.active=False
    def observe(self,image):
        self.count=self.count+1 if image.max()<=self.threshold else 0
        self.active=self.count>=self.consecutive
        return self.active

class NativeFrames:
    def __init__(self,state,*,target_kind,monitor_index=None):
        if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):raise OSError('native screen capture disabled in tests')
        with measure('capture_native_import'):
            import windows_capture
        self.performance=current();self.pixel_format="bgra8"
        self.state=state;self.target_kind=target_kind;self.latest=None;self.at=0.;self.seq=0;self.lock=threading.Lock();self.ready=threading.Event();self.closed=False;self.control=None
        if target_kind=='monitor':
            with measure('dxgi_create_duplication'):
                self.capture=windows_capture.DxgiDuplicationSession(monitor_index=monitor_index)
        else:
            self.dwmapi=C.WinDLL('dwmapi')
            self.dwmapi.DwmGetWindowAttribute.argtypes=[W.HWND,W.DWORD,C.c_void_p,W.DWORD];self.dwmapi.DwmGetWindowAttribute.restype=C.c_int32
            self.capture=windows_capture.WindowsCapture(window_hwnd=state.hwnd,cursor_capture=False,draw_border=False)
            def on_closed():
                with self.lock:self.closed=True
                self.ready.set()
            self.capture.frame_handler=self._on_frame_arrived;self.capture.closed_handler=on_closed
            self.control=self.capture.start_free_threaded()
    @stage("wgc_callback_copy")
    def _on_frame_arrived(self,frame,control):
        if self.closed:return
        # The native mapped buffer may be pitched/reused. Own one contiguous raw
        # snapshot; defer client crop/color conversion to the20Hz consumer.
        with self.lock:
            if self.closed:return
            self.latest=frame.frame_buffer.copy();self.pixel_format="bgra8" if self.latest.shape[2]==4 else "bgr8";self.at=time.monotonic();self.seq=getattr(self,'seq',0)+1
        self.ready.set()
    @stage("dxgi_poll_copy")
    def poll(self):
        """DXGI refresh only: retained surfaces never wait for an unchanged screen."""
        if self.closed:raise OSError('modern capture item closed')
        if self.target_kind=='monitor':
            with measure('dxgi_acquire'):frame=self.capture.acquire_frame(timeout_ms=1 if self.latest is None else 0)
            if frame is not None:
                with measure('source_snapshot_copy'):
                    # Own the full packed channels once. Packing a3-channel
                    # slice first is much slower and forces another conversion.
                    if hasattr(frame,'to_numpy') and frame.color_format in ('bgra8','rgba8'):
                        self.latest=frame.to_numpy().copy(order='C');self.pixel_format=frame.color_format
                    else:
                        self.latest=frame.to_bgr().copy()  # HDR/older source API.
                        self.pixel_format='bgra8' if self.latest.shape[2]==4 else 'bgr8'
                self.at=time.monotonic();self.seq=getattr(self,'seq',0)+1
    @stage('crop_raw_view')
    def _client_pixels(self,state,*,refresh=True):
        if self.target_kind=='monitor':
            if refresh:self.poll()
            image=self.latest;self.grabbed_seq=getattr(self,'seq',0)
        else:
            if self.latest is None:self.ready.wait(.25)
            with self.lock:image=self.latest;self.grabbed_seq=getattr(self,'seq',0)
        if self.closed:raise OSError('modern capture item closed')
        if image is None:raise CapturePending('modern capture awaits its first frame')
        # Both APIs may report no update for a static scene. Retain the valid
        # surface until a real API/access-loss error; record its update age.
        if self.target_kind=='window':
            rect=W.RECT()
            if self.dwmapi.DwmGetWindowAttribute(state.hwnd,9,C.byref(rect),C.sizeof(rect))<0:raise OSError('cannot bind WGC frame bounds')
            if image.shape[:2]!=(rect.bottom-rect.top,rect.right-rect.left):raise OSError('WGC frame geometry changed')
            x,y=state.origin_x-rect.left,state.origin_y-rect.top
            if x<0 or y<0 or x+state.width>image.shape[1] or y+state.height>image.shape[0]:raise OSError('WGC client crop outside frame')
            image=image[y:y+state.height,x:x+state.width]
        if image.shape[:2]!=(state.height,state.width):raise OSError('modern target FOV mismatch')
        return image
    @stage("crop_color_total")
    def grab_hwc(self,state,*,refresh=True):
        """RGB compatibility API; native recording reads the owned raw crop."""
        image=self._client_pixels(state,refresh=refresh)
        try:import cv2
        except ImportError:
            with measure('color_convert'):return image[:,:,:3].copy() if getattr(self,'pixel_format','bgra8')=='rgba8' else image[:,:,:3][:,:,::-1].copy()
        with measure('color_convert'):return cv2.cvtColor(image,cv2.COLOR_RGBA2RGB if getattr(self,'pixel_format','bgra8')=='rgba8' else cv2.COLOR_BGRA2RGB if image.shape[2]==4 else cv2.COLOR_BGR2RGB)
    def grab(self,state):
        """CHW compatibility API for callers/custom adapters using the original contract."""
        return self.grab_hwc(state).transpose(2,0,1).copy()
    def close(self):
        with self.lock:
            self.closed=True
            self.latest=None
            control,self.control=self.control,None
        self.ready.set()
        try:
            if control is not None:control.stop()
        finally:
            self.capture=None

class ModernCaptureBackend:
    """One active target per backend. Cold dependency/API failure is visible in status.

    GDI remains an explicit fallback, using the same declared FOV and geometry.
    No capture starts at import/construction; session admission starts acquisition.
    """
    max_long_side=None
    spatial_recipe=RECIPE
    def __init__(self,metadata,*,target_kind='window',source_factory=NativeFrames):
        self.metadata=metadata;self.target_kind=target_kind;self.source_factory=source_factory
        self.source=None;self.binding=None;self.fallback_reason='';self.detector=BlackFrameDetector();self.geometry_metadata=None;self.backend_name='unstarted';self._output_cache=None
        self._idle_topology=None;self._idle_prepared=False;self._transform=None
    def __getattr__(self,name):return getattr(self.metadata,name)
    @stage("capture_source_setup")
    def _open_source(self,state,monitors=None):
        with measure('capture_source_close'):
            self.close()
        self.binding = _capture_binding(state)
        self.fallback_reason=''
        if monitors is None:
            with measure('capture_monitor_enumeration'):
                monitors=self.metadata.monitors() if self.target_kind=='monitor' else []
        index=next((i+1 for i,m in enumerate(monitors) if m.handle==state.hwnd),None)
        if self.target_kind=='monitor' and index is None:
            self.binding=None
            raise OSError('selected monitor missing; no primary-monitor substitution')
        try:
            with measure('capture_source_create'):
                self.source=self.source_factory(state,target_kind=self.target_kind,monitor_index=index)
        except Exception as error:
            self.fallback_reason=f'{type(error).__name__}: {error}'
            self.backend_name='gdi'
        else:
            self.backend_name='dxgi' if self.target_kind=='monitor' else 'wgc'

    def prepare_idle_monitor(self):
        """Create a duplication handle; acquisition starts only in capture_client."""
        if self.target_kind!='monitor':return False
        from .monitor import leftmost_monitor
        try:
            monitors=self.metadata.monitors()
        except OSError:
            if self._idle_prepared:self.close()
            return False
        topology=tuple(monitors)
        if self._idle_topology==topology:return self._idle_prepared
        if self._idle_prepared:self.close()
        if self.source is not None:return False
        if not monitors:
            self._idle_topology=topology
            return False
        try:
            state=self.metadata.status(leftmost_monitor(monitors).handle)
            if state.valid:self._open_source(state,monitors)
        except OSError:
            self.close()
        self._idle_topology=topology
        self._idle_prepared=self.source is not None
        if not self._idle_prepared:self.binding=None  # let Record retry normally
        return self._idle_prepared

    def invalidate_idle_monitor(self):
        if self._idle_prepared:self.close()
        self._idle_topology=None

    def needs_dxgi_setup(self,monitor):
        binding = _capture_binding(_monitor_capture_state(monitor))
        return self.target_kind=='monitor' and (
            self.binding!=binding or (self._idle_prepared and getattr(self.source,'closed',False)))

    @stage("capture_backend")
    def capture_client(self,state):
        self.profile_frame_kind="gdi"
        if current() is not None:current().source_shape=[state.height,state.width]
        with measure('capture_target_status'):
            before=self.metadata.status(state.hwnd)
        if before.rejection(state.pid) or before.geometry!=state.geometry:raise OSError('capture target changed')
        binding = _capture_binding(state)
        binding_matches = self.binding == binding
        prepared = binding_matches and self._idle_prepared
        if not binding_matches:
            self._open_source(state)
        elif self._idle_prepared:
            with measure("capture_source_prepared"):
                self._idle_prepared=False
        if self._transform is None:
            self._transform=LetterboxTransform.from_source((state.height,state.width))
        transform=self._transform
        if self.source is not None:
            hwc=getattr(self.source,'grab_hwc',None)
            native=isinstance(self.source,NativeFrames)
            with measure('capture_native_probe'):
                fast=native and native_vision_available()
            if native and not fast and native_vision_failure_reason():self.fallback_reason='Native image preprocessing unavailable: '+native_vision_failure_reason()
            try:
                if getattr(self.source,'closed',False):raise OSError('modern capture item closed')
                # WGC updates asynchronously. DXGI must refresh once before the
                # cache decision, even when its previous surface is retained.
                if native and self.target_kind=='monitor':self.source.poll()
                seq=getattr(self.source,'seq',None);cached=self._output_cache
                hit=seq is not None and cached is not None and cached[:2]==(binding,seq) and (self.target_kind=='window' or native)
                self.profile_frame_kind="cached" if hit else "fresh"
                if hit:is_black,output=cached[2:]
                else:
                    if fast:raw=self.source._client_pixels(state,refresh=not (native and self.target_kind=='monitor'))
                    else:raw=(hwc(state,refresh=False) if native and self.target_kind=='monitor' else hwc(state)) if hwc is not None else self.source.grab(state)
            except CapturePending:raise
            except Exception as error:
                if prepared:
                    self._open_source(state)
                    return self.capture_client(state)
                self._output_cache=None
                self.source.close();self.source=None;self.fallback_reason=str(error);self.backend_name='gdi'
            else:
                if not hit:
                    # A WGC callback may arrive during conversion. Cache the seq
                    # sampled alongside the surface, never the newer callback seq.
                    seq=getattr(self.source,'grabbed_seq',getattr(self.source,'seq',None))
                    if fast:
                        fmt=getattr(self.source,'pixel_format','bgra8' if raw.shape[2]==4 else 'bgr8')
                        is_black,output=native_letterbox(raw,fmt,transform,int(self.detector.threshold))
                    else:
                        with measure("black_check"):is_black=bool(raw.max()<=self.detector.threshold)
                        output=transform.apply_hwc(raw) if hwc is not None else transform.apply(raw)
                    self._output_cache=(binding,seq,is_black,output) if seq is not None else None
                self.geometry_metadata=transform.metadata()
                self.geometry_metadata['source_update_age_ms']=max(0.,(time.monotonic()-self.source.at)*1000) if hasattr(self.source,'at') else None
                self.detector.count=self.detector.count+1 if is_black else 0
                self.detector.active=self.detector.count>=self.detector.consecutive
                if self.detector.active:raise BlackFrameError('sustained black modern capture')
                # Caller writes must not corrupt the retained canvas.
                with measure("output_copy"):return output.copy(order='K') if self._output_cache is not None else output
        self._output_cache=None
        self.profile_frame_kind='gdi'
        # Existing GDI implementation owns its native DC lifetime; letterbox occurs
        # from original RGB inside that owner, never by stretching a square copy.
        try:image=self.metadata.capture_client(state)
        except BlackFrameError:
            self.detector.observe(np.zeros((3,1,1),dtype=np.uint8));raise
        if self.detector.observe(image):raise BlackFrameError('sustained black GDI capture')
        self.geometry_metadata=transform.metadata()
        return image
    def close(self):
        self._output_cache=None;self._transform=None
        if self.source is not None:self.source.close();self.source=None
        self.binding=None;self.detector.count=0;self.detector.active=False
        self._idle_prepared=False;self._idle_topology=None
