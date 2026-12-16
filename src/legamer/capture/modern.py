"""Selected-target WGC/DXGI acquisition with explicit, observable GDI fallback."""
from contextlib import contextmanager
import ctypes as C
from ctypes import wintypes as W
import json,os,threading,time
import numpy as np
from .monitor import BlackFrameError, _monitor_capture_state
from .backend import require_capture_target
from ..core.vision_geometry import LetterboxTransform,RECIPE
from ..core.recording_profile import stage,measure,current
from .native_vision import available as native_vision_available,letterbox as native_letterbox
from .native_vision import failure_reason as native_vision_failure_reason

_DXGI_RETRY_INITIAL_S=1.
_DXGI_RETRY_MAX_S=16.
_DXGI_FIRST_FRAME_S=1.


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
    def __init__(self,state,*,target_kind,monitor_index=None,defer_start=False):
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
            if not defer_start:self.start_window()

    def start_window(self):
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
    def poll(self,*,_reuse_snapshot=False):
        """DXGI refresh only: retained surfaces never wait for an unchanged screen."""
        with self.lock:
            if self.closed:raise OSError('modern capture item closed')
            if self.target_kind!='monitor':return
            with measure('dxgi_acquire'):frame=self.capture.acquire_frame(timeout_ms=1 if self.latest is None else 0)
            if frame is None:return
            with measure('source_snapshot_copy'):
                if hasattr(frame,'to_numpy') and frame.color_format in ('bgra8','rgba8'):
                    raw=frame.to_numpy()
                    pixel_format=frame.color_format
                else:
                    raw=frame.to_bgr()  # HDR/older source API.
                    pixel_format='bgra8' if raw.shape[2]==4 else 'bgr8'
                previous=self.latest
                if (_reuse_snapshot and previous is not None and previous.shape==raw.shape
                        and previous.dtype==raw.dtype and self.pixel_format==pixel_format):
                    np.copyto(previous,raw,casting='no')
                else:
                    self.latest=raw.copy(order='C')
                self.pixel_format=pixel_format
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
        self._idle_topology=None;self._idle_prepared=False;self._transform=None;self._prepared_window=None
        self.geometry_metadata_json = None
        self._retry_at=None;self._retry_delay=_DXGI_RETRY_INITIAL_S;self._recovery_until=None
    def __getattr__(self,name):return getattr(self.metadata,name)
    def _capture_event(self, event, reason=''):
        profile=current()
        if profile is not None:
            profile.capture_transition(event,reason)

    def _native_failed(self, phase, error):
        source,self.source=self.source,None
        self._output_cache=None
        self._recovery_until=None
        self.backend_name='gdi'
        self.fallback_reason=f'{type(error).__name__}: {error}'
        if self.target_kind=='monitor':
            self._retry_at=time.monotonic()+self._retry_delay
            self._retry_delay=min(self._retry_delay*2,_DXGI_RETRY_MAX_S)
            self._capture_event('dxgi_'+phase+'_failed',self.fallback_reason)
        if source is not None:source.close()

    @stage("capture_source_setup")
    def _open_source(self,state,monitors=None,*,retry=False):
        delay=self._retry_delay
        reason=self.fallback_reason
        with measure('capture_source_close'):
            self.close()
        self.binding = _capture_binding(state)
        self.fallback_reason=reason if retry else ''
        if retry:self._retry_delay=delay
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
            self._native_failed('open',error)
        else:
            if retry:self._recovery_until=time.monotonic()+_DXGI_FIRST_FRAME_S
            else:self.backend_name='dxgi' if self.target_kind=='monitor' else 'wgc'

    def invalidate_idle_window(self):
        prepared,self._prepared_window=self._prepared_window,None
        if prepared is not None:prepared[1].close()

    def prepare_idle_window(self,state):
        """Prepare one window object without starting WGC or reading frames."""
        if self.target_kind!='window' or self.source is not None:return False
        if state is None or state.rejection(state.pid):
            self.invalidate_idle_window()
            return False
        binding=_capture_binding(state)
        if self._prepared_window is not None and self._prepared_window[0]==binding:return True
        self.invalidate_idle_window()
        try:source=self.source_factory(state,target_kind='window',defer_start=True)
        except Exception:return False
        self._prepared_window=(binding,source)
        return True

    @contextmanager
    def activate_window_at_record(self,state):
        """Overlap WGC start with record setup. An unused owner is joined and closed."""
        if state is None or not self.prepare_idle_window(state):
            yield None
            return

        from concurrent.futures import ThreadPoolExecutor
        binding,source=self._prepared_window
        self._prepared_window=None
        adopted=False
        started=time.perf_counter()

        def activate():
            try:source.start_window()
            except Exception:return None
            return time.perf_counter()-started

        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='legamer-wgc-start') as pool:
            future=pool.submit(activate)

            def adopt(current_state,profile):
                nonlocal adopted
                if current_state is None or _capture_binding(current_state)!=binding or current_state.rejection(state.pid):
                    return
                elapsed=future.result()
                if elapsed is None or source.closed:return
                self.close()
                self.binding=binding;self.source=source;self.backend_name='wgc'
                source.performance=profile
                adopted=True
                if profile is not None:profile.add('wgc_start_overlapped',elapsed)

            try:yield adopt
            finally:
                if not adopted:
                    future.cancel()
                    try:
                        if not future.cancelled():future.result()
                    finally:source.close()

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
    def capture_client(self,state,*,shell_focus=None):
        self.profile_frame_kind="gdi"
        if current() is not None:current().source_shape=[state.height,state.width]
        with measure('capture_target_status'):
            before=self.metadata.status(state.hwnd)
        require_capture_target(before,state,shell_focus=shell_focus)
        binding = _capture_binding(state)
        binding_matches = self.binding == binding
        prepared = binding_matches and self._idle_prepared
        if not binding_matches:
            self._open_source(state)
        elif self._idle_prepared:
            with measure("capture_source_prepared"):
                self._idle_prepared=False
        elif self._retry_at is not None and time.monotonic()>=self._retry_at:
            self._capture_event('dxgi_retry')
            self._open_source(state,retry=True)
        if self._transform is None:
            self._transform=LetterboxTransform.from_source((state.height,state.width))
            self._fixed_geometry_metadata = self._transform.metadata()
            self._fixed_geometry_json = json.dumps(self._fixed_geometry_metadata)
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
                if native and self.target_kind=='monitor':
                    # This owner completes crop and conversion before refreshing
                    # again. Only the converted canvas is returned to its caller.
                    self.source.poll(_reuse_snapshot=True)
                seq=getattr(self.source,'seq',None);cached=self._output_cache
                hit=seq is not None and cached is not None and cached[:2]==(binding,seq) and (self.target_kind=='window' or native)
                self.profile_frame_kind="cached" if hit else "fresh"
                if hit:is_black,output=cached[2:]
                else:
                    if fast:raw=self.source._client_pixels(state,refresh=not (native and self.target_kind=='monitor'))
                    else:raw=(hwc(state,refresh=False) if native and self.target_kind=='monitor' else hwc(state)) if hwc is not None else self.source.grab(state)
            except CapturePending as error:
                if self._recovery_until is None:raise
                if time.monotonic()>=self._recovery_until:self._native_failed('first_frame',error)
                # Recovery probes keep serving GDI while the new handle waits.
            except Exception as error:
                self._native_failed('read',error)
                if prepared:
                    self._capture_event('dxgi_retry_prepared')
                    self._open_source(state)
                    return self.capture_client(state,shell_focus=shell_focus)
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
                age = max(0.,(time.monotonic()-self.source.at)*1000) if hasattr(self.source,'at') else None
                self.geometry_metadata = dict(self._fixed_geometry_metadata, source_update_age_ms=age)
                self.geometry_metadata_json = (self._fixed_geometry_json[:-1]
                                               + ', "source_update_age_ms": ' + json.dumps(age) + '}')
                self.detector.count=self.detector.count+1 if is_black else 0
                self.detector.active=self.detector.count>=self.detector.consecutive
                if self.detector.active:raise BlackFrameError('sustained black modern capture')
                if self._recovery_until is not None:
                    self._recovery_until=None
                    self._retry_delay=_DXGI_RETRY_INITIAL_S
                    self.backend_name='dxgi'
                    self.fallback_reason=''
                    self._capture_event('dxgi_recovered')
                # Caller writes must not corrupt the retained canvas.
                with measure("output_copy"):return output.copy(order='K') if self._output_cache is not None else output
        self._output_cache=None
        self.profile_frame_kind='gdi'
        # Existing GDI implementation owns its native DC lifetime; letterbox occurs
        # from original RGB inside that owner, never by stretching a square copy.
        try:image=self.metadata.capture_client(state,shell_focus=shell_focus) if shell_focus is not None else self.metadata.capture_client(state)
        except BlackFrameError:
            self.detector.observe(np.zeros((3,1,1),dtype=np.uint8));raise
        if self.detector.observe(image):raise BlackFrameError('sustained black GDI capture')
        self.geometry_metadata = self._fixed_geometry_metadata.copy()
        self.geometry_metadata_json = self._fixed_geometry_json
        return image
    def close(self):
        self.invalidate_idle_window()
        self._output_cache=None;self._transform=None
        if self.source is not None:self.source.close();self.source=None
        self.binding=None;self.detector.count=0;self.detector.active=False
        self._idle_prepared=False;self._idle_topology=None
        self._retry_at=None;self._retry_delay=_DXGI_RETRY_INITIAL_S;self._recovery_until=None
