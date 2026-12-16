"""Explicit CPU FFmpeg backend. No shell, hardware encoder or silent fallback."""
import os
import shutil
import subprocess,threading
from pathlib import Path
from contextlib import contextmanager
import numpy as np

# The tray runs under pythonw (no console): without this each console ffmpeg call flashes a black window on Windows.
_NO_WINDOW={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}

from ..core.recording_profile import stage,measure
from .ffmpeg_probe_cache import FFmpegProbeReceipt

_CAPABILITY_CACHE={}
_DECODE_SYNC_CACHE={}
_CAPABILITY_LOCK=threading.Lock()

def ffmpeg_path(path=None):
    """Require default H264 capabilities; explicit selection never falls back.

    PATH is searched directory by directory so an obsolete binary cannot hide a
    capable one. Optional lossless_rgb still needs libx264rgb at encode time.
    """
    explicit=path is not None or 'LEGAMER_FFMPEG' in os.environ
    if explicit:
        chosen=path if path is not None else os.environ['LEGAMER_FFMPEG']
        if not chosen:raise RuntimeError('Explicit FFmpeg executable is empty')
        candidates=[chosen]
    else:
        candidates=[]
        extensions=[ext for ext in (os.environ.get('PATHEXT') or '.COM;.EXE').split(os.pathsep) if ext.upper() in ('.COM','.EXE')] if os.name=='nt' else ['']
        for entry in (os.environ.get('PATH') or os.defpath).split(os.pathsep):
            directory=entry.strip('"') if os.name=='nt' else entry
            if not directory:continue  # An empty entry must not implicitly select cwd.
            # A directory-qualified command avoids Windows which() prepending
            # the current directory to every individual PATH-entry search.
            # Python3.10 which() does not append PATHEXT to qualified commands.
            for extension in extensions:
                found=shutil.which(os.path.join(directory,'ffmpeg'+extension),path=directory)
                if found:candidates.append(found)
    rejected=[];seen=set()
    for chosen in candidates:
        executable=str(Path(chosen).resolve());key=os.path.normcase(executable)
        if key in seen:continue
        seen.add(key);reason=None
        if os.name=='nt' and Path(executable).suffix.lower() not in ('.com','.exe'):
            rejected.append(f'{executable}: native .exe/.com required (no shell wrappers)')
            continue
        fingerprint=None
        try:
            st=Path(executable).stat()
            fingerprint=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_mode)
        except OSError:pass  # Preserve ordinary probe/error behavior for unavailable paths.
        with _CAPABILITY_LOCK:cached=_CAPABILITY_CACHE.get(key)
        if fingerprint is not None and cached==fingerprint:return executable
        receipt = FFmpegProbeReceipt(Path(executable))
        if receipt.hit:
            with _CAPABILITY_LOCK:
                if len(_CAPABILITY_CACHE)>=64 and key not in _CAPABILITY_CACHE:_CAPABILITY_CACHE.pop(next(iter(_CAPABILITY_CACHE)))
                _CAPABILITY_CACHE[key]=fingerprint
            return executable
        version_output = b''
        for option in ('-version','-encoders'):
            try:
                result=subprocess.run([executable,'-hide_banner','-loglevel','error',option],stdin=subprocess.DEVNULL,capture_output=True,timeout=10,**_NO_WINDOW)
            except (OSError,subprocess.TimeoutExpired) as exc:
                reason=f'{option}: {type(exc).__name__}: {exc}'
                break
            if result.returncode:
                reason=f"{option} exit {result.returncode}: {result.stderr.decode('utf-8',errors='replace')[-300:]}"
            elif option=='-version':
                version_output = result.stdout
                if not version_output.startswith(b'ffmpeg version '):
                    reason='invalid FFmpeg version signature'
            elif option=='-encoders':
                names={parts[1] for line in result.stdout.splitlines() if len(parts:=line.split())>=2 and len(parts[0])==6 and parts[0].startswith(b'V')}
                if b'libx264' not in names:reason='required libx264 encoder unavailable'
            if reason:break
        if reason is None:
            if fingerprint is not None:
                with _CAPABILITY_LOCK:
                    if len(_CAPABILITY_CACHE)>=64 and key not in _CAPABILITY_CACHE:_CAPABILITY_CACHE.pop(next(iter(_CAPABILITY_CACHE)))
                    _CAPABILITY_CACHE[key]=fingerprint
            receipt.remember_encoder(version_output)
            return executable
        rejected.append(f'{executable}: {reason}')
    detail='; '.join(rejected) if rejected else 'no executable found on PATH'
    raise RuntimeError(('Explicit FFmpeg rejected: ' if explicit else 'No capable FFmpeg on PATH: ')+detail)


def _decode_sync_args(ffmpeg):
    """Probe once per executable revision: old FFmpeg lacks fps_mode, new lacks vsync."""
    try:
        stat=Path(ffmpeg).stat();key=(os.path.normcase(os.path.abspath(ffmpeg)),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    except OSError:key=None
    with _CAPABILITY_LOCK:cached=_DECODE_SYNC_CACHE.get(key) if key is not None else None
    if cached is not None:return cached
    receipt = FFmpegProbeReceipt(Path(ffmpeg).resolve())
    if receipt.mode is not None:
        if key is not None:
            with _CAPABILITY_LOCK:
                if len(_DECODE_SYNC_CACHE)>=64:_DECODE_SYNC_CACHE.clear()
                _DECODE_SYNC_CACHE[key]=receipt.mode
        return receipt.mode
    result=subprocess.run([ffmpeg,'-hide_banner','-h','full'],stdin=subprocess.DEVNULL,capture_output=True,timeout=10,**_NO_WINDOW)
    if result.returncode:raise RuntimeError('FFmpeg decode timing capability probe failed')
    lines=[line.lstrip() for line in result.stdout.splitlines()]
    if any(line.startswith((b'-fps_mode ',b'-fps_mode[')) for line in lines):mode=('-fps_mode','passthrough')
    elif any(line.startswith((b'-vsync ',b'-vsync[')) for line in lines):mode=('-vsync','0')
    else:raise RuntimeError('FFmpeg lacks passthrough timing support')
    if key is not None:
        with _CAPABILITY_LOCK:
            if len(_DECODE_SYNC_CACHE)>=64:_DECODE_SYNC_CACHE.clear()
            _DECODE_SYNC_CACHE[key]=mode
    receipt.remember_mode(mode)
    return mode


MIN_PSNR_DB = 30.0


def video_settings(video_profile='h264_yuv420p',crf=20):
    if video_profile not in ('h264_yuv420p','lossless_rgb'):
        raise ValueError('unknown video profile')
    if type(crf) is not int or not 0<=crf<=51:
        raise ValueError('crf must be an integer in 0..51')
    return dict(video_profile=video_profile,pixel_format='yuv420p' if video_profile=='h264_yuv420p' else 'gbrp',
                crf=crf if video_profile=='h264_yuv420p' else 0,gop=10)


def quality_metrics(original,decoded):
    if original.shape!=decoded.shape or original.dtype!=np.uint8 or decoded.dtype!=np.uint8:
        raise ValueError('video frame shape/dtype mismatch')
    from ..capture.native_vision import quality_sums
    sums=quality_sums(original,decoded)
    if sums is None:
        # Portable exact fallback; no full int32 square temporary.
        delta=np.subtract(original,decoded,dtype=np.int16);flat=delta.ravel(order='K')
        sums=(np.einsum('i,i->',flat,flat,dtype=np.int64,optimize=False),np.sum(np.abs(delta),dtype=np.int64))
    mse=float(sums[0]/original.size)
    return dict(psnr_db=float('inf') if mse==0 else float(10*np.log10(255.0**2/mse)),
                mae=float(sums[1]/original.size))



@stage("quality_verify")
def verify_quality(original,decoded,video_profile):
    # One fixed gate for compressed pixels; lossless requires exact equality.
    metrics=quality_metrics(original,decoded)
    if video_profile=='lossless_rgb':
        # The exact absolute-error sum is zero only when every byte matches.
        # Empty arrays retain the previous pixel-equality result.
        if original.size and metrics['mae'] != 0.:
            raise ValueError('lossless pixel parity failed')
    elif video_profile=='h264_yuv420p':
        if metrics['psnr_db']<MIN_PSNR_DB: raise ValueError('compressed video quality below 30dB PSNR')
    else: raise ValueError('unknown video profile')
    return metrics


@stage("video_encode")
def encode_video(raw_path,output_path,*,ffmpeg,width=256,height=256,fps=20,
                 video_profile='h264_yuv420p',crf=20,timestamps_ns=None):
    settings=video_settings(video_profile,crf)
    if timestamps_ns is not None:
        return encode_vfr(raw_path,output_path,width=width,height=height,fps=fps,settings=settings,timestamps_ns=timestamps_ns)
    codec='libx264' if video_profile=='h264_yuv420p' else 'libx264rgb'
    args=[ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo',
          '-pixel_format','rgb24','-video_size',f'{width}x{height}','-framerate',str(fps),
          '-i',str(raw_path),'-an','-c:v',codec,'-pix_fmt',settings['pixel_format'],
          '-preset','fast','-crf',str(settings['crf']),'-g','10','-keyint_min','10',
          '-sc_threshold','0','-bf','0','-threads','1',str(output_path)]
    result=subprocess.run(args,stdin=subprocess.DEVNULL,capture_output=True,timeout=120,**_NO_WINDOW)
    if result.returncode: raise RuntimeError('H264 encode failed: '+result.stderr.decode('utf-8',errors='replace')[-2000:])


VFR_TIME_BASE_DEN = 1_000_000


def capture_vfr_pts(capture_ns, origin_ns):
    '''Convert a segment-relative capture time to whole microseconds.'''
    return (capture_ns - origin_ns) // (1_000_000_000 // VFR_TIME_BASE_DEN)


def _vfr_pts(timestamps_ns):
    times=list(timestamps_ns)
    if not times or any(type(t) is not int or t<0 for t in times) or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('VFR requires strictly increasing integer capture timestamps')
    pts=[capture_vfr_pts(t,times[0]) for t in times]
    if any(b<=a for a,b in zip(pts,pts[1:])):raise ValueError('VFR timestamps collide at microsecond precision')
    return pts


def _write_vfr(raw_path,output_path,*,width,height,fps,settings,timestamps_ns):
    pts = _vfr_pts(timestamps_ns)
    frame_bytes = width * height * 3
    if Path(raw_path).stat().st_size != len(pts) * frame_bytes:
        raise ValueError('VFR raw frame count mismatch')
    with Path(raw_path).open('rb') as raw:
        frames = (raw.read(frame_bytes) for _ in pts)
        _write_vfr_frames(frames, output_path, width=width, height=height, fps=fps, settings=settings, pts=pts)
    return pts


def _write_vfr_frames(frames, output_path, *, width, height, fps, settings, pts):
    """Encode software H.264 using one frame per validated capture timestamp."""
    from fractions import Fraction
    import av

    duration={p:(pts[i+1]-p if i+1<len(pts) else round(VFR_TIME_BASE_DEN/fps)) for i,p in enumerate(pts)}
    tb=Fraction(1,VFR_TIME_BASE_DEN)
    codec='libx264' if settings['video_profile']=='h264_yuv420p' else 'libx264rgb'
    with av.open(str(output_path),'w') as container:
        stream=container.add_stream(codec,rate=fps)
        stream.width=width;stream.height=height;stream.pix_fmt='rgb24' if settings['video_profile']=='lossless_rgb' else 'yuv420p';stream.time_base=tb
        stream.codec_context.time_base=tb;stream.codec_context.thread_count=1
        stream.options=dict(preset='fast',crf=str(settings['crf']),g='10',keyint_min='10',sc_threshold='0',bf='0')
        for at, payload in zip(pts, frames, strict=True):
            image=np.frombuffer(payload,dtype=np.uint8).reshape(height,width,3)
            frame=av.VideoFrame.from_ndarray(image,format='rgb24');frame.pts=at;frame.time_base=tb
            for packet in stream.encode(frame):
                packet.duration=duration[packet.pts];container.mux(packet)
        for packet in stream.encode():
            packet.duration=duration[packet.pts];container.mux(packet)


def _verify_vfr_frames(path,pts):
    """Decoded presentation times, in order; exhaust to verify count."""
    from fractions import Fraction
    import av
    with av.open(str(path)) as container:
        container.streams.video[0].codec_context.thread_count=1
        count=0
        for frame in container.decode(video=0):
            if (count>=len(pts) or frame.is_corrupt or frame.pts is None
                    or Fraction(frame.pts)*frame.time_base!=Fraction(pts[count],VFR_TIME_BASE_DEN)):
                raise ValueError('VFR muxed presentation timestamps changed or frame corrupt')
            count+=1
            yield frame
        if count!=len(pts):raise ValueError('VFR decoded frame count mismatch')


def encode_vfr(raw_path,output_path,*,width,height,fps,settings,timestamps_ns):
    pts=_write_vfr(raw_path,output_path,width=width,height=height,fps=fps,
                   settings=settings,timestamps_ns=timestamps_ns)
    for _ in _verify_vfr_frames(output_path,pts):
        pass


def _verified_vfr_pixels(path,pts,width,height):
    """Use the same decoded frames for PTS and pixel validation."""
    from av.video.reformatter import VideoReformatter

    reformatter=VideoReformatter()
    frames=_verify_vfr_frames(path,pts)
    try:
        while True:
            with measure('video_decode_read'):
                frame=next(frames,None)
                if frame is None:return
                if (frame.width,frame.height)!=(width,height):
                    raise ValueError('decoded video geometry mismatch')
                pixels=reformatter.reformat(frame,format='rgb24').to_ndarray().transpose(2,0,1)
            yield pixels
    finally:
        frames.close()


def decode_vfr_range(path, timestamps_us, *, width, height, copy=True):
    """Seek and yield CHW frames. With copy=False, retain the packed RGB backing."""
    from fractions import Fraction
    import av
    from av.video.reformatter import VideoReformatter

    expected = tuple(Fraction(t, VFR_TIME_BASE_DEN) for t in timestamps_us)
    reformatter = VideoReformatter()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        container.seek(expected[0]//stream.time_base, stream=stream, backward=True, any_frame=False)
        index = 0
        for frame in container.decode(video=0):
            if frame.pts is None or frame.is_corrupt:
                raise ValueError('VFR seek returned a corrupt or untimed frame')
            actual = frame.pts*frame.time_base
            if actual<expected[0]:
                continue
            if actual!=expected[index]:
                raise ValueError('VFR seek presentation timestamp mismatch')
            if (frame.width,frame.height)!=(width,height):
                raise ValueError('decoded video geometry mismatch')
            packed=reformatter.reformat(frame,format='rgb24').to_ndarray()
            image = packed.transpose(2, 0, 1)
            yield np.ascontiguousarray(image) if copy else image
            index+=1
            if index==len(expected):
                return
        raise ValueError('missing VFR frames in requested range')


@contextmanager
def _video_process(args, **kwargs):
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **kwargs)
    try:
        yield process
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)


def _read_rgb_frame(stream, width, height, *, truncated):
    """Return one bytes-backed HWC frame, or None at a clean EOF."""
    remaining = width * height * 3
    parts = []
    while remaining:
        with measure('video_decode_read'):
            part = stream.read(remaining)
        if not part:
            if parts:
                raise ValueError(truncated)
            return None
        parts.append(part)
        remaining -= len(part)
    if not parts:
        return None
    return np.frombuffer(b''.join(parts), dtype=np.uint8).reshape(height, width, 3)


def decode_frames(path,*,ffmpeg,width=256,height=256,copy=True):
    """CHW frames; copy=False gives a read-only bytes-backed view for verification."""
    args = [ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-threads','1',
            '-i',str(path),'-f','rawvideo','-pix_fmt','rgb24',*_decode_sync_args(ffmpeg),'-threads','1','pipe:1']
    with _video_process(args, stdin=subprocess.DEVNULL, **_NO_WINDOW) as process:
        while (image := _read_rgb_frame(process.stdout, width, height, truncated='truncated decoded frame')) is not None:
            frame = image.transpose(2, 0, 1)
            yield frame.copy() if copy else frame
        if process.wait(timeout=10):
            raise ValueError('video decode failed')
