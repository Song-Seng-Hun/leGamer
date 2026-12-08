"""Explicit CPU FFmpeg backend. No shell, hardware encoder or silent fallback."""
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

# The tray runs under pythonw (no console): without this each console ffmpeg call flashes a black window on Windows.
_NO_WINDOW={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}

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
        for option in ('-version','-encoders'):
            try:
                result=subprocess.run([executable,'-hide_banner','-loglevel','error',option],stdin=subprocess.DEVNULL,capture_output=True,timeout=10,**_NO_WINDOW)
            except (OSError,subprocess.TimeoutExpired) as exc:
                reason=f'{option}: {type(exc).__name__}: {exc}'
                break
            if result.returncode:
                reason=f"{option} exit {result.returncode}: {result.stderr.decode('utf-8',errors='replace')[-300:]}"
            elif option=='-version' and not result.stdout.startswith(b'ffmpeg version '):
                reason='invalid FFmpeg version signature'
            elif option=='-encoders':
                names={parts[1] for line in result.stdout.splitlines() if len(parts:=line.split())>=2 and len(parts[0])==6 and parts[0].startswith(b'V')}
                if b'libx264' not in names:reason='required libx264 encoder unavailable'
            if reason:break
        if reason is None:return executable
        rejected.append(f'{executable}: {reason}')
    detail='; '.join(rejected) if rejected else 'no executable found on PATH'
    raise RuntimeError(('Explicit FFmpeg rejected: ' if explicit else 'No capable FFmpeg on PATH: ')+detail)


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
    delta=original.astype(np.float64)-decoded.astype(np.float64)
    mse=float(np.mean(delta*delta))
    return dict(psnr_db=float('inf') if mse==0 else float(10*np.log10(255.0**2/mse)),
                mae=float(np.mean(np.abs(delta))))


def verify_quality(original,decoded,video_profile):
    # One fixed gate for compressed pixels; lossless requires exact equality.
    metrics=quality_metrics(original,decoded)
    if video_profile=='lossless_rgb':
        if not np.array_equal(original,decoded): raise ValueError('lossless pixel parity failed')
    elif video_profile=='h264_yuv420p':
        if metrics['psnr_db']<MIN_PSNR_DB: raise ValueError('compressed video quality below 30dB PSNR')
    else: raise ValueError('unknown video profile')
    return metrics


def encode_video(raw_path,output_path,*,ffmpeg,width=256,height=256,fps=20,
                 video_profile='h264_yuv420p',crf=20):
    settings=video_settings(video_profile,crf)
    codec='libx264' if video_profile=='h264_yuv420p' else 'libx264rgb'
    args=[ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo',
          '-pixel_format','rgb24','-video_size',f'{width}x{height}','-framerate',str(fps),
          '-i',str(raw_path),'-an','-c:v',codec,'-pix_fmt',settings['pixel_format'],
          '-preset','fast','-crf',str(settings['crf']),'-g','10','-keyint_min','10',
          '-sc_threshold','0','-bf','0','-threads','1',str(output_path)]
    result=subprocess.run(args,stdin=subprocess.DEVNULL,capture_output=True,timeout=120,**_NO_WINDOW)
    if result.returncode: raise RuntimeError('H264 encode failed: '+result.stderr.decode('utf-8',errors='replace')[-2000:])


def decode_frames(path,*,ffmpeg,width=256,height=256):
    process=subprocess.Popen([ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-threads','1',
                              '-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'],
                             stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,**_NO_WINDOW)
    size=width*height*3
    try:
        while True:
            parts=[]; remaining=size
            while remaining:
                part=process.stdout.read(remaining)
                if not part: break
                parts.append(part); remaining-=len(part)
            if not parts: break
            if remaining: raise ValueError('truncated decoded frame')
            yield np.frombuffer(b''.join(parts),dtype=np.uint8).reshape(height,width,3).transpose(2,0,1).copy()
        if process.wait(timeout=10): raise ValueError('video decode failed')
    finally:
        process.stdout.close()
        if process.poll() is None: process.kill()
        process.wait(timeout=10)
