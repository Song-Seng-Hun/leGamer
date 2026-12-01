"""Explicit CPU FFmpeg backend. No shell, hardware encoder or silent fallback."""
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np


def ffmpeg_path(path=None):
    chosen=path or os.environ.get('LEGAMER_FFMPEG') or shutil.which('ffmpeg')
    if not chosen: raise RuntimeError('FFmpeg missing: pass ffmpeg= or set LEGAMER_FFMPEG')
    executable=str(Path(chosen).resolve())
    result=subprocess.run([executable,'-version'],capture_output=True,timeout=10)
    if result.returncode or not result.stdout.startswith(b'ffmpeg version '):
        raise RuntimeError('FFmpeg backend is unusable; select a working executable explicitly')
    return executable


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
    result=subprocess.run(args,capture_output=True,timeout=120)
    if result.returncode: raise RuntimeError('H264 encode failed: '+result.stderr.decode('utf-8',errors='replace')[-2000:])


def decode_frames(path,*,ffmpeg,width=256,height=256):
    process=subprocess.Popen([ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-threads','1',
                              '-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'],
                             stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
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
