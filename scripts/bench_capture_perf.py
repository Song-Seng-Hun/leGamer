"""Synthetic1080p ABBA copy benchmark; no capture, model or OS input.

--baseline-dir must be a trusted local snapshot containing the pre-change
modern.py and vision_geometry.py. Only WinMM timer sampling calls a native API.
"""
import argparse,ctypes as C,hashlib,importlib.util,json,os,statistics,sys,threading,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from legamer.capture import modern
from legamer.capture.backend import WindowState
from legamer.core.vision_geometry import LetterboxTransform
from legamer.runtime.async_pipeline import _timer_period


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module


def summary(values):return dict(p50_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),samples=len(values))


def compare(before,after,rounds):
    for _ in range(3):before();after()
    samples=[[],[]]
    for _ in range(rounds):
        for label,fn in ((0,before),(1,after),(1,after),(0,before)):
            start=time.perf_counter_ns();fn();samples[label].append((time.perf_counter_ns()-start)/1e6)
    a,b=map(summary,samples)
    return dict(before=a,after=b,speedup=a['p50_ms']/b['p50_ms'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--baseline-dir',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--rounds',type=int,default=12)
    args=parser.parse_args();assert 3<=args.rounds<=100
    old=load('legamer.capture._trusted_perf_baseline',args.baseline_dir/'modern.py')
    geom=load('legamer.core._trusted_perf_geometry',args.baseline_dir/'vision_geometry.py')
    raw=np.random.default_rng(1729).integers(0,256,(1080,1920,4),dtype=np.uint8);raw[:,:,3]=255
    state=WindowState(123,42,width=1920,height=1080)
    def bounds(hwnd,attribute,ptr,size):ptr._obj.left=0;ptr._obj.top=0;ptr._obj.right=1920;ptr._obj.bottom=1080;return 0
    api=SimpleNamespace(DwmGetWindowAttribute=bounds)
    def instance(cls,kind):
        obj=cls.__new__(cls);obj.target_kind=kind;obj.latest=None;obj.at=0.;obj.lock=threading.Lock();obj.ready=threading.Event();obj.closed=False;obj.control=None;obj.dwmapi=api
        obj.capture=SimpleNamespace(acquire_frame=lambda **kw:None)
        return obj
    a=instance(old.NativeFrames,'window');b=instance(modern.NativeFrames,'window');frame=SimpleNamespace(frame_buffer=raw)
    def old_callback():
        with a.lock:a.latest=frame.frame_buffer[:,:,:3][:,:,::-1].copy();a.at=time.monotonic()
        a.ready.set()
    def new_callback():b._on_frame_arrived(frame,None)
    old_callback();new_callback()
    old_dll=C.WinDLL if os.name=='nt' else None
    # Isolate metadata syscall cost: both paths use identical synthetic DWM bounds.
    C.WinDLL=lambda name:api
    try:
        transform=LetterboxTransform.from_source((1080,1920));old_transform=geom.LetterboxTransform.from_source((1080,1920))
        def old_window():
            image=a.grab(state);assert image.max()>8;return old_transform.apply(image)
        def new_window():
            image=b.grab_hwc(state);assert image.max()>8;return transform.apply_hwc(image)
        assert np.array_equal(old_window(),new_window())
        result=dict(method='synthetic seeded1080p CPU, ABBA, exactPillow pixels; nativecapture/GPU excluded',rounds=args.rounds,
                    callback=compare(old_callback,new_callback,args.rounds),wgc_consume=compare(old_window,new_window,args.rounds))
        a.target_kind=b.target_kind='monitor';a.latest=raw[:,:,:3][:,:,::-1].copy();b.latest=raw[:,:,:3].copy()
        assert np.array_equal(old_window(),new_window())
        result['dxgi_static_consume']=compare(old_window,new_window,args.rounds)
        rgb=a.latest;chw=rgb.transpose(2,0,1).copy();assert np.array_equal(old_transform.apply(chw),transform.apply_hwc(rgb))
        result['letterbox_only']=compare(lambda:old_transform.apply(chw),lambda:transform.apply_hwc(rgb),args.rounds)
    finally:
        if old_dll is not None:C.WinDLL=old_dll
        else:del C.WinDLL
    def sleeps():
        samples=[]
        for _ in range(60):
            start=time.perf_counter_ns();time.sleep(.003);samples.append((time.perf_counter_ns()-start)/1e6)
        return summary(samples)
    result['sleep3ms_before']=sleeps()
    with _timer_period() as requested:result['timer_request_succeeded']=requested;result['sleep3ms_with_request']=sleeps()
    result['platform']=dict(python=sys.version,os=os.name,numpy=np.__version__)
    result['baseline_sha256']={n:hashlib.sha256((args.baseline_dir/n).read_bytes()).hexdigest() for n in ('modern.py','vision_geometry.py')}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
