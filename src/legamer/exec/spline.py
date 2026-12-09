"""Lazy Rust motion planner/executor with the same bounded Python math.

Import performs no native DLL/timer calls. Relative counts never imply observed
cursor pixels. Native execution is opt-in through the armed controller only.
"""
import ctypes as C
import math,os,threading
from pathlib import Path

_native=None

def _load_native():
    global _native
    if os.environ.get('LEGAMER_NO_RUST_RT')=='1':return None
    if _native is not None:return _native
    path=Path(__file__).with_name('_native')/'legamer_rt.dll'
    if not path.is_file():return None
    lib=C.CDLL(str(path))
    lib.legamer_rt_version.argtypes=[];lib.legamer_rt_version.restype=C.c_uint32
    if lib.legamer_rt_version()!=1:raise RuntimeError('unsupported leGamer Rust runtime; rebuild scripts/build_rust_rt.py')
    lib.legamer_pchip_substeps.argtypes=[C.c_double,C.c_double,C.c_int32,C.c_double,C.c_double,C.c_int32,C.c_double,C.c_double,C.c_double,C.c_double,C.c_int32,C.c_int32,C.POINTER(C.c_int32),C.POINTER(C.c_int32),C.POINTER(C.c_double),C.POINTER(C.c_double)]
    lib.legamer_pchip_substeps.restype=C.c_int32
    lib.legamer_rt_request_stop.argtypes=[C.POINTER(C.c_int32)];lib.legamer_rt_request_stop.restype=None
    _native=lib;return lib

def _chord(x,y):
    hi=max(abs(x),abs(y));lo=min(abs(x),abs(y))
    if hi==0.:return 0.
    r=lo/hi;return hi*math.sqrt(1.+r*r)

def _tangent(a,b,ha,hb):
    if a==0. or b==0. or (a>0.)!=(b>0.):return 0.
    scale=max(ha,hb);ha/=scale;hb/=scale;w1=2.*hb+ha;w2=hb+2.*ha
    return (w1+w2)/(w1/a+w2/b)

def _progress(u,axis,d,prev,next_d,mode):
    if mode=='off':return u
    hp=_chord(*prev) if prev is not None else 0.;hn=_chord(*next_d) if next_d is not None else 0.
    u2=u*u;u3=u2*u
    if hp==0. and hn==0.:
        u4=u3*u;u5=u4*u;return min(1.,max(0.,10.*u3-15.*u4+6.*u5))
    h=_chord(*d);delta=d[axis]
    if h==0. or delta==0.:return u
    slope=delta/h
    m0=slope if prev is None else 0. if hp==0. else _tangent(prev[axis]/hp,slope,hp,h)
    m1=slope if next_d is None else 0. if hn==0. else _tangent(slope,next_d[axis]/hn,h,hn)
    a=min(3.,max(0.,m0*h/delta));b=min(3.,max(0.,m1*h/delta))
    return min(1.,max(0.,(-2.*u3+3.*u2)+(u3-2.*u2+u)*a+(u3-u2)*b))

def plan_substeps(dx,dy,*,prev_d=None,next_d=None,carry=(0.,0.),substeps=10,mode='pchip',backend='auto'):
    if type(substeps) is not int or not 1<=substeps<=64 or mode not in ('off','pchip') or backend not in ('auto','python','rust'):raise ValueError('invalid substep count/mode/backend')
    d=(float(dx),float(dy));carry=tuple(map(float,carry));prev=tuple(map(float,prev_d)) if prev_d is not None else None;next_d=tuple(map(float,next_d)) if next_d is not None else None
    if len(carry)!=2 or (prev is not None and len(prev)!=2) or (next_d is not None and len(next_d)!=2) or not all(math.isfinite(v) for v in (*d,*carry,*(prev or ()),*(next_d or ()))):raise ValueError('finite XY deltas/carry required')
    if not all(math.isfinite(_chord(*v)) for v in (d,prev,next_d) if v is not None):raise ValueError('unrepresentable chord geometry')
    sums=(d[0]+carry[0],d[1]+carry[1])
    if not all(math.isfinite(v) and -2**31<=round(v)<2**31 for v in sums):raise ValueError('motion total outside signed32 range')
    totals=tuple(round(v) for v in sums)
    lib=_load_native() if backend!='python' else None
    if backend=='rust' and lib is None:raise RuntimeError('Rust runtime unavailable; run scripts/build_rust_rt.py')
    if lib is not None:
        xs=(C.c_int32*substeps)();ys=(C.c_int32*substeps)();cx=C.c_double();cy=C.c_double()
        code=lib.legamer_pchip_substeps(*d,int(prev is not None),*(prev or (0.,0.)),int(next_d is not None),*(next_d or (0.,0.)),*carry,substeps,int(mode=='pchip'),xs,ys,C.byref(cx),C.byref(cy))
        if code:raise ValueError('Rust planner rejected motion arguments')
        return tuple(zip(xs,ys)),(cx.value,cy.value),'rust'
    last=[0,0];result=[]
    for k in range(substeps):
        at=[]
        for axis in range(2):
            p=(k+1)/substeps if totals==(0,0) else _progress((k+1)/substeps,axis,d,prev,next_d,mode)
            if not math.isfinite(p):raise ValueError('unrepresentable chord geometry')
            value=totals[axis] if k==substeps-1 else round(totals[axis]*p)
            at.append(max(last[axis],min(totals[axis],value)) if totals[axis]>=0 else min(last[axis],max(totals[axis],value)))
        result.append((at[0]-last[0],at[1]-last[1]));last=at
    return tuple(result),(sums[0]-totals[0],sums[1]-totals[1]),'python'

class AbortEvent(threading.Event):
    """Event with one native atomic-store hook; no polling thread or DLL at init."""
    def __init__(self):super().__init__();self._native_set=None
    def set(self):
        super().set();callback=self._native_set
        if callback is not None:callback()
    def bind_native(self,callback):
        self._native_set=callback
        if callback is not None and self.is_set():callback()


def execute_win32_substeps(deltas,*,hwnd,pid,geometry,cursor,relative=False,stop_event,lease_us,duration_us=50_000,armed=False):
    """Explicit armed native call; returns exact completed prefix even on abort.

    Completed slots include zero deltas. Returned relative coordinates are only
    cumulative counts, never an observed OS cursor. No tests call SendInput.
    """
    if armed is not True:raise PermissionError('native spline execution requires explicit arming')
    if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1':raise PermissionError('native input prohibited by test guard')
    if not isinstance(stop_event,AbortEvent):raise ValueError('native execution requires the hooked AbortEvent')
    lib=_load_native()
    if lib is None:return None
    if not 1<=len(deltas)<=64 or type(duration_us) is not int or not 1<=duration_us<=1_000_000 or type(lease_us) is not int or lease_us<1:raise ValueError('invalid execution budget')
    if type(hwnd) is not int or not 0<hwnd<2**(C.sizeof(C.c_void_p)*8) or type(pid) is not int or not 0<pid<2**32 or type(relative) is not bool or not all(math.isfinite(v) for v in cursor):raise ValueError('invalid native binding/cursor')
    if len(geometry)!=4 or len(cursor)!=2 or any(type(v) is not int or not -2**31<=v<2**31 for v in geometry) or any(type(v) is not int or not -2**31<=v<2**31 for pair in deltas for v in pair):raise ValueError('signed32 geometry/substeps required')
    fn=lib.legamer_execute_substeps_win32
    ptr=C.POINTER(C.c_int32);dptr=C.POINTER(C.c_double)
    fn.argtypes=[ptr,ptr,C.c_int32,C.c_uint32,C.c_size_t,C.c_uint32,C.c_int32,C.c_int32,C.c_int32,C.c_int32,C.c_int32,C.c_double,C.c_double,ptr,C.c_uint64,C.c_int32,ptr,dptr,dptr];fn.restype=C.c_int32
    n=len(deltas);xs=(C.c_int32*n)(*(v[0] for v in deltas));ys=(C.c_int32*n)(*(v[1] for v in deltas))
    flag=C.c_int32();done=C.c_int32();x=C.c_double(cursor[0]);y=C.c_double(cursor[1])
    stop_event.bind_native(lambda:lib.legamer_rt_request_stop(C.byref(flag)))
    try:status=fn(xs,ys,n,duration_us,hwnd,pid,*geometry,int(relative),*cursor,C.byref(flag),lease_us,1,C.byref(done),C.byref(x),C.byref(y))
    finally:stop_event.bind_native(None)
    return dict(status=status,executed=done.value,cursor=(x.value,y.value))
