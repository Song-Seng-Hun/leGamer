"""CPU planner ABBA and simulated5ms pacing; never calls an OS input API."""
import argparse,json,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from legamer.exec.spline import plan_substeps,AbortEvent
from legamer.runtime.async_pipeline import _timer_period

def stats(values):
    values=sorted(values);return dict(p50=statistics.median(values),p95=values[round((len(values)-1)*.95)],samples=len(values))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    kw=dict(prev_d=(17.3,9.2),next_d=(8.,12.),carry=(.3,-.2),substeps=10)
    a=plan_substeps(27.1,15.3,backend='rust',**kw);b=plan_substeps(27.1,15.3,backend='python',**kw);assert a[:2]==b[:2]
    for backend in ('rust','python'):
        for _ in range(20):plan_substeps(27.1,15.3,backend=backend,**kw)
    times={'rust':[],'python':[]}
    for _ in range(1000):
        for backend in ('python','rust','rust','python'):
            at=time.perf_counter_ns();plan_substeps(27.1,15.3,backend=backend,**kw);times[backend].append((time.perf_counter_ns()-at)/1000)
    result=dict(scope='CPU API planner latency, ABBA1000rounds; native OS dispatch/jitter untested',latency_us={k:stats(v) for k,v in times.items()},timed_calls_per_s={k:1e6/statistics.mean(v) for k,v in times.items()})
    event=AbortEvent();jitter=[];periods=[]
    with _timer_period() as acquired:
        result['timer_requested']=acquired
        for _ in range(20):
            start=time.perf_counter();last=start;x=y=0
            for k,(dx,dy) in enumerate(a[0]):
                target=start+(k+1)*.005;event.wait(max(0.,target-time.perf_counter()));now=time.perf_counter()
                x+=dx;y+=dy;jitter.append((now-target)*1000);periods.append((now-last)*1000);last=now
            assert (x,y)==(27,15)
    result['python_fake_pacer_deadline_lateness_ms']=stats(jitter);result['python_fake_pacer_intervals_ms']=stats(periods)
    result['note']='Fake accumulator only, no desktop input. This measures Python soft pacing, not native Rust dispatch timing or a hard real-time5ms guarantee.'
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
