"""Explicit selected-window recorder. Screen only; no input observer hooks by default."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from legamer.capture.backend import Win32Backend,QPCClock
from legamer.capture.session import CaptureSession


def select_window(windows,query):
    if not query:raise ValueError('nonempty title query required')
    matches=[w for w in windows if query.casefold() in w['title'].casefold()]
    if len(matches)!=1:raise ValueError(f'title query matched {len(matches)} windows; choose an explicit HWND')
    return matches[0]['hwnd']


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--list-windows',action='store_true');choice=ap.add_mutually_exclusive_group()
    choice.add_argument('--hwnd',type=lambda s:int(s,0));choice.add_argument('--title-contains')
    ap.add_argument('--output-dir',type=Path);ap.add_argument('--duration',type=float,default=30.)
    ap.add_argument('--segment-frames',type=int,default=120);ap.add_argument('--segment-seconds',type=float,default=10.)
    ap.add_argument('--video-profile',choices=['h264_yuv420p','lossless_rgb'],default='h264_yuv420p')
    ap.add_argument('--goal-text',default='');args=ap.parse_args()
    import math
    if not math.isfinite(args.duration) or args.duration<=0:ap.error('duration must be finite and positive')
    backend=Win32Backend()
    if args.list_windows:
        print(json.dumps(backend.list_windows(),ensure_ascii=False));return
    if args.output_dir is None or (args.hwnd is None and args.title_contains is None):ap.error('capture requires output-dir and an explicit HWND or unambiguous title')
    hwnd=args.hwnd if args.hwnd is not None else select_window(backend.list_windows(),args.title_contains)
    clock=QPCClock();deadline=clock.now_ns()+int(args.duration*1e9);next_ns=clock.now_ns();period=50_000_000
    with CaptureSession(args.output_dir,hwnd,backend=backend,clock=clock,goal_text=args.goal_text,
        segment_max_frames=args.segment_frames,segment_max_seconds=args.segment_seconds,video_profile=args.video_profile) as session:
        try:
            while clock.now_ns()<deadline:
                now=clock.now_ns()
                if now<next_ns:time.sleep(min((next_ns-now)/1e9,.05));continue
                missed=(now-next_ns)//period
                if missed:session.record_drop('schedule_lag',int(missed));next_ns=now
                session.poll();next_ns+=period
                if not backend.status(hwnd).valid:break
        except KeyboardInterrupt:pass
    print(json.dumps(dict(session_id=session.session_id,segments=session.segment_index,drops=session.drop_count,
        journal=str(session.journal_path),input_capture_enabled=False)))

if __name__=='__main__':main()
