"""Explicit selected-window recorder. Screen only; no input observer hooks by default."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from legamer.capture.backend import Win32Backend,QPCClock
from legamer.capture.session import CaptureSession
from legamer.dataset.mixed import resolve_game_folder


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
    ap.add_argument('--auto-game-dir',action='store_true',help='store under <output-dir>/<process_name> automatically')
    ap.add_argument('--max-long-side',type=int,default=None,help='aspect-preserving long side in pixels (0 for legacy 256x256)')
    ap.add_argument('--segment-frames',type=int,default=120);ap.add_argument('--segment-seconds',type=float,default=10.)
    ap.add_argument('--video-profile',choices=['h264_yuv420p','lossless_rgb'],default=None)
    ap.add_argument('--action-format',choices=['action-v1','action-v2'],default='action-v1')
    ap.add_argument('--motion-profile',choices=['UI_PIXEL','GAME_RAW_COUNTS'],default='UI_PIXEL')
    ap.add_argument('--motion-range',type=float,default=None)
    ap.add_argument('--goal-source',choices=['user','sys2','self'],default=None,help='v2 source tag (default user); legacy v1 remains untagged')
    ap.add_argument('--capture-input',action='store_true',help='opt in to focused-target physical input observation')
    ap.add_argument('--control-source',choices=['demo','policy','user_takeover'],default='demo')
    ap.add_argument('--split',choices=['train','eval'],default='train')
    ap.add_argument('--goal-text',default='');args=ap.parse_args()
    if args.action_format=='action-v1' and args.goal_source is not None:ap.error('--goal-source requires action-v2')
    import math
    if not math.isfinite(args.duration) or args.duration<=0:ap.error('duration must be finite and positive')
    if args.control_source!='demo' and not args.capture_input:ap.error('control-source requires capture-input')
    from legamer.core.vision_geometry import CANVAS_HW,LEGACY_SQUARE_HW,RECIPE
    side=args.max_long_side if args.max_long_side is not None else max(CANVAS_HW)
    contract=None;motion=None
    if args.action_format=='action-v2':
        from legamer.core.deployment import DeploymentContract
        if not args.capture_input:ap.error('v2 requires input capture')
        from legamer.core.action_v2 import MotionSpec
        limit=args.motion_range or (256. if args.max_long_side==0 else 8192.)
        motion=MotionSpec(args.motion_profile,'physical_px' if args.motion_profile=='UI_PIXEL' else 'raw_count',(limit,limit),'client-physical:identity-v1' if args.motion_profile=='UI_PIXEL' else 'raw-counts:identity-v1')
        recipe=dict(frame_size=CANVAS_HW,spatial_recipe=RECIPE) if side==max(CANVAS_HW) else dict(frame_size=LEGACY_SQUARE_HW,spatial_recipe='full-target-bilinear-square-v1')
        contract=DeploymentContract(motion=motion,action_profile=motion.profile,recording_encoding=args.video_profile or 'h264_yuv420p',recording_crf=0 if args.video_profile=='lossless_rgb' else 20,**recipe).to_dict()
    if args.action_format=='action-v1' and args.motion_profile!='UI_PIXEL':ap.error('raw counts require v2')
    backend=Win32Backend(max_long_side=None if side<=0 else side)
    if side==max(CANVAS_HW):
        from legamer.capture.modern import ModernCaptureBackend
        backend=ModernCaptureBackend(Win32Backend(frame_size=CANVAS_HW))
    if args.list_windows:
        print(json.dumps(backend.list_windows(),ensure_ascii=False));return
    if args.output_dir is None or (args.hwnd is None and args.title_contains is None):ap.error('capture requires output-dir and an explicit HWND or unambiguous title')
    hwnd=args.hwnd if args.hwnd is not None else select_window(backend.list_windows(),args.title_contains)
    output_dir=args.output_dir
    process=''
    if args.auto_game_dir:
        state=backend.status(hwnd)
        process=backend.process_name(state.pid)
        output_dir=resolve_game_folder(args.output_dir,process)
    clock=QPCClock();deadline=clock.now_ns()+int(args.duration*1e9);next_ns=clock.now_ns();period=50_000_000
    observer=None
    if args.capture_input:
        from legamer.capture.input_observer import Win32InputObserver
        if args.action_format=='action-v2':
            from legamer.capture.raw_input import RawInputObserver
            observer=RawInputObserver(hwnd,backend,clock,enabled=True,control_source=args.control_source,action_format='action-v2',motion_profile=args.motion_profile)
        else:observer=Win32InputObserver(hwnd,backend,clock,enabled=True,control_source=args.control_source,action_format=args.action_format)
    with CaptureSession(output_dir,hwnd,backend=backend,clock=clock,goal_text=args.goal_text,
        segment_max_frames=args.segment_frames,segment_max_seconds=args.segment_seconds,video_profile=args.video_profile or 'h264_yuv420p',observer=observer,split=args.split,action_format=args.action_format,deployment_contract=contract,goal_source=args.goal_source,motion=motion,async_seal=True) as session:
        try:
            if observer:observer.start()
            while clock.now_ns()<deadline:
                now=clock.now_ns()
                if now<next_ns:time.sleep(min((next_ns-now)/1e9,.05));continue
                missed=(now-next_ns)//period
                if missed:session.record_drop('schedule_lag',int(missed));next_ns=now
                session.poll();next_ns+=period
                if not backend.status(hwnd).valid:break
        except KeyboardInterrupt:pass
    if hasattr(backend,'close'):backend.close()
    print(json.dumps(dict(session_id=session.session_id,segments=session.segment_index,drops=session.drop_count,
        output_dir=str(output_dir),process_name=process,
        journal=str(session.journal_path),input_capture_enabled=args.capture_input)))

if __name__=='__main__':main()
