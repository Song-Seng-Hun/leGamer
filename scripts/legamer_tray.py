"""Windows tray recorder; --demo-hud previews without capture, hooks or STT service."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('E:/datasets/legamer_ui'))
    parser.add_argument('--max-long-side',type=int,default=None,help='aspect-preserving long side in pixels (0 for legacy 256x256)')
    parser.add_argument('--no-auto-game-dir',action='store_true',help='store directly under --output-dir without per-process subfolders')
    parser.add_argument('--demo-hud',action='store_true');parser.add_argument('--export-preview',type=Path)
    parser.add_argument('--game-name',help='session-only manual game folder name; never automatically remembers an exe alias')
    parser.add_argument('--action-format',choices=['action-v1','action-v2'],default='action-v1')
    parser.add_argument('--motion-profile',choices=['UI_PIXEL','GAME_RAW_COUNTS'],default='UI_PIXEL')
    parser.add_argument('--motion-range',type=float,default=8192.,help='explicit physical pixels or raw counts per axis, stored in v2 recipe')
    parser.add_argument('--no-input-capture',action='store_true',help='screen-only recording; disable supervised keyboard/mouse labels')
    parser.add_argument('--record-audio',action='store_true',help='Opt-in microphone FLAC sidecars; CPU-only transient subtitle preview')
    parser.add_argument('--no-live-subtitles',action='store_true',help='disable CPU tiny microphone preview; inference text unchanged')
    parser.add_argument('--live-subtitle-model',type=Path,default=Path('E:/AI-Assets/stt_models/whisper-tiny-live'),help='provisioned local multilingual tiny model; never downloaded while recording')
    parser.add_argument('--good-hotkey',default='Ctrl+Alt+F9',help='quality mark; empty string disables')
    parser.add_argument('--mistake-hotkey',default='Ctrl+Alt+F10',help='quality mark; empty string disables')
    from legamer.runtime.feedback_bridge import ANTI_CHEAT_NOTICE
    parser.add_argument('--feedback-bridge-port',type=int,help='opt-in loopback UDP mod bridge. '+ANTI_CHEAT_NOTICE)
    parser.add_argument('--quit-after',type=float)
    parser.add_argument('--preview-empty-subtitle',action='store_true',help='export the preview with no live subtitle')
    parser.add_argument("--profile-recording",action="store_true",help="record stage timings to <dataset>/performance/<session>.json; no extra screen/audio capture")
    args=parser.parse_args()
    if args.profile_recording:
        import os
        os.environ["LEGAMER_CAPTURE_PROFILE"]="1"
    if args.action_format=='action-v2' and args.no_input_capture:parser.error('v2 requires input capture')
    if args.action_format=='action-v1' and args.motion_profile!='UI_PIXEL':parser.error('raw counts require v2')
    from legamer.core.vision_geometry import CANVAS_HW
    if args.max_long_side is None:args.max_long_side=max(CANVAS_HW)
    from legamer.core.action_v2 import MotionSpec
    motion=MotionSpec(args.motion_profile,'physical_px' if args.motion_profile=='UI_PIXEL' else 'raw_count',(args.motion_range,args.motion_range),'client-physical:identity-v1' if args.motion_profile=='UI_PIXEL' else 'raw-counts:identity-v1') if args.action_format=='action-v2' else None
    if (args.export_preview or args.quit_after is not None) and not args.demo_hud:parser.error('preview export/timed exit require --demo-hud')
    if args.preview_empty_subtitle and not args.export_preview:parser.error('--preview-empty-subtitle requires --export-preview')
    if not args.demo_hud:   # one tray recorder per desktop session; the demo preview is exempt
        from legamer.ui.native import single_instance
        instance=single_instance()
        if instance is None:print('leGamer 트레이가 이미 실행 중입니다. (already running)',file=sys.stderr);raise SystemExit(3)
    from PySide6.QtWidgets import QApplication,QMessageBox
    from PySide6.QtCore import QTimer
    if args.feedback_bridge_port is not None:
        if args.demo_hud:parser.error('mod bridge requires a recording session, not demo mode')
        if not 1024 <= args.feedback_bridge_port <= 65535:
            parser.error('feedback bridge port must be 1024..65535')
    application=QApplication(sys.argv[:1])
    from legamer.core.runtime_tuning import RuntimeTuningError,runtime_tuning
    from legamer.ui.native import native_allowed
    try:
        runtime_tuning()
    except RuntimeTuningError as error:
        if sys.stderr is not None:
            print(str(error),file=sys.stderr)
        if not args.demo_hud and native_allowed() and application.platformName() not in ('offscreen','minimal'):
            QMessageBox.critical(None,'leGamer 실행 설정 오류',str(error))
        raise SystemExit(2) from None
    from legamer.ui.app import TrayApp
    shell=TrayApp(args.output_dir,demo=args.demo_hud,
        max_long_side=None if args.max_long_side<=0 else args.max_long_side,auto_game_dir=not args.no_auto_game_dir,good_hotkey=args.good_hotkey,mistake_hotkey=args.mistake_hotkey,feedback_bridge_port=args.feedback_bridge_port,record_audio=args.record_audio,capture_input=not args.no_input_capture,game_name=args.game_name,action_format=args.action_format,motion=motion,live_subtitles=not args.no_live_subtitles,live_subtitle_model=args.live_subtitle_model)
    if args.export_preview:
        args.export_preview.parent.mkdir(parents=True,exist_ok=True)
        extra={'subtitle_text':''} if args.preview_empty_subtitle else {}
        QTimer.singleShot(100,lambda:shell.export_preview(args.export_preview,**extra))
    if args.quit_after is not None:QTimer.singleShot(max(200,int(args.quit_after*1000)),application.quit)
    raise SystemExit(application.exec())
if __name__=='__main__':main()
