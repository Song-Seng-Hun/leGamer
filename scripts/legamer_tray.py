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
    parser.add_argument('--no-input-capture',action='store_true',help='screen-only recording; disable supervised keyboard/mouse labels')
    parser.add_argument('--record-audio',action='store_true',help='Opt-in microphone WAV sidecars; no STT/GPU while recording')
    parser.add_argument('--good-hotkey',default='Ctrl+Alt+F9',help='quality mark; empty string disables')
    parser.add_argument('--mistake-hotkey',default='Ctrl+Alt+F10',help='quality mark; empty string disables')
    from legamer.runtime.feedback_bridge import ANTI_CHEAT_NOTICE
    parser.add_argument('--feedback-bridge-port',type=int,help='opt-in loopback UDP mod bridge. '+ANTI_CHEAT_NOTICE)
    parser.add_argument('--quit-after',type=float)
    parser.add_argument('--preview-empty-subtitle',action='store_true',help='export the preview with no live subtitle')
    args=parser.parse_args()
    if args.action_format=='action-v2' and (args.no_input_capture or args.max_long_side not in (None,0)):parser.error('v2 requires input capture and direct256 spatial recipe')
    if args.max_long_side is None:args.max_long_side=0 if args.action_format=='action-v2' else 768
    if (args.export_preview or args.quit_after is not None) and not args.demo_hud:parser.error('preview export/timed exit require --demo-hud')
    if args.preview_empty_subtitle and not args.export_preview:parser.error('--preview-empty-subtitle requires --export-preview')
    if not args.demo_hud:   # one tray recorder per desktop session; the demo preview is exempt
        from legamer.ui.native import single_instance
        instance=single_instance()
        if instance is None:print('leGamer 트레이가 이미 실행 중입니다. (already running)',file=sys.stderr);raise SystemExit(3)
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer
    from legamer.ui.app import TrayApp
    bridge=None
    if args.feedback_bridge_port is not None:
        if args.demo_hud:parser.error('mod bridge requires a recording session, not demo mode')
        from legamer.runtime.feedback_bridge import LoopbackFeedbackBridge
        print(ANTI_CHEAT_NOTICE,file=sys.stderr)
        bridge=LoopbackFeedbackBridge(port=args.feedback_bridge_port)
    application=QApplication(sys.argv[:1]);shell=TrayApp(args.output_dir,demo=args.demo_hud,
        max_long_side=None if args.max_long_side<=0 else args.max_long_side,auto_game_dir=not args.no_auto_game_dir,good_hotkey=args.good_hotkey,mistake_hotkey=args.mistake_hotkey,feedback_bridge=bridge,record_audio=args.record_audio,capture_input=not args.no_input_capture,game_name=args.game_name,action_format=args.action_format)
    if args.export_preview:
        args.export_preview.parent.mkdir(parents=True,exist_ok=True)
        extra={'subtitle_text':''} if args.preview_empty_subtitle else {}
        QTimer.singleShot(100,lambda:shell.export_preview(args.export_preview,**extra))
    if args.quit_after is not None:QTimer.singleShot(max(200,int(args.quit_after*1000)),application.quit)
    raise SystemExit(application.exec())
if __name__=='__main__':main()
