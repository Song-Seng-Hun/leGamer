"""Default dry-run. Live mode affects only the sandbox this script creates.
Esc / Ctrl+C / close stops. Physical input yields. Native cleanup may remain
pending after focus loss/UIPI/process kill; do not use on important applications.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from legamer.exec.sandbox_app import dry_demo,live_demo

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-os-input',action='store_true');parser.add_argument('--confirm-sandbox',action='store_true')
    parser.add_argument('--ledger',type=Path,required=True)
    args=parser.parse_args()
    if args.allow_os_input!=args.confirm_sandbox:parser.error('live mode requires BOTH --allow-os-input --confirm-sandbox')
    sys.stdout.reconfigure(encoding='utf-8')
    if args.allow_os_input:print('LIVE INPUT OPT-IN: only the new own sandbox. Click Arm explicitly. Esc / close = STOP.',flush=True)
    result=live_demo(args.ledger) if args.allow_os_input else dry_demo(args.ledger)
    print(json.dumps(result))
    if result.get('pending_cleanup') or result.get('monitor_error') or result.get('ledger_errors'):raise SystemExit(2)
if __name__=='__main__':main()
