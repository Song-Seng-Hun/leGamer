"""One bounded ReST round. Synthetic demo tests wiring, not game improvement."""
import argparse,json,sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--demo-synthetic',action='store_true');parser.add_argument('--round-dir',type=Path,required=True);parser.add_argument('--train-steps',type=int,default=2)
    args=parser.parse_args()
    if not args.demo_synthetic:parser.error('CLI supplies the synthetic smoke route; custom games use run_rest_round with explicit rollout/grade callbacks')
    from legamer.adapters.rest import run_synthetic_demo
    print(json.dumps(run_synthetic_demo(args.round_dir,train_steps=args.train_steps)))


if __name__=='__main__':main()
