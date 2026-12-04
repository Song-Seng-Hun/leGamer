"""Generate separate teacher datasets. License acknowledgement is mandatory."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from legamer.dataset.lumine2_distill import DistillConfig, OpenAICompatTeacherClient, distill_relabel, distill_dagger_failures, distill_bootstrap_rollout
from legamer.dataset.mixed import resolve_game_folder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='mode',required=True)
    for mode in ('relabel','dagger','bootstrap'):
        sub=commands.add_parser(mode)
        sub.add_argument('--teacher-url',required=True);sub.add_argument('--teacher-model',default='LumineResearch/Lumine2')
        sub.add_argument('--teacher-license',default='check-before-run');sub.add_argument('--api-key-env')
        sub.add_argument('--ack-teacher-license',action='store_true');sub.add_argument('--output-dir',type=Path,required=True)
        sub.add_argument('--game-name',required=True);sub.add_argument('--goal',default='')
        if mode!='bootstrap':sub.add_argument('--source',type=Path,required=True)
        if mode=='relabel':sub.add_argument('--max-episodes',type=int)
        if mode=='dagger':
            sub.add_argument('--pre-s',type=float,default=1.);sub.add_argument('--post-s',type=float,default=1.)
            sub.add_argument('--reward-threshold',type=float,default=0.);sub.add_argument('--max-windows',type=int)
        if mode=='bootstrap':
            sub.add_argument('--env-factory',help='Explicit trusted Python module:factory returning reset/step RGB env')
            sub.add_argument('--episodes',type=int,default=1);sub.add_argument('--max-chunks',type=int,default=25)
            sub.add_argument('--min-return',type=float,default=0.)
    args=parser.parse_args()
    config=DistillConfig(args.ack_teacher_license,args.teacher_model,args.teacher_license,args.goal)
    if not args.ack_teacher_license:parser.error('--ack-teacher-license required after checking teacher weight/distillation rights')
    config.check()
    api_key=None
    if args.api_key_env:
        api_key=os.environ.get(args.api_key_env)
        if not api_key:parser.error('requested API-key environment variable is missing')
    teacher=OpenAICompatTeacherClient(args.teacher_url,args.teacher_model,api_key=api_key)
    output=resolve_game_folder(args.output_dir,args.game_name)
    if args.mode=='relabel':result=distill_relabel(args.source,output,teacher,config=config,max_episodes=args.max_episodes)
    elif args.mode=='dagger':result=distill_dagger_failures(args.source,output,teacher,config=config,reward_threshold=args.reward_threshold,pre_s=args.pre_s,post_s=args.post_s,max_windows=args.max_windows)
    else:
        if not args.env_factory or ':' not in args.env_factory:parser.error('bootstrap requires a trusted --env-factory module:factory (no real OS input supplied)')
        module,name=args.env_factory.rsplit(':',1)
        env=getattr(importlib.import_module(module),name)()
        result=distill_bootstrap_rollout(env,output,teacher,config=config,episodes=args.episodes,max_chunks=args.max_chunks,min_return=args.min_return)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
