"""Archive committed recordings, select local cohorts, and clean managed staging."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from legamer.dataset.staging import archive_game_episodes, stage_from_archive, clean_staging


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    archive=commands.add_parser('archive');archive.add_argument('--source',type=Path,required=True)
    archive.add_argument('--archive',type=Path,required=True);archive.add_argument('--games',nargs='+')
    archive.add_argument('--prune-source',action='store_true')
    stage=commands.add_parser('stage');stage.add_argument('--archive',type=Path,required=True)
    stage.add_argument('--staging',type=Path,required=True);stage.add_argument('--seconds-per-game',type=float,default=3600.)
    stage.add_argument('--game-seconds',action='append',default=[],metavar='GAME=SECONDS')
    stage.add_argument('--games',nargs='+');stage.add_argument('--profile',action='append')
    stage.add_argument('--seed',type=int,default=0);stage.add_argument('--selection',choices=('random','newest','sequential'),default='random')
    stage.add_argument('--max-gb',type=float);stage.add_argument('--include-audio',action='store_true')
    stage.add_argument('--local-cache',type=Path,help='Local SQLite cache for large committed archive assets')
    stage.add_argument('--cache-max-gb',type=float,default=32.,help='Maximum admitted payload size in GiB in the local cache')
    clean=commands.add_parser('clean');clean.add_argument('--staging',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='archive':
        result=archive_game_episodes(args.source,args.archive,games=args.games,prune_source=args.prune_source)
    elif args.command=='stage':
        limits={}
        for text in args.game_seconds:
            game,sep,value=text.rpartition('=')
            if not game or not sep:parser.error('--game-seconds requires GAME=SECONDS')
            try:limits[game]=float(value)
            except ValueError:parser.error('--game-seconds requires numeric seconds')
        if args.max_gb is not None and (not math.isfinite(args.max_gb) or args.max_gb<0):parser.error('--max-gb must be finite and nonnegative')
        if not math.isfinite(args.cache_max_gb) or args.cache_max_gb<0:parser.error('--cache-max-gb must be finite and nonnegative')
        result=stage_from_archive(args.archive,args.staging,seconds_per_game=args.seconds_per_game,game_seconds=limits,
            games=args.games,allowed_profiles=args.profile,seed=args.seed,selection=args.selection,
            max_bytes=None if args.max_gb is None else int(args.max_gb*1024**3),include_audio=args.include_audio,local_cache=args.local_cache,cache_max_bytes=int(args.cache_max_gb*1024**3))
    else:result=clean_staging(args.staging)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
