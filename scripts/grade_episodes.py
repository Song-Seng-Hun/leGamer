"""Attach optional post-hoc quality sidecars without rewriting episode media/labels."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    from legamer.runtime.feedback_bridge import ANTI_CHEAT_NOTICE,read_feedback_jsonl
    from legamer.dataset.feedback import FeedbackEvent,write_episode_feedback,read_episode_feedback
    from legamer.dataset.replay import ReplayEnv
    parser=argparse.ArgumentParser(description=__doc__,epilog='Mod bridge: '+ANTI_CHEAT_NOTICE)
    parser.add_argument('--dataset-root',type=Path,required=True);parser.add_argument('--episode-id',required=True)
    parser.add_argument('--from-jsonl',type=Path);parser.add_argument('--outcome',choices=['win','loss','neutral'])
    parser.add_argument('--reward',type=float);parser.add_argument('--score',type=float);parser.add_argument('--tag',default='episode_summary')
    args=parser.parse_args()
    if args.from_jsonl and any(x is not None for x in (args.outcome,args.reward,args.score)):parser.error('use JSONL or scalar grade, not both')
    if not args.from_jsonl and args.outcome is None and args.reward is None and args.score is None:parser.error('grade input required')
    replay=ReplayEnv(args.dataset_root,args.episode_id);at=replay.meta.end_ns
    events=read_feedback_jsonl(args.from_jsonl,episode_id=args.episode_id,default_ns=at,source='posthoc') if args.from_jsonl else [FeedbackEvent(args.episode_id,at,'posthoc',args.reward or 0.,args.score,args.tag,args.outcome)]
    path=write_episode_feedback(args.dataset_root,args.episode_id,read_episode_feedback(args.dataset_root,args.episode_id)+events)
    print(json.dumps(dict(path=str(path),added=len(events))))


if __name__=='__main__':main()
