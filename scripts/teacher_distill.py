"""Train a rendered game specialist or distill its discrete decisions to PC inputs."""
import os,sys,argparse,json
from contextlib import nullcontext
from pathlib import Path
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    train=sub.add_parser('train-specialist');train.add_argument('--vision-checkpoint',type=Path);train.add_argument('--dim',type=int,default=768)
    train.add_argument('--episodes',type=int,default=20);train.add_argument('--max-actions',type=int,default=8);train.add_argument('--output',type=Path,required=True)
    train.add_argument('--lr',type=float,default=3e-4);group=train.add_mutually_exclusive_group();group.add_argument('--freeze-vision',dest='freeze',action='store_true',default=True);group.add_argument('--unfreeze-vision',dest='freeze',action='store_false')
    rollout=sub.add_parser('rollout');rollout.add_argument('--specialist-checkpoint',type=Path);rollout.add_argument('--teacher',choices=['scripted','specialist'],default='scripted')
    rollout.add_argument('--episodes',type=int,default=4);rollout.add_argument('--max-actions',type=int,default=8);rollout.add_argument('--output',type=Path,required=True);rollout.add_argument('--min-return',type=float,default=1.)
    rollout.add_argument('--decision-cache', type=Path,
                         help='local SQLite action cache for the deterministic CPU specialist')
    for parser in (train,rollout):parser.add_argument('--device',default='cpu');parser.add_argument('--seed',type=int,default=0);parser.add_argument('--goal-color',choices=['red','blue','yellow','green'],default='red')
    args=ap.parse_args()
    if args.episodes<1 or args.max_actions<1:ap.error('positive episode/action budget required')
    cache_path = None
    if args.command == 'rollout' and args.decision_cache is not None:
        if args.teacher != 'specialist' or args.device != 'cpu' or args.specialist_checkpoint is None:
            ap.error('--decision-cache requires a CPU specialist checkpoint')
        cache_path = args.decision_cache.absolute()
        resolved = cache_path.resolve()
        if (resolved != cache_path or resolved.drive.startswith("\\\\")
            or resolved.is_relative_to(args.output.resolve())
            or resolved == args.specialist_checkpoint.resolve()):
            ap.error('--decision-cache requires a local path outside the dataset and checkpoint')
    from legamer.runtime.teacher_adapter import SyntheticUIDiscreteEnv,SyntheticUITeacherAdapter,rollout_teacher_to_dataset
    factory=lambda:SyntheticUIDiscreteEnv(goal_color=args.goal_color,max_actions=args.max_actions)
    adapter=SyntheticUITeacherAdapter()
    if args.command=='train-specialist':
        import torch
        from legamer.adapters.specialist import GameSpecialistPolicy,SpecialistRLTrainer,save_specialist_checkpoint
        torch.manual_seed(args.seed);torch.set_num_threads(2)
        policy=GameSpecialistPolicy(adapter.action_space,dim=args.dim,vision_checkpoint=args.vision_checkpoint,freeze_vision=args.freeze).to(args.device)
        trainer=SpecialistRLTrainer(policy,factory,lr=args.lr,max_steps=args.max_actions,seed=args.seed)
        for i in range(args.episodes):print(json.dumps(dict(episode=i+1,**trainer.train_episode())),flush=True)
        path=save_specialist_checkpoint(policy,args.output,metadata={'builtin_env':'synthetic-color-click','goal_color':args.goal_color,'episodes':args.episodes})
        print(json.dumps(dict(saved=str(path))),flush=True)
    else:
        cache_context = nullcontext()
        if args.teacher=='specialist':
            if args.specialist_checkpoint is None:ap.error('--specialist-checkpoint required')
            from legamer.adapters.specialist import load_specialist_checkpoint
            policy=load_specialist_checkpoint(args.specialist_checkpoint,device=args.device,action_space=adapter.action_space)
            if policy.checkpoint_metadata.get('goal_color',args.goal_color)!=args.goal_color:ap.error('goal-color differs from specialist task')
            teacher=lambda obs,space:policy.act(obs.image,deterministic=True)[0]
            if cache_path is not None:
                from legamer.adapters.rl_score_cache import frozen_score_cache
                from legamer.adapters.specialist import specialist_teacher

                cache_context = frozen_score_cache(cache_path, max_bytes=16 * 1024**2, batch_points=True)
        else:
            # Instruction is public UI text, not privileged env.oracle_info().
            def teacher(obs,space):
                return next((a.id for a in space.actions if a.name.startswith('click_') and a.name[6:] in obs.goal_text.lower()),4)
        with cache_context as cache:
            stats = {}
            if cache_path is not None:
                teacher, stats = specialist_teacher(policy, cache)
            result = rollout_teacher_to_dataset(
                factory, teacher, adapter, args.output, episodes=args.episodes,
                min_return=args.min_return, max_actions=args.max_actions,
                seed=args.seed, teacher_name=args.teacher,
            )
        result.update(stats)
        print(json.dumps(result),flush=True)

if __name__=='__main__':main()
