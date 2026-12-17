"""BC-initialized AWR / clipped first-step actor-score fine-tuning. No OS control."""
import argparse,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from legamer.core.action_registry import ACTION_WIRE_FORMAT
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['awr','ppo_clip'],default='awr');parser.add_argument('--data-root',type=Path)
    parser.add_argument('--bc-checkpoint',type=Path,help='learned BC weights only (no lm.*)');parser.add_argument('--lm-checkpoint',type=Path,help='one frozen H-nets LM checkpoint, read-only')
    parser.add_argument('--out-dir',type=Path,required=True);parser.add_argument('--steps',type=int,default=8);parser.add_argument('--kl-coef',type=float,default=.1);parser.add_argument('--beta',type=float,default=1.)
    parser.add_argument('--clip-eps',type=float,default=.2);parser.add_argument('--max-kl',type=float,default=.1);parser.add_argument('--gamma',type=float,default=.95);parser.add_argument('--recon-weight',type=float,default=.05)
    parser.add_argument('--lr',type=float,default=1e-4);parser.add_argument('--device',default='cpu')
    parser.add_argument('--use-voice-goals',action='store_true');parser.add_argument('--demo-synthetic',action='store_true')
    parser.add_argument('--score-cache', type=Path, help='Local SQLite file for repeated stock CPU policy scores.')
    args=parser.parse_args()
    from legamer.adapters.rl_finetune import finetune_bc_policy_rl,run_synthetic_rl_demo
    kwargs=dict(mode=args.mode,steps=args.steps,kl_coef=args.kl_coef,beta=args.beta,clip_eps=args.clip_eps,max_kl=args.max_kl,gamma=args.gamma,recon_weight=args.recon_weight,lr=args.lr,use_voice_goals=args.use_voice_goals,score_cache=args.score_cache)
    if args.demo_synthetic:result=run_synthetic_rl_demo(args.out_dir,**kwargs)
    else:
        if any(v is None for v in (args.data_root,args.bc_checkpoint,args.lm_checkpoint)):parser.error('offline run requires --data-root --bc-checkpoint --lm-checkpoint')
        import torch
        from legamer.adapters.hnets import HNetBCPolicy
        from legamer.core.action import MotionSpec, motion_config_kwargs
        state=torch.load(args.bc_checkpoint,map_location='cpu',weights_only=True)
        if not isinstance(state,dict) or state.get('format')!='legamer-policy-v2':parser.error('offline RL requires an Action BC checkpoint')
        meta=state['metadata']
        architecture=meta['architecture']
        motion=MotionSpec(**motion_config_kwargs(meta['motion']))
        options=dict(architecture=architecture,action_format=ACTION_WIRE_FORMAT,action_profile=motion.profile,
                     motion=motion,vision_cfg=meta['vision_config'],deployment_contract=meta.get('deployment_contract'),
                     horizon=meta['action_config'].get('horizon',meta.get('horizon',4)))
        if architecture=='unified_platon':
            if 'device_adapter' in meta:parser.error('offline RL currently scores keyboard and mouse actions only')
            options.update(central_every_n_ticks=meta['central_every_n_ticks'],with_audio=meta['with_audio'],
                           _expected_frozen_lm_sha256=meta.get('frozen_lm_sha256'))
        policy=HNetBCPolicy.from_checkpoint(args.lm_checkpoint,device=args.device,
                                          **options)
        policy.load_policy_checkpoint(state)
        policy.training_capabilities=tuple(meta['training_capabilities'])
        result=finetune_bc_policy_rl(policy,args.data_root,out_dir=args.out_dir,**kwargs)
    print(json.dumps(result))


if __name__=='__main__':main()
