"""Step 9C multi-game unified trainer CLI (hit_learned + U-Net recon + ActionHNet)."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('LEGAMER_HNETS_SOURCE', r'E:\dev\H-nets')
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, required=True, help='Root folder containing per-game dataset directories')
    ap.add_argument('--checkpoint', type=Path, required=True, help='Frozen H-nets LM checkpoint (.pt)')
    ap.add_argument('--output', type=Path, required=True, help='Destination path for learned policy weights (.pt)')
    ap.add_argument('--vision-checkpoint', type=Path, help='Portable legamer-vision-v1 own-HiT weights; dimension must match policy')
    ap.add_argument('--stage', choices=['base', 'instruct', 'thinking'], default='instruct')
    ap.add_argument('--weighting', choices=['equal', 'sqrt', 'proportional'], default='equal')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--recon-weight', type=float, default=0.1)
    ap.add_argument('--keep-idle-ratio', type=float, default=0.05)
    ap.add_argument('--drop-prob', type=float, default=0.25)
    ap.add_argument('--use-voice-goals',action='store_true',help='Use aligned spoken goal timelines before condition dropout')
    ap.add_argument('--use-quality-weights',action='store_true',help='Fine-tune using optional feedback sidecars; excludes negative ticks')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--architecture',choices=('unified_haru','unified_platon','legacy'),default='unified_haru')
    ap.add_argument('--action-format',choices=('action-v1','action-v2'),default='action-v1')
    ap.add_argument('--action-profile',choices=('ui_client_px','game_raw_counts'),default='ui_client_px')
    ap.add_argument('--raw-count-transform',help='Explicit raw-counts:<source> transform for action-v2 FPS')
    ap.add_argument('--training-capabilities',help='JSON deployment manifest; independent of recorded observer masks')
    ap.add_argument('--frame-stack',type=int,choices=(1,4),default=None)
    ap.add_argument('--tick-stride-range',type=int,nargs=2,default=(1,1))
    ap.add_argument('--stateless',action='store_true',help='Independent shuffled windows, no episode memory')
    ap.add_argument('--chunk-steps',type=int,default=4)
    ap.add_argument('--burn-in',type=int,default=0)
    ap.add_argument('--with-audio',action='store_true',help='Allocate Platon audio towers; synchronized audio_inputs required per sample')
    ap.add_argument('--central-every-n-ticks',type=int,choices=(1,2,4),default=2)
    args = ap.parse_args()
    if args.architecture=='unified_platon' and args.action_format!='action-v2':ap.error('unified_platon model action-v3 requires --action-format action-v2 wire')
    if args.with_audio:ap.error('multi-game screen dataset has no synchronized mel/acoustic/noise inputs; use typed audio_inputs API')

    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.adapters.trainer import MixedGameTrainer

    torch.manual_seed(args.seed)
    args.frame_stack=args.frame_stack or (4 if args.architecture in ('unified_haru','unified_platon') else 1)
    if (args.architecture in ('unified_haru','unified_platon') or args.frame_stack==4) and args.vision_checkpoint is not None:ap.error('temporal4 uses VisionHiT weights; the legacy portable2D vision checkpoint is incompatible')
    motion=None
    training_capabilities=None
    if args.action_format=='action-v2':
        from legamer.core.action_registry import CHANNEL_TABLE_HASH
        if not args.training_capabilities:ap.error('v2 training requires --training-capabilities manifest.json')
        declaration=json.loads(Path(args.training_capabilities).read_text(encoding='utf8'))
        if declaration.get('action_format')!='action-v2' or declaration.get('channel_table_hash')!=CHANNEL_TABLE_HASH or declaration.get('ownership_assumption')!='unknown-conservative-false':ap.error('v2 deployment manifest must bind registry and unknown-conservative-false offline ownership')
        training_capabilities=tuple(declaration['capabilities'])
    if args.action_format=='action-v2' and args.action_profile=='game_raw_counts':
        from hnets.action_v2 import MotionSpec
        if not args.raw_count_transform:ap.error('v2 FPS requires --raw-count-transform raw-counts:<source>')
        motion=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id=args.raw_count_transform)
    policy = HNetBCPolicy.from_checkpoint(args.checkpoint,device=args.device,architecture=args.architecture,action_format=args.action_format,action_profile=args.action_profile,motion=motion,**(dict(vision_backend='hit',with_audio=False,central_every_n_ticks=args.central_every_n_ticks) if args.architecture=='unified_platon' else dict(vision_backend='hit',vision_cfg=dict(t_patch=args.frame_stack)) if args.architecture=='unified_haru' or args.frame_stack==4 else {}))
    if args.vision_checkpoint is not None:
        from legamer.adapters.vpt import load_vision_checkpoint
        load_vision_checkpoint(policy.vision, args.vision_checkpoint)
    trainer = MixedGameTrainer(
        policy,
        args.data_root,
        stage=args.stage,
        weighting=args.weighting,
        keep_idle_ratio=args.keep_idle_ratio,
        drop_prob=args.drop_prob,
        recon_weight=args.recon_weight,
        lr=args.lr,
        seed=args.seed,
        use_quality_weights=args.use_quality_weights,
        use_voice_goals=args.use_voice_goals,
        stateful=not args.stateless,chunk_steps=args.chunk_steps,burn_in=args.burn_in,architecture=args.architecture,frame_stack=args.frame_stack,tick_stride_range=tuple(args.tick_stride_range),
        allowed_profiles=(args.action_profile,),
        training_capabilities=training_capabilities,
    )
    history = []
    for step in range(1, args.steps + 1):
        row = trainer.train_step()
        row['step'] = step
        history.append(row)
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(json.dumps(row), flush=True)
    saved = trainer.save_checkpoint(args.output)
    print(json.dumps(dict(saved=str(saved), games=trainer.mixed.stats, steps=len(history))), flush=True)


if __name__ == '__main__':
    main()
