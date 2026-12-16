"""Step 9C multi-game unified trainer CLI (hit_learned + U-Net recon + ActionHNet)."""
import argparse
from dataclasses import asdict
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('LEGAMER_HNETS_SOURCE', r'E:\dev\H-nets')
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))


def read_training_contract(data_root, action_profile):
    from legamer.core.deployment import DeploymentContract
    from legamer.dataset.mixed import discover_game_roots

    recipe=None
    for root in discover_game_roots(data_root).values():
        info=json.loads((root/'meta/info.json').read_text(encoding='utf8'))
        if info.get('profile','ui_client_px')!=action_profile:continue
        value=info.get('deployment_contract')
        if value is None:continue
        try:
            if recipe is None:recipe=DeploymentContract.from_dict(value)
            else:recipe.match(value)
        except ValueError as error:
            raise ValueError(f'{root}: {error}') from error
    return recipe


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
    ap.add_argument('--frame-disk-cache', type=Path, help='Local SQLite file for repeated verified training frame reads')
    ap.add_argument('--frame-disk-cache-mib', type=int, default=512, help='Main frame-cache DB size limit in MiB')
    ap.add_argument('--architecture',choices=('unified_haru','unified_platon','legacy'),default='unified_haru')
    ap.add_argument('--action-format',choices=('action-v1','action-v2'),default='action-v1')
    ap.add_argument('--action-profile',choices=('ui_client_px','game_raw_counts'),default='ui_client_px')
    ap.add_argument('--raw-count-transform',help='Explicit raw-counts:<source> transform for action-v2 FPS')
    ap.add_argument('--training-capabilities',help='Optional check against the recorded contract; required for unverified v2 datasets')
    ap.add_argument('--frame-stack',type=int,choices=(1,4),default=None)
    ap.add_argument('--tick-stride-range',type=int,nargs=2,default=(1,1))
    ap.add_argument('--stateless',action='store_true',help='Independent shuffled windows, no episode memory')
    ap.add_argument('--chunk-steps',type=int,default=4)
    ap.add_argument('--burn-in',type=int,help='Prior observations to replay without gradients (default: 8 for stateful observed-state Platon, otherwise 0)')
    ap.add_argument('--replay-latency-ms',type=int,nargs=2,metavar=('MODEL_BUSY','START_TO_ACTUATOR'),
                    help='Replay a calibrated fixed latency for native Platon instead of assuming all future slots are reachable')
    ap.add_argument('--replay-forecast-ready-ms', type=int,
                    help='Model start to final first-slot check from timing logs; replay drops plans whose first slot shifts before admission')
    ap.add_argument('--replay-runtime-config', type=Path,
                    help='Use timing from the same live_suffix async JSON config passed to inference')
    ap.add_argument('--with-audio',action='store_true',help='Allocate Platon audio towers; synchronized audio_inputs required per sample')
    ap.add_argument('--central-every-n-ticks',type=int,choices=(1,2,4),default=2)
    args = ap.parse_args()
    if args.frame_disk_cache is not None and args.frame_disk_cache_mib < 1:
        ap.error('--frame-disk-cache-mib must be positive')
    if args.architecture=='unified_platon' and args.action_format!='action-v2':ap.error('unified_platon model action-v3 requires --action-format action-v2 wire')
    if args.with_audio:ap.error('multi-game screen dataset has no synchronized mel/acoustic/noise inputs; use typed audio_inputs API')
    latency_replay=None
    if args.replay_runtime_config is not None and args.replay_latency_ms is None:
        ap.error('--replay-runtime-config requires --replay-latency-ms')
    if args.replay_forecast_ready_ms is not None and args.replay_latency_ms is None:
        ap.error('--replay-forecast-ready-ms requires --replay-latency-ms')
    if args.replay_latency_ms is not None:
        from legamer.core.action_timing import LatencyReplay
        if args.architecture!='unified_platon' or args.stateless:
            ap.error('latency replay requires stateful unified_platon')
        try:
            if args.replay_runtime_config is None:
                latency_replay = LatencyReplay(*args.replay_latency_ms, forecast_ready_ms=args.replay_forecast_ready_ms)
            else:
                from legamer.runtime.async_pipeline import AsyncConfig
                config = json.loads(args.replay_runtime_config.read_text(encoding='utf-8'))
                if not isinstance(config, dict) or not isinstance(config.get('runtime'), dict):
                    raise ValueError('replay config requires the async JSON runtime object')
                latency_replay = AsyncConfig(**config['runtime']).latency_replay(
                    *args.replay_latency_ms, forecast_ready_ms=args.replay_forecast_ready_ms)
        except (OSError, TypeError, ValueError) as error:
            ap.error(str(error))

    args.frame_stack=args.frame_stack or (4 if args.architecture in ('unified_haru','unified_platon') else 1)
    if (args.architecture in ('unified_haru','unified_platon') or args.frame_stack==4) and args.vision_checkpoint is not None:ap.error('temporal4 uses VisionHiT weights; the legacy portable2D vision checkpoint is incompatible')
    motion=None
    recipe=None
    training_capabilities=None
    if args.action_format=='action-v2':
        from legamer.core.action_registry import CHANNEL_TABLE_HASH
        try:recipe=read_training_contract(args.data_root,args.action_profile)
        except (OSError,ValueError) as error:ap.error(str(error))
        if recipe is not None:
            training_capabilities=recipe.capability_limits
            if recipe.action_profile!=args.action_profile:ap.error('recorded deployment profile disagrees with --action-profile')
            if args.raw_count_transform is not None and args.raw_count_transform!=recipe.motion.coordinate_transform_id:
                ap.error('--raw-count-transform disagrees with the recorded MotionSpec')
        if args.training_capabilities:
            declaration=json.loads(Path(args.training_capabilities).read_text(encoding='utf8'))
            if declaration.get('action_format')!='action-v2' or declaration.get('channel_table_hash')!=CHANNEL_TABLE_HASH or declaration.get('ownership_assumption')!='unknown-conservative-false':ap.error('v2 deployment manifest must bind registry and unknown-conservative-false offline ownership')
            declared=tuple(declaration['capabilities'])
            if len(declared)!=112 or any(type(enabled) is not bool for enabled in declared):
                ap.error('v2 training capabilities require 112 booleans')
            if recipe is not None and declared!=training_capabilities:ap.error('training capabilities disagree with the recorded deployment contract')
            training_capabilities=declared
        elif recipe is None:
            ap.error('unverified v2 training requires --training-capabilities manifest.json')
        if recipe is None and args.action_profile=='game_raw_counts':
            from legamer.core.action_v2 import MotionSpec
            if not args.raw_count_transform:ap.error('unverified v2 FPS requires --raw-count-transform raw-counts:<source>')
            motion=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id=args.raw_count_transform)
    vision_options={}
    if args.architecture=='unified_platon':
        vision_options=dict(vision_backend='hit',with_audio=False,central_every_n_ticks=args.central_every_n_ticks)
        local_app_data = os.environ.get('LOCALAPPDATA') if os.name == 'nt' else None
        if local_app_data:
            vision_options['_offline_lm_hash_cache'] = Path(local_app_data).absolute() / 'legamer'
    elif args.architecture=='unified_haru' or args.frame_stack==4:
        from legamer.core.vision_geometry import CANVAS_HW
        img_size=recipe.frame_size if recipe is not None else CANVAS_HW
        vision_options=dict(vision_backend='hit',vision_cfg=dict(t_patch=args.frame_stack,img_size=img_size))

    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.adapters.trainer import MixedGameTrainer

    torch.manual_seed(args.seed)
    policy = HNetBCPolicy.from_checkpoint(args.checkpoint,device=args.device,architecture=args.architecture,
        action_format=args.action_format,action_profile=args.action_profile,motion=motion,
        deployment_contract=recipe.to_dict() if recipe is not None else None,**vision_options)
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
        training_capabilities=training_capabilities, latency_replay=latency_replay,
        frame_disk_cache=args.frame_disk_cache, frame_disk_cache_bytes=args.frame_disk_cache_mib * 1024**2,
    )
    if trainer.label_provenance:
        print(json.dumps({'label_provenance': trainer.label_provenance}), flush=True)
    history = []
    for step in range(1, args.steps + 1):
        row = trainer.train_step()
        row['step'] = step
        history.append(row)
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(json.dumps(row), flush=True)
    saved = trainer.save_checkpoint(args.output)
    summary = dict(saved=str(saved), games=trainer.mixed.stats, steps=len(history))
    if latency_replay is not None:
        summary['latency_replay'] = asdict(latency_replay)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
