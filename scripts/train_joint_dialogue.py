"""Joint gameplay and assistant-only text training; no downloads or OS execution."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    sys.stdout.reconfigure(encoding='utf8');sys.stderr.reconfigure(encoding='utf8')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path);ap.add_argument('--dialogue-jsonl',type=Path)
    ap.add_argument('--dialogue-targets',type=Path,help='Explicit reviewed targets.json augmentation for this game; originals remain intact')
    ap.add_argument('--dialogue-ratio',type=float,default=0.);ap.add_argument('--lora-rank',type=int,default=4)
    ap.add_argument('--dialogue-feedback',action='store_true',help='Weight game dialogue using feedback sidecars')
    ap.add_argument('--dialogue-advantage-beta',type=float,help='Optional scale for normalized game feedback advantage')
    ap.add_argument('--text-weight',type=float,default=1.);ap.add_argument('--steps',type=int,default=4)
    ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--demo-synthetic',action='store_true')
    ap.add_argument('--checkpoint',type=Path,help='Explicit frozen native H-nets LM checkpoint')
    ap.add_argument('--training-capabilities',type=Path,help='JSON array of 112 deployment capability booleans for a new Action policy')
    ap.add_argument('--policy-checkpoint',type=Path,help='Existing learned BC policy (no base lm.*)')
    ap.add_argument('--joint-checkpoint',type=Path,help='Joint learned+LoRA+gate checkpoint; optimizer restarts')
    ap.add_argument('--device',default='cpu');ap.add_argument('--max-bytes',type=int,default=512)
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--lr',type=float,default=3e-4)
    args=ap.parse_args()
    if args.steps<1:ap.error('--steps must be positive')
    from legamer.adapters.dialogue_trainer import JointDialogueTrainer,run_synthetic_demo,load_joint_checkpoint
    if args.demo_synthetic:
        if args.steps<2:ap.error('demo needs >=2 steps to exercise game and chat')
        print(json.dumps(run_synthetic_demo(args.out_dir,steps=args.steps),ensure_ascii=False));return
    if args.data_root is None or args.checkpoint is None:ap.error('--data-root and --checkpoint required outside demo')
    if args.policy_checkpoint is not None and args.joint_checkpoint is not None:ap.error('choose policy or joint initialization')
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    torch.manual_seed(args.seed);policy=HNetBCPolicy.from_checkpoint(args.checkpoint,device=args.device)
    if args.policy_checkpoint is not None:
        weights=torch.load(args.policy_checkpoint,map_location='cpu',weights_only=True)
        policy.load_policy_checkpoint(weights)
    if args.joint_checkpoint is not None:load_joint_checkpoint(policy,args.joint_checkpoint)
    capabilities=None if args.training_capabilities is None else tuple(json.loads(args.training_capabilities.read_text(encoding='utf-8')))
    if capabilities is None and policy.training_capabilities is None:ap.error('a new Action policy requires --training-capabilities')
    trainer=JointDialogueTrainer(policy,args.data_root,training_capabilities=capabilities,dialogue_jsonl=args.dialogue_jsonl,dialogue_targets=args.dialogue_targets,dialogue_ratio=args.dialogue_ratio,lora_rank=args.lora_rank,text_weight=args.text_weight,max_bytes=args.max_bytes,seed=args.seed,lr=args.lr,dialogue_feedback=args.dialogue_feedback,
                                 dialogue_advantage_beta=args.dialogue_advantage_beta)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    with (args.out_dir/'train.jsonl').open('x',encoding='utf8') as log:
        for step in range(1,args.steps+1):
            row=dict(step=step,**trainer.train_step());line=json.dumps(row);log.write(line+'\n');log.flush();print(line,flush=True)
    saved=trainer.save_checkpoint(args.out_dir/'joint.pt');print(json.dumps(dict(checkpoint=str(saved),steps=args.steps,dialogue_active=trainer.active)))


if __name__=='__main__':main()
