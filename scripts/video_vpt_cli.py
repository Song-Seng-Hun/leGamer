"""Shared argument handling for the own-HiT offline training tools."""
import argparse,json,os,sys
from pathlib import Path
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

def main(mode):
    ap=argparse.ArgumentParser(description=__doc__)
    if mode=='import':
        group=ap.add_mutually_exclusive_group(required=True);group.add_argument('--video',type=Path);group.add_argument('--url')
        ap.add_argument('--game',required=True);ap.add_argument('--output-dir',type=Path,required=True)
        ap.add_argument('--max-long-side',type=int,default=768);ap.add_argument('--fps',type=int,default=None);ap.add_argument('--cut-threshold',type=float,default=32.)
        ap.add_argument('--frame-stack',type=int,choices=(1,4),default=1)
        args=ap.parse_args()
        from legamer.dataset.video_import import import_video_to_episodes,download_video_url
        path=args.video or download_video_url(args.url,args.output_dir/'_downloads')
        print(json.dumps(import_video_to_episodes(path,args.output_dir,game_name=args.game,max_long_side=args.max_long_side,fps=args.fps,cut_threshold=args.cut_threshold,frame_stack=args.frame_stack)));return
    ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--seed',type=int,default=0)
    if mode=='pseudo':
        ap.add_argument('--idm-checkpoint',type=Path,required=True);ap.add_argument('--min-confidence',type=float,default=.75)
        args=ap.parse_args()
        from legamer.adapters.vpt import load_idm_checkpoint,pseudo_label_dataset
        model=load_idm_checkpoint(args.idm_checkpoint,device=args.device)
        print(json.dumps(pseudo_label_dataset(model,args.data_root,args.output,min_confidence=args.min_confidence)));return
    ap.add_argument('--dim',type=int,default=768,help='Must match target policy center dim; checkpoint load rejects mismatches')
    ap.add_argument('--steps',type=int,default=200);ap.add_argument('--lr',type=float,default=3e-4)
    if mode=='pretrain':
        ap.add_argument('--batch-size',type=int,default=4);group=ap.add_mutually_exclusive_group();group.add_argument('--resume-vision',type=Path);group.add_argument('--resume-policy-vision',type=Path,help='Existing flat leGamer policy: load vision.* only, no central LM')
    else:
        ap.add_argument('--vision-checkpoint',type=Path);group=ap.add_mutually_exclusive_group();group.add_argument('--freeze-vision',dest='freeze',action='store_true',default=True);group.add_argument('--unfreeze-vision',dest='freeze',action='store_false')
        ap.add_argument('--keep-idle-ratio',type=float,default=.05)
    args=ap.parse_args()
    if args.steps<1:ap.error('--steps must be positive')
    import torch
    torch.manual_seed(args.seed)
    from legamer.adapters.vpt import VisionPretrainer,IDMTrainer
    trainer=VisionPretrainer(args.data_root,dim=args.dim,device=args.device,batch_size=args.batch_size,lr=args.lr,resume_vision=args.resume_vision,resume_policy_vision=args.resume_policy_vision,seed=args.seed) if mode=='pretrain' else IDMTrainer(args.data_root,dim=args.dim,device=args.device,vision_checkpoint=args.vision_checkpoint,freeze_vision=args.freeze,lr=args.lr,keep_idle_ratio=args.keep_idle_ratio,seed=args.seed)
    try:
        for i in range(args.steps):
            row=trainer.train_step()
            if i==0 or (i+1)%25==0 or i+1==args.steps:print(json.dumps(dict(step=i+1,**row)),flush=True)
        print(json.dumps(dict(saved=str(trainer.save_checkpoint(args.output)),steps=args.steps)))
    finally:
        if mode=='pretrain':trainer.close()

if __name__=='__main__':raise SystemExit('use import_video.py / pretrain_vision_video.py / train_idm.py / pseudo_label_video.py')
