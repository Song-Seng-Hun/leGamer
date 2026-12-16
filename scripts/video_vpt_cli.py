"""Shared argument handling for the own-HiT offline training tools."""
import argparse,json,os,sys
from contextlib import nullcontext
from pathlib import Path
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

def main(mode):
    ap=argparse.ArgumentParser(description=__doc__)
    if mode=='import':
        group=ap.add_mutually_exclusive_group(required=True);group.add_argument('--video',type=Path);group.add_argument('--url')
        ap.add_argument('--game');ap.add_argument('--output-dir',type=Path)
        ap.add_argument('--max-long-side',type=int,default=768);ap.add_argument('--fps',type=int,default=None)
        ap.add_argument('--cut-threshold',type=float,action='append',help='Repeat to compare thresholds in preview mode')
        ap.add_argument('--min-segment-frames',type=int,default=16)
        ap.add_argument('--max-segment-frames',type=int,default=1200)
        ap.add_argument('--frame-stack',type=int,choices=(1,4),default=1)
        ap.add_argument('--preview-cuts',action='store_true',help='Print scene ranges without writing episodes')
        ap.add_argument('--scene-cache',type=Path,help='Local SQLite file for preview scores, reusable by import')
        ap.add_argument('--reuse-video-from', type=Path,
                        help='Reuse matching MP4s from a previous separate import game directory')
        args=ap.parse_args()
        from legamer.dataset.video_import import import_video_to_episodes,download_video_url,preview_video_cuts
        thresholds=args.cut_threshold or [32.]
        sampling=dict(max_long_side=args.max_long_side,fps=args.fps,frame_stack=args.frame_stack,
                      min_segment_frames=args.min_segment_frames,max_segment_frames=args.max_segment_frames)
        if args.preview_cuts:
            if args.video is None:
                ap.error('--preview-cuts requires a local --video')
            if args.reuse_video_from is not None:
                ap.error('--reuse-video-from requires an import')
            print(json.dumps(preview_video_cuts(args.video,cut_thresholds=thresholds,
                                                scene_cache=args.scene_cache,**sampling)))
            return
        if args.game is None or args.output_dir is None:
            ap.error('--game and --output-dir are required for import')
        if len(thresholds)!=1:
            ap.error('multiple cut thresholds require --preview-cuts')
        path=args.video or download_video_url(args.url,args.output_dir/'_downloads')
        print(json.dumps(import_video_to_episodes(path,args.output_dir,game_name=args.game,
                                                  cut_threshold=thresholds[0],
                                                  reuse_video_from=args.reuse_video_from,scene_cache=args.scene_cache,**sampling)))
        return
    ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--seed',type=int,default=0)
    if mode != 'pretrain':
        ap.add_argument('--feature-cache', type=Path, help='Reuse pooled frozen IDM vision features in a local SQLite file')
    if mode=='pseudo':
        ap.add_argument('--idm-checkpoint',type=Path,required=True);ap.add_argument('--min-confidence',type=float,default=.75)
        args=ap.parse_args()
        from legamer.adapters.vpt import load_idm_checkpoint,pseudo_label_dataset
        model=load_idm_checkpoint(args.idm_checkpoint,device=args.device)
        print(json.dumps(pseudo_label_dataset(model,args.data_root,args.output,min_confidence=args.min_confidence,feature_cache=args.feature_cache)));return
    ap.add_argument('--dim',type=int,default=768,help='Must match target policy center dim; checkpoint load rejects mismatches')
    ap.add_argument('--steps',type=int,default=200);ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--frame-disk-cache', type=Path, help='Reuse verified decoded video frames in a local SQLite file')
    ap.add_argument('--frame-disk-cache-mib', type=int, default=512, help='Maximum local frame cache size in MiB')
    if mode=='pretrain':
        ap.add_argument('--batch-size',type=int,default=4);group=ap.add_mutually_exclusive_group();group.add_argument('--resume-vision',type=Path);group.add_argument('--resume-policy-vision',type=Path,help='Existing flat leGamer policy: load vision.* only, no central LM')
    else:
        ap.add_argument('--vision-checkpoint',type=Path);group=ap.add_mutually_exclusive_group();group.add_argument('--freeze-vision',dest='freeze',action='store_true',default=True);group.add_argument('--unfreeze-vision',dest='freeze',action='store_false')
        ap.add_argument('--keep-idle-ratio',type=float,default=.05)
    args=ap.parse_args()
    if args.steps<1:ap.error('--steps must be positive')
    if args.frame_disk_cache_mib < 1:
        ap.error('--frame-disk-cache-mib must be positive')
    import torch
    torch.manual_seed(args.seed)
    from legamer.adapters.vpt import VisionPretrainer,IDMTrainer
    common = dict(dim=args.dim, device=args.device, lr=args.lr, seed=args.seed,
                  frame_disk_cache=args.frame_disk_cache, frame_disk_cache_bytes=args.frame_disk_cache_mib*1024**2)
    if mode=='pretrain':
        trainer = VisionPretrainer(args.data_root, batch_size=args.batch_size, resume_vision=args.resume_vision,
                                   resume_policy_vision=args.resume_policy_vision, **common)
    else:
        trainer = IDMTrainer(args.data_root, vision_checkpoint=args.vision_checkpoint, freeze_vision=args.freeze,
                             keep_idle_ratio=args.keep_idle_ratio, feature_cache=args.feature_cache, **common)
    try:
        session = nullcontext(trainer.train_step) if mode == 'pretrain' else trainer.training_session()
        with session as train_step:
            for i in range(args.steps):
                row=train_step()
                if i==0 or (i+1)%25==0 or i+1==args.steps:print(json.dumps(dict(step=i+1,**row)),flush=True)
            print(json.dumps(dict(saved=str(trainer.save_checkpoint(args.output)),steps=args.steps)))
    finally:
        if mode=='pretrain':trainer.close()

if __name__=='__main__':raise SystemExit('use import_video.py / pretrain_vision_video.py / train_idm.py / pseudo_label_video.py')
