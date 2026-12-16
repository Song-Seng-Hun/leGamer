"""Import local Lumine2 MP4/macroEvents pairs without downloading shards."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from legamer.dataset.lumine2 import import_lumine2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('E:/datasets/legamer_lumine2'))
    parser.add_argument('--game-name')
    parser.add_argument('--max-long-side', type=int, default=768)
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--segment-seconds', type=float, default=60)
    parser.add_argument('--max-clips', type=int)
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--delete-source-tar', action='store_true')
    parser.add_argument('--no-skip-existing', action='store_true')
    parser.add_argument('--reuse-video-from', type=Path, help='Previous Lumine2 game directory with reusable MP4s')
    args = parser.parse_args()
    print(json.dumps(import_lumine2(args.source, args.output_dir, game_name=args.game_name,
        max_long_side=args.max_long_side, fps=args.fps, segment_seconds=args.segment_seconds,
        max_clips=args.max_clips, max_seconds_per_clip=args.max_seconds,
        delete_source_tar=args.delete_source_tar, skip_existing=not args.no_skip_existing,
        reuse_video_from=args.reuse_video_from), ensure_ascii=False))


if __name__ == '__main__':
    main()
