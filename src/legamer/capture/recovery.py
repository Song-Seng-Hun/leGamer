"""Export the verified video prefix of an interrupted capture to a new MP4."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..core.writer_lease import close_writer_lease, open_writer_lease
from ..core.episode_id import validate_episode_id
from ..dataset.video import _verify_vfr_frames, _vfr_pts, _write_vfr_frames, video_settings


FRAME_JOURNAL = 'capture_frames.jsonl'


def recover_pending_video(root, episode_id, output):
    """Keep all source files. Never register an incomplete episode as training data."""
    root = Path(root).resolve(strict=True)
    eid = validate_episode_id(episode_id)
    stage = root / '.pending' / eid
    output = Path(output).resolve()
    if output.suffix.lower() != '.mp4' or output.is_relative_to(root / '.pending'):
        raise ValueError('choose a new MP4 outside .pending')
    if output.exists():
        raise FileExistsError(output)
    if stage.resolve(strict=True) != stage:
        raise ValueError('invalid pending segment path')

    lock = root / '.writer.lock'
    fd = open_writer_lease(lock)
    try:
        if (root / 'meta' / 'episodes' / f'{eid}.parquet').exists():
            raise ValueError('episode is already committed')
        original, journal = stage / 'frames.rgb', stage / FRAME_JOURNAL
        if not original.is_file() or not journal.is_file() or original.is_symlink() or journal.is_symlink():
            raise ValueError('pending capture lacks RGB or its frame journal')
        times, checksums = [], []
        width = height = None
        with TemporaryDirectory(dir=output.parent, prefix='.legamer-recover-') as folder:
            encoded = Path(folder) / 'video.mp4'
            with original.open('rb') as pixels, journal.open('rb') as rows:
                available_bytes = os.fstat(pixels.fileno()).st_size
                for line in rows:
                    if not line.endswith(b'\n'):
                        break  # An interrupted final journal record is not a frame.
                    at, w, h, checksum = json.loads(line)
                    if (type(w) is not int or type(h) is not int or min(w, h) < 16
                            or max(w, h) > 16384 or w % 2 or h % 2):
                        raise ValueError('invalid recovery geometry')
                    if width is None:
                        width, height = w, h
                        frame_bytes = width * height * 3
                    if (w, h) != (width, height) or type(at) is not int or at < 0 or (times and at <= times[-1]):
                        raise ValueError('invalid recovery frame order or dimensions')
                    if (len(times) + 1) * frame_bytes > available_bytes:
                        break  # A journaled frame whose pixels did not reach disk is incomplete.
                    times.append(at)
                    checksums.append(checksum)
                if not times:
                    raise ValueError('no complete journaled frames')

                def checked_frames():
                    for checksum in checksums:
                        payload = pixels.read(frame_bytes)
                        if len(payload) != frame_bytes or hashlib.sha256(payload).hexdigest() != checksum:
                            raise ValueError('recovery frame checksum mismatch')
                        yield payload

                pts = _vfr_pts(times)
                _write_vfr_frames(checked_frames(), encoded, width=width, height=height, fps=20,
                                  settings=video_settings('lossless_rgb'), pts=pts)
            for _ in _verify_vfr_frames(encoded, pts):
                pass
            # Publish without overwriting, including on Windows volumes without hard links.
            if os.name == 'nt':
                encoded.rename(output)
            else:
                os.link(encoded, output)
        return len(times)
    finally:
        close_writer_lease(lock, fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('episode_id')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    count = recover_pending_video(args.root, args.episode_id, args.output)
    print(f'Recovered {count} video frames to {args.output}')


if __name__ == '__main__':
    main()
