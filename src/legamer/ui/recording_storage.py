"""Conservative free-space reserve for safely closing the live recording."""
from pathlib import Path
from shutil import disk_usage


MIB = 1024 * 1024
MIN_FINALIZE_BYTES = 512 * MIB
WARNING_HEADROOM_BYTES = 1024 * MIB
CHECK_INTERVAL_S = 1.0


def free_bytes(target):
    path = Path(target).resolve()
    while not path.exists() and path != path.parent:
        path = path.parent
    return disk_usage(path).free


def pending_capture_usage(target):
    """Count pending video spools in the output root and its per-game folders."""
    root = Path(target).resolve()
    count = size = 0
    try:
        folders = [root, *(path for path in root.iterdir() if path.is_dir() and path.resolve() == path)]
    except OSError:
        return 0, 0
    for folder in folders:
        pending = folder / '.pending'
        try:
            if pending.resolve() != pending:
                continue
            for entry in pending.iterdir():
                spool = entry / 'frames.rgb'
                if spool.resolve() != spool or not spool.is_file():
                    continue
                size += spool.stat().st_size
                count += 1
        except OSError:
            continue
    return count, size


def stop_reserve_bytes(session, mic, game_sources, queued_audio_bytes):
    segments = []
    if session is not None:
        segments.extend(segment for segment, _ in getattr(session, 'pending_seals', ()))
        current = getattr(session, 'segment', None)
        if current is not None:
            segments.append(current)
    raw_video = 0
    for segment in segments:
        if segment.frames:
            last = segment.frames[-1]
            raw_video += len(segment.frames) * last.get('frame_width', 768) * last.get('frame_height', 448) * 3

    raw_audio = queued_audio_bytes + getattr(mic, 'frames', 0) * 2
    for game in game_sources:
        try:
            raw_audio += game.raw_size() if hasattr(game, 'raw_size') else game.path.stat().st_size
        except FileNotFoundError:
            pass  # No packets written yet, or the audio worker just finished.
    # The original buffers already count toward used disk. Reserve space for
    # video assets and temporary output plus audio clips, continuous mic and metadata.
    return max(MIN_FINALIZE_BYTES, 2 * raw_video) + 3 * raw_audio
