"""Shared microphone source checks for offline dataset tools."""

import json
from ..core.episode_id import validate_episode_id


def select_microphone_audio(audio_dir, episode_id):
    validate_episode_id(episode_id)
    wav = audio_dir / f'{episode_id}.wav'
    flac = audio_dir / f'{episode_id}.flac'
    sources = [path for path in (wav, flac) if path.exists() or path.is_symlink()]
    if len(sources) > 1:
        raise ValueError('ambiguous microphone source for ' + episode_id)
    if not sources:
        return None
    source = sources[0]
    if source.is_symlink() or not source.is_file():
        raise ValueError('regular microphone audio and sidecar paths required')
    return source


def read_microphone_clock(path, video_start_ns, *, content=None):
    """Return (audio start, frame count), allowing legacy clocks without a count."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError('invalid mic clock path')
    if not path.is_file():
        return None
    info = json.loads(path.read_text(encoding='utf8') if content is None else content.decode('utf8'))
    if not isinstance(info, dict):
        raise ValueError('mic/episode clock mismatch')
    origin = info.get('audio_start_ns')
    if (info.get('format') != 'legamer-mic-v1' or info.get('video_start_ns') != video_start_ns
            or type(origin) is not int or not max(0, video_start_ns - 62_500) <= origin < 2**63):
        raise ValueError('mic/episode clock mismatch')
    frames = info.get('frames')
    if ('frames' in info and (type(frames) is not int or frames < 0 or origin + frames * 62_500 >= 2**63)
            or info.get('sample_rate', 16000) != 16000
            or ('frames' in info and 'sample_rate' not in info)):
        raise ValueError('invalid recorded audio context metadata')
    return origin, frames
