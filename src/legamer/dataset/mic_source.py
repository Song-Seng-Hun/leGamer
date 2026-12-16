"""Shared microphone source checks for offline dataset tools."""

from contextlib import contextmanager
from functools import partial
import hashlib
import json
from pathlib import Path
import re
from ..core.episode_id import validate_episode_id


def select_microphone_audio(audio_dir, episode_id, *, prefer_legacy_flac=False):
    """Resolve a single source; offline import may pick the historical FLAC twin."""
    validate_episode_id(episode_id)
    wav = audio_dir / f'{episode_id}.wav'
    flac = audio_dir / f'{episode_id}.flac'
    index = audio_dir / f'{episode_id}.micref'
    sources = [path for path in (wav, flac, index) if path.exists() or path.is_symlink()]
    if len(sources) > 1:
        if (prefer_legacy_flac and sources == [wav, flac]
                and all(path.is_file() and not path.is_symlink() for path in sources)):
            return flac  # Legacy transcript import already refers to the FLAC clock.
        raise ValueError('ambiguous microphone source for ' + episode_id)
    if not sources:
        return None
    source = sources[0]
    if source.is_symlink() or not source.is_file():
        raise ValueError('regular microphone audio and sidecar paths required')
    return source


def microphone_clock_path(source):
    return source if source.suffix=='.micref' else source.with_suffix('.json')


@contextmanager
def microphone_archive_hashes(root, *, read_only=False):
    """Keep the per-job hash memo, with pooled SQLite handles during inventory."""
    from ..tools.stt_model_hash import cached_file_sha256_session

    with cached_file_sha256_session(root, database_name='.mic-archive-hashes-v1.sqlite3') as cached:
        yield partial(cached, memory={}, read_only=read_only)


def microphone_archive(source, *, cache=None, verify=True, content=None):
    """Resolve an indexed clip to archive PCM bounds inside its own dataset.

    A callable cache supplies the archive SHA-256; the index pins its expected value.
    """
    source = _checked_microphone_index(source)
    info = json.loads(source.read_bytes() if content is None else content)
    return _archive_from_index(source, info, cache=cache, verify=verify)


def _checked_microphone_index(source):
    source = Path(source).absolute()
    if source.suffix != '.micref' or source.parent.name != 'audio' or source.resolve(strict=True) != source:
        raise ValueError('invalid microphone index path')
    return source


def _archive_from_index(source, info, *, cache, verify):
    if not isinstance(info,dict):raise ValueError('invalid microphone archive index')
    recording=info.get('continuous_recording_id')
    first,count=info.get('first_sample'),info.get('frames')
    checksum=info.get('archive_sha256');origin=info.get('archive_origin_ns')
    episodes=info.get('archive_episode_count')
    if (not isinstance(recording,str) or re.fullmatch(r'[0-9a-f]{32}',recording) is None
            or info.get('format')!='legamer-mic-v1' or info.get('codec')!='flac-range'
            or info.get('file')!=source.name or info.get('sample_rate')!=16000
            or type(episodes) is not int or episodes<1
            or type(first) is not int or first<0 or type(count) is not int or count<=0
            or type(origin) is not int or origin<0 or origin+(first+count)*62_500>=2**63
            or info.get('audio_start_ns')!=origin+first*62_500
            or not isinstance(checksum,str) or re.fullmatch(r'[0-9a-f]{64}',checksum) is None):
        raise ValueError('invalid microphone archive index')
    path=source.parent.parent/'audio_sessions'/f'{recording}.flac'
    if path.resolve()!=path or not path.is_file():raise ValueError('missing or redirected microphone archive')
    if verify:
        if callable(cache):
            actual = cache(path)
        else:
            stat=path.stat();fingerprint=(stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino)
            saved=cache.get(path) if cache is not None else None
            if saved is None or saved[0]!=fingerprint:
                digest=hashlib.sha256()
                with path.open('rb') as handle:
                    for data in iter(lambda:handle.read(1024*1024),b''):digest.update(data)
                saved=(fingerprint,digest.hexdigest())
                if cache is not None:cache[path]=saved
            actual = saved[1]
        if actual!=checksum:raise ValueError('microphone archive checksum mismatch')
    return path,first,first+count,checksum


def read_microphone_clock(path, video_start_ns, *, content=None):
    """Return (audio start, frame count), allowing legacy clocks without a count."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError('invalid mic clock path')
    if not path.is_file():
        return None
    info = json.loads(path.read_text(encoding='utf8') if content is None else content.decode('utf8'))
    return _validate_microphone_clock(info, video_start_ns)


def read_indexed_microphone_clock(source, video_start_ns, *, cache=None):
    """Verify the shared archive and read the clip clock from the same index snapshot."""
    source = _checked_microphone_index(source)
    info = json.loads(source.read_bytes().decode('utf8'))
    _archive_from_index(source, info, cache=cache, verify=True)
    return _validate_microphone_clock(info, video_start_ns)


def _validate_microphone_clock(info, video_start_ns):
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
