"""Shared SHA-256 fingerprints for offline video, replay assets and tools."""

from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path

from ..tools.stt_model_hash import _on_local_ntfs, cached_file_sha256, cached_file_sha256_session, file_sha256
from .staging_asset_cache import archive_stamp


_VIDEO_ASSET_DB = 'video-source-hashes-v1.sqlite3'
_TRAINING_VIDEO_DB = '.training-video-hashes-v1.sqlite3'
_MIN_CACHED_OUTPUT_BYTES = 16 * 1024**2


def _video_digest_cache_folder():
    base = os.environ.get('LOCALAPPDATA') if os.name == 'nt' else None
    return Path(base).absolute()/'legamer' if base else None


@lru_cache(maxsize=8)
def _tool_digest_for_revision(path, stamp, cache_folder):
    if cache_folder is None:
        return file_sha256(path)
    return cached_file_sha256(path, cache_folder, database_name='video-tool-hashes-v1.sqlite3')


def video_tool_digest(path):
    stamp = archive_stamp(path)
    if stamp is None:
        return file_sha256(path)
    return _tool_digest_for_revision(path, stamp, _video_digest_cache_folder())


def source_video_digest(path):
    folder = _video_digest_cache_folder()
    if folder is None:
        return file_sha256(path)
    return cached_file_sha256(path, folder, database_name=_VIDEO_ASSET_DB)


def _replay_digest_folder(path, root):
    if path.stat().st_size < _MIN_CACHED_OUTPUT_BYTES:
        return None
    folder = _video_digest_cache_folder()
    if (folder is not None and folder.resolve() == folder and not folder.is_relative_to(root)
        and _on_local_ntfs(Path(folder.anchor))):
        return folder
    return None


def replay_video_digest(path, root, *, read_only, cached=None):
    cached = cached_file_sha256 if cached is None else cached
    training = root/'meta'
    stage = next((base for base in (root.parent, root) if (base/'staging_manifest.json').is_file()), None)
    if stage is not None:
        folder = _replay_digest_folder(path, stage)
        if folder is None:
            return file_sha256(path)
        return cached(path, folder, database_name=_VIDEO_ASSET_DB)
    folder = _replay_digest_folder(path, root) if read_only else None
    if folder is not None:
        return cached(path, folder, database_name=_VIDEO_ASSET_DB, read_first=training/_TRAINING_VIDEO_DB)
    return cached(path, training, database_name=_TRAINING_VIDEO_DB, read_only=read_only)


def replay_sidecar_digest(path, root, *, cached=None):
    folder = _replay_digest_folder(path, root)
    if folder is None:
        return file_sha256(path)
    cached = cached_file_sha256 if cached is None else cached
    return cached(path, folder, database_name=_VIDEO_ASSET_DB)


@contextmanager
def video_asset_digest_session(*, batch_writes=False):
    folder = _video_digest_cache_folder()
    if folder is None:
        yield file_sha256
        return
    with cached_file_sha256_session(folder, database_name=_VIDEO_ASSET_DB, batch_writes=batch_writes) as cached:
        def digest_asset(path):
            if path.stat().st_size < _MIN_CACHED_OUTPUT_BYTES:
                return file_sha256(path)
            return cached(path)

        yield digest_asset
