"""Reusable, exact normalization moments from verified episode video."""
from contextlib import contextmanager
from hashlib import sha256
import json
import sqlite3

import numpy as np

from . import video_digests
from .decoded_frame_disk_cache import DecodedFrameDiskCache
from .episode_catalog import prune_cached_episodes
from .recorder import digest
from .replay import ReplayEnv, _asset_path


_RGB_WRITE_BATCH = 32


class EpisodeRGBStatsCache:
    def __init__(self, db):
        self.db = db
        self.pending = {}

    def read(self, episode_id, key):
        row = self.pending.get(episode_id)
        if row is not None:
            return row[2:] if row[1] == key else None
        return self.db.execute('SELECT payload, checksum FROM rgb_v1 WHERE episode=? AND key=?',
                               (episode_id, key)).fetchone()

    def store(self, episode_id, key, payload):
        self.pending[episode_id] = (episode_id, key, payload, sha256(key + payload).digest())
        if len(self.pending) >= _RGB_WRITE_BATCH:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        try:
            with self.db:
                self.db.executemany('INSERT OR REPLACE INTO rgb_v1 VALUES (?, ?, ?, ?)',
                                    self.pending.values())
        except sqlite3.Error:
            pass
        finally:
            self.pending.clear()


@contextmanager
def episode_rgb_stats_cache(root):
    db = None
    if root is not None:
        path = root / 'meta' / '.episode-rgb-stats.sqlite3'
        try:
            if path.parent.is_dir() and path.resolve() == path:
                db = sqlite3.connect(path, timeout=.1)
                db.execute('CREATE TABLE IF NOT EXISTS rgb_v1 '
                           '(episode TEXT PRIMARY KEY, key BLOB, payload BLOB, checksum BLOB)')
        except (OSError, sqlite3.Error):
            if db is not None:
                db.close()
            db = None
    cache = EpisodeRGBStatsCache(db) if db is not None else None
    try:
        yield cache
        if cache is not None:
            cache.flush()
            prune_cached_episodes(db, 'rgb_v1', path.parent / 'episodes')
    finally:
        if cache is not None:
            try:
                cache.flush()
            finally:
                db.close()


def episode_rgb_moments(replay, cache, *, cached_digest=None):
    key = cached = None
    if cache is not None and type(replay) is ReplayEnv:
        try:
            key = sha256(b'legamer-episode-rgb-moments-v1' + DecodedFrameDiskCache.sequence_key(replay)).digest()
            row = cache.read(replay.episode_id, key)
            if row is not None:
                payload, checksum = row
                if sha256(key + payload).digest() == checksum:
                    cached = json.loads(payload)
        except (sqlite3.Error, TypeError, ValueError, OSError):
            pass
    if (isinstance(cached, list) and len(cached) == 8
        and all(type(value) is int and value >= 0 for value in cached)
        and cached[6] > 0 and cached[7] == len(replay.frames)):
        movie = f'videos/screen/{replay.episode_id}.mp4'
        frame_index = f'frames/screen/{replay.episode_id}.parquet'
        path = _asset_path(replay.root, movie)
        if path.stat().st_size >= video_digests._MIN_CACHED_OUTPUT_BYTES:
            movie_sha = video_digests.replay_video_digest(path, replay.root, read_only=True, cached=cached_digest)
        else:
            movie_sha = digest(path)
        if (movie_sha != replay._asset_checksums[movie]
                or digest(_asset_path(replay.root, frame_index)) != replay._asset_checksums[frame_index]):
            raise ValueError('asset checksum/path mismatch')
        return cached

    sums, squared = [0] * 3, [0] * 3
    pixels = count = 0
    for obs in replay.observations():
        image = obs.image
        frame_sums = image.sum(axis=(1, 2), dtype=np.uint64).tolist()
        frame_squared = np.square(image, dtype=np.uint16).sum(axis=(1, 2), dtype=np.uint64).tolist()
        for channel, (total, total_squared) in enumerate(zip(frame_sums, frame_squared, strict=True)):
            sums[channel] += total
            squared[channel] += total_squared
        pixels += image.shape[1] * image.shape[2]
        count += 1
    moments = (*sums, *squared, pixels, count)
    if key is not None and pixels:
        payload = json.dumps(moments, separators=(',', ':')).encode()
        cache.store(replay.episode_id, key, payload)
    return moments
