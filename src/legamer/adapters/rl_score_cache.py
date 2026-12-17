"""Disposable SQLite scores and advantages for repeated offline RL runs."""
from collections import Counter
from contextlib import closing, contextmanager
from itertools import islice
from dataclasses import asdict, is_dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from inspect import getfile
import json
import math
from pathlib import Path
import platform
import sqlite3
from struct import Struct

import numpy as np

from ..tools.stt_cache_limits import cache_page_limit, evict_oldest, write_with_pressure


_CACHE_BYTES = 128 * 1024**2
_MAX_ADVANTAGE_BYTES = 4 * 1024**2
_SCORE = Struct('<d')
SCORE_LOOKUP_BATCH = 128
_POINT_WRITE_BATCH = 32


def _checked_score(key, payload, checksum):
    if (isinstance(payload, bytes) and len(payload) == _SCORE.size
        and sha256(key + payload).digest() == checksum):
        score, = _SCORE.unpack(payload)
        if math.isfinite(score):
            return score
    return None


def _json_value(value):
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        data = np.ascontiguousarray(value)
        return dict(array_sha256=sha256(memoryview(data).cast('B')).hexdigest(),
                    dtype=value.dtype.str, shape=value.shape)
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return dict(dataclass=type(value).__qualname__, fields=asdict(value))
    raise TypeError(f'unsupported cache input {type(value).__name__}')


def _json_bytes(value):
    return json.dumps(value, default=_json_value, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode()


def score_environment(policy):
    from .hnets import HNetBCPolicy, HierarchicalHNetLM, UnifiedPlatonPolicy

    if (type(policy) not in (HNetBCPolicy, UnifiedPlatonPolicy) or type(policy.lm) is not HierarchicalHNetLM
        or next(policy.parameters()).device.type != 'cpu'):
        raise ValueError('RL score cache requires the stock CPU HNetBCPolicy')
    return cpu_model_environment((
        'rl-score-v2-continuous', policy.architecture, policy.vision_backend, policy.input_profile, policy.action_format,
        policy.frame_stack, policy.frame_size, policy.session.max_center_tokens,
        policy.state_recipe, getattr(policy, 'first_action_index', 0),
        getattr(policy, 'mem_placement', None), getattr(getattr(policy, 'memory', None), 'mem_write_mode', None),
        getattr(policy, 'num_mem_tokens', 0),
        repr(policy), policy.lm.cfg, policy.action.cfg, getattr(policy.vision, 'cfg', None),
    ), type(policy.lm))


def cpu_model_environment(recipe, hnets_type):
    import torch

    signature = sha256(_json_bytes((
        recipe, platform.node(), platform.machine(), platform.processor(), np.__version__,
        torch.__version__, torch.__config__.show(),
        torch.backends.cpu.get_cpu_capability(), torch.backends.mkldnn.enabled,
        torch.backends.mkldnn.deterministic, torch.backends.mha.get_fastpath_enabled(),
        torch.get_num_threads(), torch.get_num_interop_threads(),
        str(torch.get_default_dtype()), torch.get_float32_matmul_precision(),
        torch.are_deterministic_algorithms_enabled(), torch.is_inference_mode_enabled(),
    )))
    # Invalidate decisions when either implementation changes.
    for package in (Path(__file__).resolve().parents[1], Path(getfile(hnets_type)).resolve().parent):
        for file in sorted(package.rglob('*.py')):
            relative = file.relative_to(package)
            # Desktop presentation is not part of offline scoring or sample assembly.
            if package.name == 'legamer' and relative.parts[0] == 'ui':
                continue
            signature.update(_json_bytes(relative.as_posix()))
            signature.update(sha256(file.read_bytes()).digest())
    return signature.digest()


def score_model_key(policy, environment):
    import torch

    signature = sha256(environment)
    for name, tensor in policy.state_dict().items():
        signature.update(_json_bytes((name, str(tensor.dtype), tuple(tensor.shape), tensor.stride())))
        value = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        signature.update(memoryview(value))
    return signature.digest()


def score_sample_key(model_key, sample):
    try:
        return sha256(model_key + _json_bytes(sample)).digest()
    except (TypeError, ValueError):
        return None


def verified_video_key(dataset, episode_id):
    # ReplayEnv has already checked the video bytes and the exact frame index.
    replay = dataset.episodes[episode_id]['replay']
    assets = replay._asset_checksums
    try:
        decoder = Path(replay.ffmpeg).resolve()
        stat = decoder.stat()
        runtime = (np.__version__, version('Pillow') if dataset.assembler.frame_size is not None else None,
                   version('av') if replay.indexed_video else None)
        recipe = (assets[f'videos/screen/{episode_id}.mp4'], assets[f'frames/screen/{episode_id}.parquet'],
                  dataset.assembler.frame_size, replay.indexed_video, runtime, str(decoder),
                  stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except (OSError, LookupError):
        return None
    return sha256(_json_bytes(recipe)).digest()


def score_source_key(model_key, video_key, sample):
    try:
        return sha256(b'rl-score-source-v1' + model_key + video_key + _json_bytes(sample)).digest()
    except (TypeError, ValueError):
        return None


def episode_advantage_key(times, feedback, gamma):
    return sha256(_json_bytes(('rl-advantage-v2', np.__version__, platform.node(),
                               platform.machine(), gamma, times, feedback))).digest()


@lru_cache(maxsize=1)
def _advantage_source_revision():
    here = Path(__file__)
    feedback = here.parent.parent / 'dataset' / 'feedback.py'
    return tuple(sha256(path.read_bytes()).hexdigest()
                 for path in (here.with_name('rl_finetune.py'), feedback))


def episode_advantage_source_key(times, content, episode_id, gamma):
    return sha256(_json_bytes(('rl-advantage-source-v1', _advantage_source_revision(),
                               np.__version__, platform.node(), platform.machine(), gamma,
                               times, episode_id, sha256(content).hexdigest()))).digest()


class FrozenScoreCache:
    def __init__(self, db, *, batch_points=False, writable=True):
        self.db = db
        self.hits = 0
        self.writable = writable
        self._pending = {} if batch_points else None

    def read(self, key):
        try:
            queued = None if self._pending is None else self._pending.get(key)
            if queued is None:
                row = self.db.execute('SELECT score, checksum FROM rl_frozen_scores_v1 WHERE key=?', (key,)).fetchone()
            else:
                row = queued[1:]
            if row is not None:
                score = _checked_score(key, *row)
                if score is not None:
                    self.hits += 1
                    return score
        except sqlite3.Error:
            pass
        return None

    def read_many(self, keys):
        scores = {}
        keys = iter(keys)
        while counts := Counter(islice(keys, SCORE_LOOKUP_BATCH)):
            placeholders = ','.join('?' for _ in counts)
            try:
                with closing(self.db.execute(
                    f'SELECT key, score, checksum FROM rl_frozen_scores_v1 WHERE key IN ({placeholders})',
                    tuple(counts),
                )) as rows:
                    for key, payload, checksum in rows:
                        score = _checked_score(key, payload, checksum)
                        if score is not None:
                            scores[key] = score
                            self.hits += counts[key]
            except sqlite3.Error:
                pass  # A missed score still uses the ordinary sample path.
        return scores

    def read_advantages(self, key, count):
        try:
            row = self.db.execute(
                'SELECT payload, checksum FROM rl_episode_advantages_v1 WHERE key=?', (key,)
            ).fetchone()
        except sqlite3.Error:
            return None
        if row is not None:
            payload, checksum = row
            if (isinstance(payload, bytes) and len(payload) == count * 4
                and sha256(key + payload).digest() == checksum):
                values = np.frombuffer(payload, dtype='<f4')
                if np.isfinite(values).all():
                    return values
        return None

    def write_advantages(self, key, values):
        if not self.writable or values.size * 4 > _MAX_ADVANTAGE_BYTES:
            return
        payload = values.astype('<f4', copy=False).tobytes()
        self._store('rl_episode_advantages_v1', 'payload', ((key, payload, sha256(key + payload).digest()),))

    def write(self, rows):
        if self.writable:
            self._store('rl_frozen_scores_v1', 'score', rows)

    def _store(self, table, column, rows):
        payloads = tuple((*row, *row) for row in rows)
        if not payloads:
            return
        try:
            def save():
                if column == 'payload':
                    self.db.execute('CREATE TABLE IF NOT EXISTS rl_episode_advantages_v1 '
                                    '(key BLOB PRIMARY KEY, payload BLOB, checksum BLOB)')
                self.db.executemany(f'INSERT OR REPLACE INTO {table} SELECT ?,?,? '
                                    f'WHERE NOT EXISTS (SELECT 1 FROM {table} '
                                    f'WHERE key=? AND {column}=? AND checksum=?)', payloads)

            def evict():
                needed = sum(len(row[1]) + 128 for row in payloads) + 8 * 1024
                # Keep the other workload warm unless one table cannot free enough space.
                if self.db.execute('SELECT 1 FROM sqlite_master WHERE name=?', (table,)).fetchone():
                    needed = evict_oldest(self.db, table, f'length({column}) + 96', needed)
                if needed > 0:
                    other, field = (('rl_frozen_scores_v1', 'score') if column == 'payload'
                                    else ('rl_episode_advantages_v1', 'payload'))
                    if self.db.execute('SELECT 1 FROM sqlite_master WHERE name=?', (other,)).fetchone():
                        evict_oldest(self.db, other, f'length({field}) + 96', needed)

            write_with_pressure(self.db, save, evict)
        except sqlite3.Error:
            pass

    def store_point(self, key, score):
        row = self.row(key, score)
        if self._pending is None:
            self.write((row,))
            return
        self._pending[key] = row
        if len(self._pending) >= _POINT_WRITE_BATCH:
            self.flush_points()

    def flush_points(self):
        if self._pending:
            self.write(self._pending.values())
            self._pending.clear()

    @staticmethod
    def row(key, score):
        payload = _SCORE.pack(score)
        return key, payload, sha256(key + payload).digest()


@contextmanager
def frozen_score_cache(path, *, max_bytes=None, batch_points=False):
    db = None
    cache = None
    try:
        if path is not None:
            path = Path(path).absolute()
            if not path.is_symlink():
                path.parent.mkdir(parents=True, exist_ok=True)
                db = sqlite3.connect(path, timeout=.1)
                writable = cache_page_limit(db, _CACHE_BYTES if max_bytes is None else max_bytes)
                if writable:
                    db.execute('CREATE TABLE IF NOT EXISTS rl_frozen_scores_v1 (key BLOB PRIMARY KEY, score BLOB, checksum BLOB)')
                cache = FrozenScoreCache(db, batch_points=batch_points, writable=writable)
    except (OSError, sqlite3.Error):
        pass
    try:
        yield cache
    finally:
        try:
            if cache is not None:
                cache.flush_points()
        finally:
            if db is not None:
                db.close()
