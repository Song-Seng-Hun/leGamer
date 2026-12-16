"""Private SQLite storage for pooled features of frozen three-frame IDM inputs."""
from contextlib import ExitStack, closing, contextmanager, nullcontext
from hashlib import sha256
from inspect import getfile, getsource
from pathlib import Path
import json
import platform
import sqlite3

import numpy as np

from ..dataset.recorder import digest
from ..tools.stt_cache_limits import cache_page_limit, evict_oldest, write_with_pressure
from ..dataset.video import decode_frames, decode_vfr_range

_CACHE_BYTES = 512 * 1024**2
_SHAPE = (1, 3, 320)
_DTYPES = {'<f2': np.dtype('<f2'), '<f4': np.dtype('<f4')}


class FrozenIDMFeatures:
    def __init__(self, path):
        self.path = Path(path).absolute()
        self._state = None
        self._tensors = ()
        self._weights = None

    def _identity(self, model, device, encoder, frame_tensor):
        import torch

        vision = model.vision
        tensors = tuple(vision.state_dict(keep_vars=True).items())
        state = (id(vision), encoder, frame_tensor,
                 tuple((name, id(tensor), tensor._version) for name, tensor in tensors))
        if state != self._state:
            pin = sha256(repr((digest(Path(__file__)), getsource(encoder), getsource(frame_tensor),
                               digest(getfile(type(vision))), digest(getfile(type(vision.encoder))),
                               digest(getfile(decode_frames)), digest(getfile(decode_vfr_range)))).encode())
            for name, tensor in tensors:
                pin.update(repr((name, str(tensor.dtype), tuple(tensor.shape))).encode())
                raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
                pin.update(memoryview(raw))
            self._weights = pin.hexdigest()
            self._tensors = tensors
            self._state = state
        autocast = torch.is_autocast_enabled(device.type)
        gpu = (torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device),
               torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
               torch.backends.cudnn.deterministic, torch.backends.cudnn.enabled,
               torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
               ) if device.type == 'cuda' else None
        return (self._weights, platform.node(), str(device), gpu, torch.__version__, torch.version.cuda,
                torch.backends.cudnn.version() if gpu else None, torch.get_float32_matmul_precision(),
                torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                str(torch.get_autocast_dtype(device.type)) if autocast else None)

    def _open_reader(self):
        return sqlite3.connect(self.path.as_uri()+'?mode=ro', uri=True, timeout=.1)

    @contextmanager
    def read_session(self):
        """Open the episode's reader on its first lookup and close it on exit."""
        with ExitStack() as stack:
            connection = None

            def reader():
                nonlocal connection
                if connection is None:
                    connection = stack.enter_context(closing(self._open_reader()))
                return connection

            yield reader

    @contextmanager
    def buffered_writes(self):
        pending = []

        def enqueue(row):
            pending.append(row)
            if len(pending) == 16:
                self._write_many(pending)
                pending.clear()

        try:
            yield enqueue
        finally:
            if pending:
                self._write_many(pending)

    def _write_many(self, rows):
        if self.path.is_symlink():
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=.1)) as db:
                if not cache_page_limit(db, _CACHE_BYTES):
                    return
                with db:
                    db.execute('CREATE TABLE IF NOT EXISTS idm_frozen_features_v1 ('
                               'key BLOB PRIMARY KEY, dtype TEXT NOT NULL, payload BLOB NOT NULL, checksum BLOB NOT NULL)')
                payloads = tuple((*row, *row) for row in rows)

                def save():
                    db.executemany('INSERT OR REPLACE INTO idm_frozen_features_v1 SELECT ?,?,?,? '
                                   'WHERE NOT EXISTS (SELECT 1 FROM idm_frozen_features_v1 WHERE '
                                   'key=? AND dtype=? AND payload=? AND checksum=?)', payloads)

                def evict():
                    needed = sum(len(row[2]) + 128 for row in payloads) + 8 * 1024
                    evict_oldest(db, 'idm_frozen_features_v1', 'length(payload)', needed)

                write_with_pressure(db, save, evict)
        except (OSError, sqlite3.Error):
            pass

    def _cache_identity(self, model, device, frame_tensor):
        import torch

        encoder = getattr(model.encode_triplet, '__func__', None)
        if (not model.freeze_vision or model.vision.training or self.path.is_symlink()
            or encoder is None or 'encode_triplet' in vars(model)
            or (device.type == 'cuda' and torch.backends.cudnn.benchmark)):
            return None
        try:
            return self._identity(model, device, encoder, frame_tensor)
        except (OSError, TypeError):
            return None

    @staticmethod
    def _key(identity, replay, frames):
        eid = replay.episode_id
        assets = replay._asset_checksums
        return sha256(json.dumps((
            identity, replay.indexed_video, assets[f'videos/screen/{eid}.mp4'],
            assets[f'frames/screen/{eid}.parquet'],
            [(row['video_index'], row['decoded_image_sha256']) for row in frames],
        ), separators=(',', ':')).encode()).digest()

    def prefetch(self, model, device, replay, triplets, frame_tensor, *, reader):
        """Read one bounded group of keys using the episode's reader."""
        if not self.path.is_file():
            return {}
        identity = self._cache_identity(model, device, frame_tensor)
        if identity is None:
            return {}
        keys = dict.fromkeys(self._key(identity, replay, frames) for frames in triplets)
        placeholders = ','.join('?' for _ in keys)
        try:
            with closing(reader().execute(
                'SELECT key, dtype, payload, checksum FROM idm_frozen_features_v1 '
                f'WHERE key IN ({placeholders})', tuple(keys)
            )) as cursor:
                keys.update((key, (name, payload, checksum)) for key, name, payload, checksum in cursor)
        except sqlite3.Error:
            return {}
        return keys

    def pooled(self, model, device, replay, frames, read_frames, frame_tensor, *,
               reader=None, enqueue=None, prefetched=None):
        import torch

        def encode():
            return model.encode_triplet(frame_tensor(read_frames(), device)[None]/255)

        identity = self._cache_identity(model, device, frame_tensor)
        if identity is None:
            return encode()
        key = self._key(identity, replay, frames)
        row = None
        if prefetched is not None and key in prefetched:
            row = prefetched[key]
        elif self.path.is_file():
            try:
                connection = closing(self._open_reader()) if reader is None else nullcontext(reader())
                with connection as db, closing(db.execute(
                    'SELECT dtype, payload, checksum FROM idm_frozen_features_v1 WHERE key=?', (key,)
                )) as cursor:
                    row = cursor.fetchone()
            except sqlite3.Error:
                pass
        if row is not None:
            name, payload, checksum = row
            dtype = _DTYPES.get(name)
            if (dtype is not None and isinstance(payload, bytes) and len(payload) == 960*dtype.itemsize
                and checksum == sha256(key+name.encode()+payload).digest()):
                result = np.frombuffer(payload, dtype=dtype).reshape(_SHAPE)
                return torch.from_numpy(result.copy()).to(device)

        pooled = encode()
        array = pooled.detach().cpu().contiguous().numpy()
        dtype = array.dtype.str
        if array.shape != _SHAPE or dtype not in _DTYPES or not np.isfinite(array).all():
            return pooled
        payload = array.tobytes()
        row = (key, dtype, payload, sha256(key+dtype.encode()+payload).digest())
        if enqueue is None:
            self._write_many((row,))
        else:
            enqueue(row)
        return pooled
