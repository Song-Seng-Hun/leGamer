"""Disposable SQLite index for validated staging metadata."""
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import os
import sqlite3

import pyarrow as pa

from .episode_catalog import EpisodeCatalog, scan_episode_ids
from .staging_asset_cache import _windows_basic_info
from ..tools.stt_model_hash import _on_local_ntfs


_MIN_TASK_SOURCE_BYTES = 64 * 1024
_MAX_TASK_SOURCE_BYTES = 4 * 1024**2
_MAX_TASK_PAYLOAD_BYTES = 2 * 1024**2
_MAX_TASK_CACHE_ENTRIES = 16
_MIN_SIDECAR_EPISODES = 1024
_MAX_SIDECAR_ENTRIES = 16
_MAX_SIDECAR_PAYLOAD = 2 * 1024**2
_MAX_EPISODE_CACHE_ROWS = 65_536


def _identity(stat):
    return ':'.join(str(value) for value in (
        stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
    ))


@lru_cache(maxsize=1)
def _directory_api():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    open_directory = kernel.CreateFileW
    open_directory.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                               ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    open_directory.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    return open_directory, close, ctypes.c_void_p(-1).value, ctypes.byref, ctypes.sizeof


def _directory_stamp(path):
    # On Windows stat's ctime can be creation time. Query the actual NTFS
    # change time on an open directory handle, without following reparse points.
    try:
        stat = path.lstat()
    except OSError:
        return None
    if not stat.st_ino or stat.st_file_attributes & 0x400:  # REPARSE_POINT
        return None
    open_directory, close, invalid, byref, sizeof = _directory_api()
    handle = open_directory(str(path), 0x80, 7, None, 3, 0x02200000, None)
    if handle is None or handle == invalid:
        return None
    try:
        layout, query = _windows_basic_info()
        info = layout()
        if (not query(handle, 0, byref(info), sizeof(info)) or not info.changed
                or info.attributes & 0x410 != 0x10):  # Must be a plain directory.
            return None
        return [stat.st_dev, stat.st_ino, info.created, info.written, info.changed]
    finally:
        close(handle)


class StagingIndex:
    def __init__(self, db):
        self.db = db
        self.pending = []
        self.task_updates = {}
        self.sidecar_updates = {}
        self.markers = EpisodeCatalog(db)
        self.episode_inventories = {}

    def duration(self, root, eid, marker_hash, signal, stat, read_duration, *, signal_hash=None):
        identity = _identity(stat) if signal_hash is None else 'sha256:' + signal_hash
        key = (str(root), eid, marker_hash, identity)
        try:
            row = self.db.execute(
                'SELECT duration_ns FROM durations_v1 '
                'WHERE root=? AND episode=? AND marker_sha=? AND signal_identity=?', key,
            ).fetchone()
        except sqlite3.Error:
            row = None
        if row is not None and type(row[0]) is int and row[0] > 0:
            return row[0]
        if signal_hash is None:
            duration_ns = read_duration(signal, eid)
            if _identity(signal.stat()) == identity:
                self.pending.append((*key, duration_ns))
        else:
            duration_ns = read_duration(signal, eid, expected_sha=signal_hash)
            self.pending.append((*key, duration_ns))
        return duration_ns

    def task_payload(self, path, encode):
        if not path.is_file() or not _MIN_TASK_SOURCE_BYTES <= path.stat().st_size <= _MAX_TASK_SOURCE_BYTES:
            return encode(path)
        with path.open('rb') as stream:
            content = stream.read(_MAX_TASK_SOURCE_BYTES + 1)
        if len(content) > _MAX_TASK_SOURCE_BYTES:
            return encode(path)
        # Content identity also works on NAS, where file timestamps can be coarse.
        key = sha256(f'legamer-stage-tasks-v1:{pa.__version__}'.encode() + sha256(content).digest()).digest()
        if key in self.task_updates:
            return self.task_updates[key]
        try:
            row = self.db.execute('SELECT payload, checksum FROM task_metadata_v1 '
                                  'WHERE key=? AND length(payload)<=?', (key, _MAX_TASK_PAYLOAD_BYTES)).fetchone()
        except sqlite3.Error:
            row = None
        if row is not None:
            payload, checksum = row
            if isinstance(payload, bytes) and sha256(key + payload).digest() == checksum:
                return payload
        payload = encode(pa.BufferReader(content))
        if len(payload) <= _MAX_TASK_PAYLOAD_BYTES:
            if len(self.task_updates) >= _MAX_TASK_CACHE_ENTRIES:
                del self.task_updates[next(iter(self.task_updates))]
            self.task_updates[key] = payload
        return payload

    def sidecars(self, root, episode_ids, scan):
        # Small inventories cost less to scan than to check directory handles.
        if len(episode_ids) < _MIN_SIDECAR_EPISODES or not _on_local_ntfs(root):
            return scan(root, episode_ids)
        key = sha256(json.dumps([str(root), sorted(episode_ids)]).encode()).digest()

        def unchanged(stamps):
            return '' in stamps and all(
                expected is not None
                and (not name or ('\\' not in name and ':' not in name
                                  and all(part and not part.startswith('.') for part in name.split('/'))))
                and _directory_stamp(root / name) == expected
                for name, expected in stamps.items()
            )

        try:
            row = self.db.execute(
                'SELECT payload, checksum FROM sidecar_inventory_v1 WHERE key=? AND length(payload)<=?',
                (key, _MAX_SIDECAR_PAYLOAD),
            ).fetchone()
            if row is not None and isinstance(row[0], bytes) and sha256(key + row[0]).digest() == row[1]:
                stamps, files = json.loads(row[0])
                if isinstance(stamps, dict) and isinstance(files, dict) and unchanged(stamps):
                    return files
        except (sqlite3.Error, ValueError):
            pass

        stamps = {}

        def remember(relative):
            if relative is None:
                stamps.clear()
            else:
                stamps[relative] = _directory_stamp(root / relative)

        files = scan(root, episode_ids, observe_directory=remember)
        if unchanged(stamps):
            payload = json.dumps((stamps, files), separators=(',', ':')).encode()
            if len(payload) <= _MAX_SIDECAR_PAYLOAD:
                if len(self.sidecar_updates) >= _MAX_SIDECAR_ENTRIES:
                    del self.sidecar_updates[next(iter(self.sidecar_updates))]
                self.sidecar_updates[key] = payload
        return files

    def observe_episode_inventory(self, root, episodes):
        self.episode_inventories[root] = set(episodes)

    def reconcile_empty_game(self, root):
        # Run on discovery even if no committed game remains to stage.
        try:
            self._prune_deleted_episodes(root, set())
        except sqlite3.Error:
            pass

    def _prune_deleted_episodes(self, root, episodes):
        folder = root/'meta'/'episodes'
        prefix = str(folder) + os.sep
        cached_markers = self.db.execute(
            'SELECT episode FROM markers_v1 WHERE episode>=? AND episode<?',
            (prefix, prefix + chr(0x10ffff)),
        )
        stale_markers = [(key,) for (key,) in cached_markers
                         if Path(key).parent == folder and Path(key).stem not in episodes]
        durations = self.db.execute('SELECT episode FROM durations_v1 WHERE root=?', (str(root),))
        stale_durations = [(str(root), eid) for (eid,) in durations if eid not in episodes]
        if not (stale_markers or stale_durations):
            return
        # Do not treat a filtered, interrupted, or changed inventory as deletion.
        if scan_episode_ids(folder) != episodes:
            return
        with self.db:
            self.db.executemany('DELETE FROM markers_v1 WHERE episode=?', stale_markers)
            self.db.executemany('DELETE FROM durations_v1 WHERE root=? AND episode=?', stale_durations)

    def publish(self):
        self.markers.publish()
        if not (self.pending or self.task_updates or self.sidecar_updates or self.episode_inventories):
            return
        try:
            with self.db:
                if self.pending:
                    self.db.executemany(
                        'INSERT OR REPLACE INTO durations_v1 VALUES (?, ?, ?, ?, ?)',
                        self.pending,
                    )
                if self.task_updates:
                    self.db.execute('CREATE TABLE IF NOT EXISTS task_metadata_v1 ('
                                    'key BLOB UNIQUE, payload BLOB, checksum BLOB)')
                    self.db.executemany('INSERT OR REPLACE INTO task_metadata_v1 VALUES (?, ?, ?)',
                                        ((key, payload, sha256(key + payload).digest())
                                         for key, payload in self.task_updates.items()))
                    self.db.execute('DELETE FROM task_metadata_v1 WHERE rowid NOT IN ('
                                    'SELECT rowid FROM task_metadata_v1 ORDER BY rowid DESC LIMIT ?)',
                                    (_MAX_TASK_CACHE_ENTRIES,))
                if self.sidecar_updates:
                    self.db.execute('CREATE TABLE IF NOT EXISTS sidecar_inventory_v1 ('
                                    'key BLOB UNIQUE, payload BLOB, checksum BLOB)')
                    self.db.executemany('INSERT OR REPLACE INTO sidecar_inventory_v1 VALUES (?, ?, ?)',
                                        ((key, payload, sha256(key + payload).digest())
                                         for key, payload in self.sidecar_updates.items()))
                    self.db.execute('DELETE FROM sidecar_inventory_v1 WHERE rowid NOT IN ('
                                    'SELECT rowid FROM sidecar_inventory_v1 ORDER BY rowid DESC LIMIT ?)',
                                    (_MAX_SIDECAR_ENTRIES,))
            for root, episodes in self.episode_inventories.items():
                self._prune_deleted_episodes(root, episodes)
            with self.db:
                for table in ('durations_v1', 'markers_v1'):
                    # Cache hits do not touch recency. Bound the stored rows across all roots.
                    oldest = self.db.execute(
                        f'SELECT rowid FROM {table} ORDER BY rowid DESC LIMIT 1 OFFSET ?',
                        (_MAX_EPISODE_CACHE_ROWS,),
                    ).fetchone()
                    if oldest is not None:
                        self.db.execute(f'DELETE FROM {table} WHERE rowid <= ?', oldest)
        except sqlite3.Error:
            pass  # Index publication is optional; the actual copied assets are verified.


@contextmanager
def staging_index(directory, *, database_name='.legamer-stage-index.sqlite3'):
    path = Path(directory) / database_name
    db = None
    index = None
    try:
        if not path.is_symlink() and directory.is_dir():
            db = sqlite3.connect(path, timeout=0.1)
            db.execute(
                'CREATE TABLE IF NOT EXISTS durations_v1 ('
                'root TEXT NOT NULL, episode TEXT NOT NULL, marker_sha TEXT NOT NULL, '
                'signal_identity TEXT NOT NULL, duration_ns INTEGER NOT NULL, '
                'PRIMARY KEY (root, episode))'
            )
            EpisodeCatalog.create_table(db)
            index = StagingIndex(db)
    except sqlite3.Error:
        pass  # Locked, corrupt, or read-only cache uses the existing Parquet reader.
    try:
        yield index
        if index is not None:
            index.publish()
    finally:
        if db is not None:
            db.close()
