"""Local SHA-256 reuse for offline tools."""
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from hashlib import sha256
import os
import re
import sqlite3

from ..dataset.staging_asset_cache import archive_stamp
from .stt_cache_limits import cache_page_limit, evict_oldest, write_with_pressure


_HASH_WRITE_BATCH = 32
_HASH_CACHE_BYTES = 16 * 1024**2


def file_sha256(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _on_local_ntfs(path):
    if os.name != 'nt':
        return False
    import ctypes
    from ctypes import wintypes

    volume = ctypes.create_unicode_buffer(32768)
    kernel = ctypes.windll.kernel32
    mount = kernel.GetVolumePathNameW
    mount.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    mount.restype = wintypes.BOOL
    drive_type = kernel.GetDriveTypeW
    drive_type.argtypes = (wintypes.LPCWSTR,)
    drive_type.restype = wintypes.UINT
    if not mount(str(path), volume, len(volume)) or drive_type(volume.value) != 3:
        return False  # DRIVE_FIXED
    info = kernel.GetVolumeInformationW
    info.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD,
                     wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPDWORD,
                     wintypes.LPWSTR, wintypes.DWORD)
    info.restype = wintypes.BOOL
    name = ctypes.create_unicode_buffer(32)
    return bool(info(volume.value, None, 0, None, None, None, name, len(name))) and name.value == 'NTFS'


def cached_weight_sha256(path, folder):
    return cached_file_sha256(path, folder, database_name='model-hashes-v1.sqlite3')


@contextmanager
def _hash_rows(database):
    with ExitStack() as stack:
        db = None

        def lookup(name, stamp):
            nonlocal db
            if db is None:
                if not database.is_file():
                    return None
                db = stack.enter_context(closing(sqlite3.connect(database.as_uri()+'?mode=ro', uri=True, timeout=.1)))
            with closing(db.execute('SELECT sha, checksum FROM weight_hashes_v1 WHERE path=? AND stamp=?',
                                    (name, stamp))) as rows:
                return rows.fetchone()

        yield lookup


@contextmanager
def _hash_writer(database):
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database, timeout=.1)) as db:
        writable = cache_page_limit(db, _HASH_CACHE_BYTES)
        if writable:
            db.execute('CREATE TABLE IF NOT EXISTS weight_hashes_v1 (path TEXT PRIMARY KEY, '
                       'stamp TEXT NOT NULL, sha TEXT NOT NULL, checksum BLOB NOT NULL)')

        def store(rows):
            if not writable:
                return
            payloads = tuple((*row, *row) for row in rows)

            def save():
                db.executemany('INSERT OR REPLACE INTO weight_hashes_v1 SELECT ?,?,?,? '
                               'WHERE NOT EXISTS (SELECT 1 FROM weight_hashes_v1 WHERE '
                               'path=? AND stamp=? AND sha=? AND checksum=?)', payloads)

            def evict():
                needed = sum(len(row[0].encode()) + len(row[1].encode()) + 224 for row in payloads) + 8 * 1024
                evict_oldest(db, 'weight_hashes_v1', 'length(path) + length(stamp) + 128', needed)

            write_with_pressure(db, save, evict)

        yield store


@contextmanager
def file_sha256_read_session(*, batch_writes=False, publish_pending=None):
    """Reuse bounded digest connections and optionally batch verified digest writes."""
    readers, writers, pending = {}, {}, {}
    with ExitStack() as stack:
        def lookup(database, name, stamp):
            queued = pending.get(database)
            if queued is not None:
                row = queued.get(name)
                if row is not None and row[1] == stamp:
                    return row[2:]
            reader = readers.get(database) if readers is not None else None
            if reader is not None:
                return reader(name, stamp)
            if readers is None or len(readers) >= 8:
                with _hash_rows(database) as single:
                    return single(name, stamp)
            if not database.is_file():
                return None
            reader = readers[database] = stack.enter_context(_hash_rows(database))
            return reader(name, stamp)

        def write_rows(database, rows):
            writer = writers.get(database) if writers is not None else None
            if writer is None:
                if writers is None or len(writers) >= 8:
                    with _hash_writer(database) as single:
                        return single(rows)
                writer = writers[database] = stack.enter_context(_hash_writer(database))
            return writer(rows)

        def flush(database):
            rows = pending.pop(database)
            try:
                write_rows(database, rows.values())
            except (OSError, sqlite3.Error):
                pass  # The source digests were already verified.

        def remember(database, row):
            if not batch_writes or writers is None:
                return write_rows(database, (row,))
            queued = pending.setdefault(database, {})
            queued[row[0]] = row
            if len(queued) >= _HASH_WRITE_BATCH and publish_pending is None:
                flush(database)

        try:
            yield partial(cached_file_sha256, _lookup=lookup, _write=remember)
        finally:
            # A recovery may complete and remove the only job that can reuse
            # its pending digests. In that case no writer or DB is needed.
            if publish_pending is None or publish_pending():
                for database in tuple(pending):
                    flush(database)
            pending.clear()
            # Escaped replay objects still use ordinary one-shot connections.
            readers = writers = None


@contextmanager
def cached_file_sha256_session(folder, *, database_name, batch_writes=False):
    with file_sha256_read_session(batch_writes=batch_writes) as cached:
        yield partial(cached, folder=folder, database_name=database_name)


def cached_file_sha256(path, folder, *, database_name, memory=None, read_only=False, read_first=None,
                       _lookup=None, _write=None):
    resolved = path.resolve(strict=True)
    stamp = archive_stamp(resolved)
    if stamp is None:
        return file_sha256(path)
    saved = memory.get(resolved) if memory is not None else None
    if saved is not None and saved[0] == stamp:
        return saved[1]
    database = folder/database_name
    local = _on_local_ntfs(resolved)
    persistent = local and not (folder.is_symlink() or database.is_symlink())

    name = str(resolved)
    identity = name.encode() + bytes(1) + stamp.encode()
    digest = None
    databases = []
    if local and read_first is not None and not (read_first.is_symlink() or read_first.parent.is_symlink()):
        databases.append(read_first)
    if persistent:
        databases.append(database)
    for candidate in databases:
        try:
            if _lookup is None:
                with _hash_rows(candidate) as lookup:
                    row = lookup(name, stamp)
            else:
                row = _lookup(candidate, name, stamp)
            if (row is not None and isinstance(row[0], str) and re.fullmatch(r'[0-9a-f]{64}', row[0])
                    and sha256(identity + row[0].encode()).digest() == row[1]):
                digest = row[0]
                break
        except (OSError, sqlite3.Error):
            continue

    fresh = digest is None
    if fresh:
        digest = file_sha256(resolved)
    if path.resolve(strict=True) != resolved or archive_stamp(resolved) != stamp:
        raise OSError('File changed during digest verification')
    if fresh and persistent and not read_only:
        row = (name, stamp, digest, sha256(identity + digest.encode()).digest())
        try:
            if _write is None:
                with _hash_writer(database) as store:
                    store((row,))
            else:
                _write(database, row)
        except (OSError, sqlite3.Error):
            pass
    if memory is not None:
        memory[resolved] = stamp, digest
    return digest
