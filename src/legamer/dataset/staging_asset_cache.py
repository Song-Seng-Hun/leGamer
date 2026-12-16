"""Optional content-addressed cache of verified archive bytes."""
from contextlib import closing, contextmanager, nullcontext
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

MIN_ASSET_BYTES = 64 * 1024
_CHUNK_BYTES = 1024 * 1024
_MIN_DB_OVERHEAD = 1024 * 1024


@lru_cache(maxsize=1)
def _windows_basic_info():
    import ctypes
    from ctypes import wintypes

    class BasicInfo(ctypes.Structure):
        _fields_ = [(key, ctypes.c_longlong) for key in ('created','accessed','written','changed')]
        _fields_ += [('attributes', wintypes.DWORD)]

    query = ctypes.WinDLL('kernel32', use_last_error=True).GetFileInformationByHandleEx
    query.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    query.restype = wintypes.BOOL
    return BasicInfo, query


def archive_stamp(path):
    """Require a reported metadata change time before trusting a prior source read."""
    try:
        if os.name == 'nt':
            import ctypes
            import msvcrt

            with path.open('rb') as stream:
                stat = os.fstat(stream.fileno())
                layout, query = _windows_basic_info()
                info = layout()
                if not query(msvcrt.get_osfhandle(stream.fileno()), 0, ctypes.byref(info), ctypes.sizeof(info)):
                    return None
                mtime, change = info.written, info.changed
        else:
            stat = path.stat()
            mtime, change = stat.st_mtime_ns, stat.st_ctime_ns
        if not stat.st_ino or not mtime or not change:
            return None
        return json.dumps((stat.st_dev,stat.st_ino,stat.st_size,mtime,change))
    except (OSError, AttributeError):
        return None


def _used_asset_bytes(db):
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='stage_usage_v1'"
    ).fetchone()
    if exists is not None:
        row = db.execute('SELECT used_bytes FROM stage_usage_v1 WHERE singleton=1').fetchone()
        if row is not None:
            return row[0]
    else:
        db.execute('CREATE TABLE stage_usage_v1 (singleton INTEGER PRIMARY KEY CHECK(singleton=1), '
                   'used_bytes INTEGER NOT NULL CHECK(used_bytes>=0)) WITHOUT ROWID')
        # Account for writes through existing clients that do not read the total.
        for event, delta in (
            ('INSERT', '+NEW.size'),
            ('DELETE', '-OLD.size'),
            ('UPDATE OF size', '+NEW.size-OLD.size'),
        ):
            name = event.split()[0].lower()
            db.execute(f'CREATE TRIGGER stage_usage_v1_{name} AFTER {event} ON stage_object_v1 '
                       f'BEGIN UPDATE stage_usage_v1 SET used_bytes=used_bytes{delta} WHERE singleton=1; END')
    used, = db.execute('SELECT COALESCE(SUM(size),0) FROM stage_object_v1').fetchone()
    db.execute('INSERT INTO stage_usage_v1 VALUES (1,?)', (used,))
    return used


def _make_asset_room(db, size, budget):
    remaining = _used_asset_bytes(db) + size - budget
    if remaining <= 0:
        return
    with closing(db.execute('SELECT rowid, size FROM stage_object_v1 ORDER BY rowid')) as oldest:
        for rowid, used in oldest:
            remaining -= used
            if remaining <= 0:
                break
        else:
            raise sqlite3.IntegrityError('staging cache payload total mismatch')
    # Delete references and chunks before objects so each content hash stays
    # intact for every source alias until its transaction commits.
    expired = 'SELECT sha FROM stage_object_v1 WHERE rowid<=?'
    db.execute(f'DELETE FROM stage_source_v1 WHERE sha IN ({expired})', (rowid,))
    db.execute(f'DELETE FROM stage_chunk_v1 WHERE sha IN ({expired})', (rowid,))
    db.execute('DELETE FROM stage_object_v1 WHERE rowid<=?', (rowid,))


class StagingAssetCache:
    def __init__(self, db, max_bytes):
        self.db = db
        self.max_bytes = max_bytes
        self.bad = set()

    def restore(self, source, stamp, expected, part):
        checksum = expected['sha256']
        if expected['size'] > self.max_bytes:
            return False
        try:
            handle = self.db.execute(
                'SELECT 1 FROM stage_source_v1 WHERE path=? AND stamp=? AND sha=?',
                (str(source), stamp, checksum),
            ).fetchone()
            if handle is None:
                return False
            hash_content = sha256()
            size = 0
            with part.open('wb') as output:
                for (block,) in self.db.execute(
                    'SELECT data FROM stage_chunk_v1 WHERE sha=? ORDER BY position', (checksum,),
                ):
                    if not isinstance(block,bytes) or len(block) > _CHUNK_BYTES or size+len(block)>expected['size']:
                        self.bad.add(checksum)
                        return False
                    size += len(block)
                    hash_content.update(block)
                    output.write(block)
            valid = size == expected['size'] and hash_content.hexdigest() == checksum
            if not valid:
                self.bad.add(checksum)
            return valid and archive_stamp(source) == stamp
        except (sqlite3.Error,OSError):
            return False

    def remember(self, source, stamp, expected, read_from, *, part=None):
        """Cache verified bytes, optionally writing the staged copy during the same read."""
        checksum,size = expected['sha256'],expected['size']
        if size > self.max_bytes:
            return False
        verified = False
        try:
            with self.db:
                self.db.execute('BEGIN IMMEDIATE')
                present = self.db.execute('SELECT size FROM stage_object_v1 WHERE sha=?',(checksum,)).fetchone()
                if present is None:
                    _make_asset_room(self.db, size, self.max_bytes)
                    self.db.execute('INSERT INTO stage_object_v1 VALUES (?,?)',(checksum,size))
                store = present is None or checksum in self.bad
                if store:
                    self.db.execute('DELETE FROM stage_chunk_v1 WHERE sha=?',(checksum,))
                hash_content = sha256()
                length = 0
                with read_from.open('rb') as stream, (part.open('wb') if part is not None else nullcontext()) as output:
                    for i, block in enumerate(iter(lambda:stream.read(_CHUNK_BYTES),b'')):
                        length += len(block)
                        if length > size:
                            break
                        hash_content.update(block)
                        if output is not None:
                            output.write(block)
                        if store:
                            self.db.execute('INSERT INTO stage_chunk_v1 VALUES (?,?,?)', (checksum,i,block))
                verified = length == size and hash_content.hexdigest() == checksum
                if not verified:
                    self.db.rollback()
                    if part is not None:
                        raise ValueError('copied asset checksum mismatch: ' + str(source))
                    return False
                if part is not None and archive_stamp(source) != stamp:
                    self.db.rollback()
                    return True  # The copied bytes verified, but the source alias is no longer stable.
                self.db.execute('INSERT INTO stage_source_v1 VALUES (?,?,?) '
                                'ON CONFLICT(path) DO UPDATE SET stamp=excluded.stamp, sha=excluded.sha '
                                'WHERE stage_source_v1.stamp IS NOT excluded.stamp '
                                'OR stage_source_v1.sha IS NOT excluded.sha', (str(source), stamp, checksum))
            self.bad.discard(checksum)
        except (OSError,sqlite3.Error):
            pass  # If verification did not finish, the caller hashes the staged file.
        return verified


@contextmanager
def staging_asset_cache(path, max_bytes):
    db = None
    cache = None
    try:
        if path is not None and not path.is_symlink() and (max_bytes or path.is_file()):
            path.parent.mkdir(parents=True,exist_ok=True)
            db = sqlite3.connect(path,timeout=.1)
            with db:
                db.execute('BEGIN IMMEDIATE')
                db.execute('CREATE TABLE IF NOT EXISTS stage_object_v1 (sha TEXT PRIMARY KEY,size INTEGER NOT NULL)')
                db.execute('CREATE TABLE IF NOT EXISTS stage_chunk_v1 (sha TEXT NOT NULL,position INTEGER NOT NULL,'
                           'data BLOB NOT NULL,PRIMARY KEY (sha,position))')
                db.execute('CREATE TABLE IF NOT EXISTS stage_source_v1 (path TEXT PRIMARY KEY,stamp TEXT NOT NULL,sha TEXT NOT NULL)')
                if db.execute('SELECT 1 FROM stage_object_v1 LIMIT 1').fetchone() is not None:
                    _make_asset_room(db, 0, max_bytes)
            page_size, = db.execute('PRAGMA page_size').fetchone()
            # Reserve room for SQLite indexes and source aliases beyond payload.
            page_limit = (max_bytes + max(_MIN_DB_OVERHEAD, max_bytes // 16)) // page_size
            pages, = db.execute('PRAGMA page_count').fetchone()
            if pages > page_limit:
                free, = db.execute('PRAGMA freelist_count').fetchone()
                # Only rewrite to recover space after exceeding the file cap.
                # Routine FIFO evictions can reuse freed pages in place.
                tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                owned = {'stage_object_v1', 'stage_chunk_v1', 'stage_source_v1', 'stage_usage_v1'}
                if pages - free <= page_limit and tables <= owned:
                    db.execute('VACUUM')
            if db.execute(f'PRAGMA max_page_count={page_limit}').fetchone()[0] <= page_limit and max_bytes:
                cache = StagingAssetCache(db,max_bytes)
    except (OSError,sqlite3.Error):
        pass
    try:
        yield cache
    finally:
        if db is not None:
            db.close()
