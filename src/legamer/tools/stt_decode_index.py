"""SQLite storage for private, checksummed raw transcription rows."""
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
import json
import sqlite3
from time import time_ns

from .stt_cache_limits import cache_page_limit, write_with_pressure


SOURCE_RANGE_READ_BATCH = 32
_MAX_PREFETCH_PAYLOAD_BYTES = 64 * 1024
_MAX_PENDING_ROWS = 8
_MAX_PENDING_BYTES = 1024**2
_CACHE_BYTES = 128 * 1024**2
_MAX_ROW_BYTES = 2 * 1024**2
_PUT_RAW = ('INSERT INTO decode_rows(key, payload, checksum, stored_ns) VALUES (?, ?, ?, ?) '
            'ON CONFLICT(key) DO UPDATE SET payload=excluded.payload, checksum=excluded.checksum, '
            'stored_ns=excluded.stored_ns WHERE decode_rows.payload IS NOT excluded.payload '
            'OR decode_rows.checksum IS NOT excluded.checksum')


def _verified_rows(key, payload, checksum):
    if isinstance(payload, bytes) and sha256(key + payload).digest() == checksum:
        rows = json.loads(payload)
        if isinstance(rows, list):
            return rows
    return None


def _verified_alias_rows(alias, key, alias_checksum, payload, checksum):
    if isinstance(key, bytes) and len(key) == 32 and sha256(alias + key).digest() == alias_checksum:
        return _verified_rows(key, payload, checksum)
    return None


class DecodeIndex:
    def __init__(self, folder):
        self.folder = folder
        self.path = folder / 'raw-decoding-v1.sqlite3'
        self.reader = None
        self.writer = None
        self.stack = None
        self.pending = {}
        self.pending_bytes = 0

    @contextmanager
    def session(self):
        with ExitStack() as stack:
            self.stack = stack
            try:
                yield
            finally:
                try:
                    self._flush()
                finally:
                    self.reader = self.writer = self.stack = None

    def _reader(self, temporary):
        if self.reader is not None:
            return self.reader
        if self.path.is_symlink() or not self.path.is_file():
            return None
        connection = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True, timeout=.1)
        reader = (self.stack or temporary).enter_context(closing(connection))
        if self.stack is not None:
            self.reader = reader
        return reader

    def read_aliases(self, aliases):
        aliases = tuple(dict.fromkeys(aliases))
        if not aliases or len(aliases) > SOURCE_RANGE_READ_BATCH:
            return {}
        found = {}
        placeholders = ','.join('?' for _ in aliases)
        try:
            with ExitStack() as temporary:
                db = self._reader(temporary)
                if db is None:
                    return found
                with closing(db.execute(
                    'SELECT r.alias, r.pcm_key, r.checksum, d.payload, d.checksum FROM source_ranges r '
                    f'JOIN decode_rows d ON r.pcm_key=d.key WHERE r.alias IN ({placeholders}) '
                    'AND length(d.payload)<=?', (*aliases, _MAX_PREFETCH_PAYLOAD_BYTES),
                )) as matches:
                    for alias, key, alias_checksum, payload, checksum in matches:
                        try:
                            rows = _verified_alias_rows(alias, key, alias_checksum, payload, checksum)
                        except ValueError:
                            continue
                        if rows is not None:
                            found[alias] = rows
        except (OSError, sqlite3.Error):
            pass
        return found

    def read(self, *, key=None, alias=None):
        if alias is None and (pending := self.pending.get(key)) is not None:
            try:
                rows = json.loads(pending[1])
                if isinstance(rows, list):
                    return rows
            except ValueError:
                pass
        try:
            with ExitStack() as temporary:
                db = self._reader(temporary)
                if db is None:
                    return None
                if alias is None:
                    with closing(db.execute('SELECT payload, checksum FROM decode_rows WHERE key=? AND length(payload)<=?',
                                            (key, _MAX_ROW_BYTES))) as cursor:
                        row = cursor.fetchone()
                    if row is None:
                        return None
                    payload, checksum = row
                else:
                    with closing(db.execute(
                        'SELECT r.pcm_key, r.checksum, d.payload, d.checksum FROM source_ranges r '
                        'JOIN decode_rows d ON r.pcm_key=d.key WHERE r.alias=? AND length(d.payload)<=?',
                        (alias, _MAX_ROW_BYTES),
                    )) as cursor:
                        row = cursor.fetchone()
                    if row is None:
                        return None
                    return _verified_alias_rows(alias, *row)
                return _verified_rows(key, payload, checksum)
        except (OSError, sqlite3.Error, ValueError):
            pass
        return None

    def _flush(self):
        if not self.pending:
            return True
        pending = self.pending
        self.pending = {}
        self.pending_bytes = 0
        return self._write(_PUT_RAW, pending.values())

    def store(self, key, payload):
        if len(payload) > min(_MAX_ROW_BYTES, _CACHE_BYTES // 4):
            return False
        row = (key, payload, sha256(key + payload).digest(), time_ns())
        if self.stack is None or len(payload) >= _MAX_PENDING_BYTES:
            self._flush()
            return self._write(_PUT_RAW, (row,))
        previous = self.pending.get(key)
        previous_bytes = len(previous[1]) if previous is not None else 0
        size = self.pending_bytes - previous_bytes + len(payload)
        if size > _MAX_PENDING_BYTES:
            self._flush()
            size = len(payload)
        self.pending[key] = row
        self.pending_bytes = size
        if len(self.pending) >= _MAX_PENDING_ROWS or size >= _MAX_PENDING_BYTES:
            return self._flush()
        return True

    def publish(self, links):
        if links:
            self._flush()  # Source aliases can only point to committed raw rows.
            self._write(
                'INSERT INTO source_ranges(alias, pcm_key, checksum, stored_ns) SELECT ?, ?, ?, ? '
                'WHERE EXISTS (SELECT 1 FROM decode_rows WHERE key=?) '
                'ON CONFLICT(alias) DO UPDATE SET pcm_key=excluded.pcm_key, checksum=excluded.checksum, '
                'stored_ns=excluded.stored_ns WHERE source_ranges.pcm_key IS NOT excluded.pcm_key '
                'OR source_ranges.checksum IS NOT excluded.checksum',
                [(alias, key, sha256(alias + key).digest(), time_ns(), key) for alias, key in links],
            )

    def _write(self, query, params):
        if self.folder.is_symlink() or self.path.is_symlink():
            return False
        params = tuple(params)
        try:
            with ExitStack() as temporary:
                db = self.writer
                if db is None:
                    self.folder.mkdir(parents=True, exist_ok=True)
                    db = temporary.enter_context(closing(sqlite3.connect(self.path, timeout=.1)))
                    if not cache_page_limit(db, _CACHE_BYTES):
                        return False
                    with db:
                        db.execute('BEGIN IMMEDIATE')
                        for table, spec in (
                            ('decode_rows', 'key BLOB PRIMARY KEY, payload BLOB, checksum BLOB'),
                            ('source_ranges', 'alias BLOB PRIMARY KEY, pcm_key BLOB, checksum BLOB'),
                        ):
                            db.execute(f'CREATE TABLE IF NOT EXISTS {table} ({spec}, '
                                       'stored_ns INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID')
                            if not any(row[1] == 'stored_ns' for row in db.execute(f'PRAGMA table_info({table})')):
                                db.execute(f'ALTER TABLE {table} ADD COLUMN stored_ns INTEGER NOT NULL DEFAULT 0')
                    if self.stack is not None:
                        self.stack.enter_context(temporary.pop_all())
                        self.writer = db
                def evict():
                    if query == _PUT_RAW:
                        db.execute('DELETE FROM source_ranges WHERE pcm_key IN '
                                   '(SELECT key FROM decode_rows ORDER BY stored_ns, key LIMIT 128)')
                        db.execute('DELETE FROM decode_rows WHERE key IN '
                                   '(SELECT key FROM decode_rows ORDER BY stored_ns, key LIMIT 128)')
                    db.execute('DELETE FROM source_ranges WHERE alias IN '
                               '(SELECT alias FROM source_ranges ORDER BY stored_ns, alias LIMIT 128)')

                write_with_pressure(db, lambda: db.executemany(query, params), evict)
        except (OSError, sqlite3.Error):
            return False
        return True
