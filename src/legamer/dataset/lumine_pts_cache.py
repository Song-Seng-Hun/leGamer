"""Bounded cache of verified causal-decoder timestamp prefixes."""
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from math import isfinite
import sqlite3
from struct import Struct, error as StructError

import numpy as np


PTS = Struct('<q')
_STREAM = Struct('<IId')
MAX_PAYLOAD = 1024**2
_MAX_DATABASE = 40 * 1024**2
_APP_ID = 0x4C475054


class TimestampCache:
    def __init__(self, path):
        self.path = path
        self._reader = None
        self._read_stack = None

    @contextmanager
    def read_session(self):
        with ExitStack() as stack:
            self._read_stack = stack
            try:
                yield
            finally:
                self._reader = self._read_stack = None

    def _read_row(self, query, values):
        path = self.path
        try:
            with ExitStack() as opening:
                db = self._reader
                if db is None:
                    if path.resolve() != path or not path.is_file():
                        return None
                    db = opening.enter_context(closing(sqlite3.connect(
                        path.as_uri()+'?mode=ro', uri=True, timeout=.1)))
                    with closing(db.execute('PRAGMA application_id')) as cursor:
                        if cursor.fetchone()[0] != _APP_ID:
                            return None
                    if self._read_stack is not None:
                        self._read_stack.enter_context(opening.pop_all())
                        self._reader = db
                with closing(db.execute(query, values)) as cursor:
                    return cursor.fetchone()
        except (OSError, sqlite3.Error, OverflowError):
            pass
        return None

    def read(self, key, frames):
        row = self._read_row('SELECT frames, payload, checksum FROM timestamps '
                             'WHERE key=? AND frames>=? AND length(payload)<=?',
                             (key, frames, MAX_PAYLOAD))
        if row is not None:
            covered, payload, checksum = row
            if (type(covered) is int and covered >= frames and type(payload) is bytes
                    and payload and len(payload) % PTS.size == 0
                    and sha256(key + str(covered).encode() + payload).digest() == checksum):
                values = np.frombuffer(payload, dtype='<i8')
                if values[0] == 0 and np.all(values[1:] >= values[:-1]):
                    return values
        return None

    def read_stream(self, key):
        row = self._read_row('SELECT payload, checksum FROM streams_v1 WHERE key=? AND length(payload)=?',
                             (key, _STREAM.size))
        if row is not None:
            payload, checksum = row
            if (type(payload) is bytes and len(payload) == _STREAM.size
                    and sha256(b'stream-v1' + key + payload).digest() == checksum):
                width, height, duration = _STREAM.unpack(payload)
                if width > 0 and height > 0 and isfinite(duration) and duration > 0:
                    return width, height, duration
        return None

    def event_validated(self, event_key):
        row = self._read_row('SELECT checksum FROM event_proofs_v1 WHERE key=?', (event_key,))
        return row == (sha256(b'events-verified-v1' + event_key).digest(),)

    def write(self, key, frames, payload, *, stream=None, event_key=None):
        path = self.path
        payload = bytes(payload) if payload and len(payload) <= MAX_PAYLOAD else None
        try:
            stream_payload = _STREAM.pack(*stream) if stream is not None else None
        except StructError:
            stream_payload = None
        if (payload is None and stream_payload is None and event_key is None) or path.resolve() != path:
            return
        try:
            with closing(sqlite3.connect(path, timeout=.1)) as db, db:
                size, = db.execute('PRAGMA page_size').fetchone()
                limit = _MAX_DATABASE // size
                if db.execute(f'PRAGMA max_page_count={limit}').fetchone()[0] > limit:
                    return
                db.execute('BEGIN IMMEDIATE')
                app, = db.execute('PRAGMA application_id').fetchone()
                if app == 0 and db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone() is None:
                    db.execute(f'PRAGMA application_id={_APP_ID}')
                    db.execute('CREATE TABLE timestamps (key BLOB UNIQUE, frames INTEGER, payload BLOB, checksum BLOB)')
                elif app != _APP_ID:
                    return
                if payload is not None:
                    db.execute('DELETE FROM timestamps WHERE key=?', (key,))
                    db.execute('DELETE FROM timestamps WHERE rowid IN '
                               '(SELECT rowid FROM timestamps ORDER BY rowid DESC LIMIT -1 OFFSET 31)')
                    db.execute('INSERT INTO timestamps VALUES (?, ?, ?, ?)',
                               (key, frames, payload, sha256(key + str(frames).encode() + payload).digest()))
                if stream_payload is not None:
                    db.execute('CREATE TABLE IF NOT EXISTS streams_v1 '
                               '(key BLOB UNIQUE, payload BLOB NOT NULL, checksum BLOB NOT NULL)')
                    db.execute('DELETE FROM streams_v1 WHERE key=?', (key,))
                    db.execute('DELETE FROM streams_v1 WHERE rowid IN '
                               '(SELECT rowid FROM streams_v1 ORDER BY rowid DESC LIMIT -1 OFFSET 31)')
                    db.execute('INSERT INTO streams_v1 VALUES (?, ?, ?)',
                               (key, stream_payload, sha256(b'stream-v1' + key + stream_payload).digest()))
                if event_key is not None:
                    db.execute('CREATE TABLE IF NOT EXISTS event_proofs_v1 '
                               '(key BLOB UNIQUE, checksum BLOB NOT NULL)')
                    db.execute('DELETE FROM event_proofs_v1 WHERE key=?', (event_key,))
                    db.execute('DELETE FROM event_proofs_v1 WHERE rowid IN '
                               '(SELECT rowid FROM event_proofs_v1 ORDER BY rowid DESC LIMIT -1 OFFSET 511)')
                    db.execute('INSERT INTO event_proofs_v1 VALUES (?, ?)',
                               (event_key, sha256(b'events-verified-v1' + event_key).digest()))
        except (OSError, sqlite3.Error, OverflowError):
            pass
