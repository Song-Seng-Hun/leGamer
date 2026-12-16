"""Bounded, disposable cache for offline video scene scores."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from struct import Struct

import numpy as np

_HEADER = Struct('<II')
_MAX_PAYLOAD = 1024**2
_MAX_DATABASE = 40 * 1024**2
_APPLICATION_ID = 0x4C475343


class SceneScoreCache:
    MAX_SCORES = (_MAX_PAYLOAD - _HEADER.size) // 4

    def __init__(self, path, source):
        self.path = Path(path).absolute()
        if self.path == source or self.path.resolve() != self.path or self.path.drive.startswith('\\\\'):
            raise ValueError('scene score cache requires a separate, unlinked local file')

    def read(self, key, *, max_long_side):
        if (type(max_long_side) is not int or max_long_side < 16
            or not self.path.is_file() or self.path.is_symlink()):
            return None
        try:
            with closing(sqlite3.connect(self.path.as_uri()+'?mode=ro', uri=True, timeout=.1)) as db:
                if db.execute('PRAGMA application_id').fetchone()[0] != _APPLICATION_ID:
                    return None
                row = db.execute('SELECT payload, sha FROM scene_scores WHERE key=? AND length(payload)<=?',
                                 (key, _MAX_PAYLOAD)).fetchone()
            if row is None:
                return None
            payload, checksum = row
            if (type(payload) is not bytes or len(payload) <= _HEADER.size
                or sha256(key.encode() + payload).digest() != checksum):
                return None
            width, height = _HEADER.unpack_from(payload)
            scores = np.frombuffer(payload, dtype='<f4', offset=_HEADER.size)
            if (16 <= width <= max_long_side and 16 <= height <= max_long_side
                and width % 2 == height % 2 == 0 and len(scores) and scores[0] == 0
                and np.all((scores >= 0) & (scores <= 255))):
                return width, height, scores
        except (OSError, sqlite3.Error, ValueError):
            pass
        return None

    def write(self, key, width, height, scores):
        if self.path.is_symlink() or scores.nbytes + _HEADER.size > _MAX_PAYLOAD:
            return
        payload = _HEADER.pack(width, height) + scores.astype('<f4', copy=False).tobytes()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=.1)) as db, db:
                page_size, = db.execute('PRAGMA page_size').fetchone()
                max_pages = _MAX_DATABASE // page_size
                if db.execute(f'PRAGMA max_page_count={max_pages}').fetchone()[0] > max_pages:
                    return
                db.execute('BEGIN IMMEDIATE')
                app, = db.execute('PRAGMA application_id').fetchone()
                if app == 0 and db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone() is None:
                    db.execute(f'PRAGMA application_id={_APPLICATION_ID}')
                    db.execute('CREATE TABLE scene_scores (key TEXT UNIQUE, payload BLOB NOT NULL, sha BLOB NOT NULL)')
                elif app != _APPLICATION_ID:
                    return
                db.execute('DELETE FROM scene_scores WHERE key=?', (key,))
                db.execute('DELETE FROM scene_scores WHERE rowid IN '
                           '(SELECT rowid FROM scene_scores ORDER BY rowid DESC LIMIT -1 OFFSET 31)')
                db.execute('INSERT INTO scene_scores VALUES (?, ?, ?)',
                           (key, payload, sha256(key.encode() + payload).digest()))
        except (OSError, sqlite3.Error):
            pass
