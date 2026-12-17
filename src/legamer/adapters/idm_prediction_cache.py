"""Streaming, replaceable per-episode SQLite predictions for offline IDM."""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import re
import sqlite3

from ..core.action import ActionStep
from ..dataset.aligned_label_cache import maintain_cache_directory
from ..tools.stt_cache_limits import cache_page_limit


_ROWS = 'SELECT tick, action, confidence, witness FROM predictions ORDER BY tick'
_MAX_LABEL_BYTES = 8 * 1024**2
_MAX_LABEL_VARIANTS = 3
_LABEL_BYTE_BUDGET = 16 * 1024**2
_DATABASE_BYTES = 64 * 1024**2
_FOLDER_BYTES = 1024**3
_FOLDER_FILES = 1024
_PREDICTION_FILENAME = re.compile(r'[0-9a-f]{64}\.sqlite3')


def _maintain_predictions(path, bytes_written):
    maintain_cache_directory(path.parent, path, bytes_written, suffix='.sqlite3', byte_limit=_FOLDER_BYTES,
                             file_limit=_FOLDER_FILES, name_pattern=_PREDICTION_FILENAME)


def prediction_cache_path(folder, source, eid):
    name = sha256(f'{source}\n{eid}'.encode()).hexdigest()
    return Path(folder) / f'{name}.sqlite3'


def _label_receipt(key, total, accepted, digest):
    return sha256(json.dumps((key, total, accepted, digest), separators=(',', ':')).encode()).digest()


def read_verified_labels(path, key):
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        return None
    try:
        with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=.1)) as db:
            params = (key, _MAX_LABEL_BYTES)
            try:
                row = db.execute('SELECT total, accepted, payload, receipt FROM action_labels '
                                 'WHERE key=? AND length(payload)<=?', params).fetchone()
            except sqlite3.OperationalError:
                row = db.execute('SELECT total, accepted, payload, receipt FROM labels_v1 '
                                 'WHERE slot=1 AND key=? AND length(payload)<=?', params).fetchone()
        if row is not None:
            total, accepted, payload, receipt = row
            if (type(total) is int and type(accepted) is int and 0 <= accepted <= total
                and isinstance(payload, bytes) and payload):
                digest = sha256(payload).hexdigest()
                if _label_receipt(key, total, accepted, digest) == receipt:
                    return total, accepted, payload, digest
    except (OSError, sqlite3.Error):
        pass
    return None


def remember_verified_labels(path, prediction_key, key, total, accepted, payload, digest):
    if len(payload) > min(_MAX_LABEL_BYTES, _LABEL_BYTE_BUDGET) or path.parent.is_symlink() or path.is_symlink():
        return
    try:
        with closing(sqlite3.connect(path.as_uri()+'?mode=rw', uri=True, timeout=.1)) as db, db:
            if not cache_page_limit(db, _DATABASE_BYTES):
                return
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT 1 FROM identity WHERE cache_key=?', (prediction_key,)).fetchone() is None:
                return
            db.execute('CREATE TABLE IF NOT EXISTS action_labels (sequence INTEGER PRIMARY KEY, '
                       'key TEXT UNIQUE, total INTEGER, accepted INTEGER, payload BLOB, receipt BLOB)')
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='labels_v1'").fetchone():
                db.execute('INSERT OR IGNORE INTO action_labels (key, total, accepted, payload, receipt) '
                           'SELECT key, total, accepted, payload, receipt FROM labels_v1 '
                           'WHERE length(payload)<=?', (_MAX_LABEL_BYTES,))
                db.execute('DROP TABLE labels_v1')
            rows = db.execute('SELECT sequence, length(payload) FROM action_labels WHERE key<>? '
                              'ORDER BY sequence DESC', (key,)).fetchall()
            retained_bytes = len(payload)
            for position, (sequence, size) in enumerate(rows, 1):
                retained_bytes += size
                if position >= _MAX_LABEL_VARIANTS or retained_bytes > _LABEL_BYTE_BUDGET:
                    db.execute('DELETE FROM action_labels WHERE sequence<=?', (sequence,))
                    break
            db.execute('INSERT OR REPLACE INTO action_labels (key, total, accepted, payload, receipt) '
                       'VALUES (?, ?, ?, ?, ?)',
                       (key, total, accepted, payload, _label_receipt(key, total, accepted, digest)))
        _maintain_predictions(path, len(payload))
    except (OSError, sqlite3.Error):
        pass  # Prediction and label persistence are optional.


def _digest_row(checksum, row):
    checksum.update(json.dumps(row, separators=(',', ':'), allow_nan=False).encode())
    checksum.update(b'\n')


def _open_valid(path, key):
    if path.is_symlink() or not path.is_file():
        return None
    db = None
    valid = False
    try:
        db = sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=.1)
        db.execute('BEGIN')
        meta = db.execute('SELECT cache_key, num_rows, sha256 FROM identity').fetchone()
        if meta is None or meta[0] != key:
            return None
        checksum = sha256()
        count = 0
        for row in db.execute(_ROWS):
            _digest_row(checksum, row)
            count += 1
        valid = (count, checksum.hexdigest()) == meta[1:]
        return db if valid else None
    except (sqlite3.Error, TypeError, ValueError):
        return None
    finally:
        if db is not None and not valid:
            db.close()


def cached_predictions(folder, source, eid, key, generate):
    folder = Path(folder)
    path = prediction_cache_path(folder, source, eid)
    if key is None or folder.is_symlink() or path.is_symlink():
        yield from generate()
        return
    db = _open_valid(path, key)
    if db is not None:
        with closing(db):
            for tick, action_json, confidence, witness in db.execute(_ROWS):
                data = json.loads(action_json)
                data['commands'] = tuple(data['commands'])
                yield tick, ActionStep(**data), float(confidence), witness
        return

    try:
        folder.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(dir=folder, prefix='.predictions-')
    except OSError:
        yield from generate()
        return
    with temporary:
        private = Path(temporary.name) / 'episode.sqlite3'
        db = None
        writable = False
        try:
            try:
                db = sqlite3.connect(private)
                if cache_page_limit(db, _DATABASE_BYTES):
                    db.execute('CREATE TABLE identity (cache_key TEXT, num_rows INTEGER, sha256 TEXT)')
                    db.execute('CREATE TABLE predictions (tick INTEGER PRIMARY KEY, action TEXT, '
                               'confidence TEXT, witness INTEGER)')
                    writable = True
            except sqlite3.Error:
                pass
            checksum = sha256()
            count = 0
            with closing(generate()) as predictions:
                for tick, action, confidence, witness in predictions:
                    if writable:
                        row = (tick, json.dumps(asdict(action), separators=(',', ':')), repr(confidence), witness)
                        try:
                            db.execute('INSERT INTO predictions VALUES (?, ?, ?, ?)', row)
                            _digest_row(checksum, row)
                            count += 1
                        except sqlite3.Error:
                            writable = False
                    yield tick, action, confidence, witness
            if writable:
                db.execute('INSERT INTO identity VALUES (?, ?, ?)', (key, count, checksum.hexdigest()))
                db.commit()
        except sqlite3.Error:
            writable = False
        finally:
            if db is not None:
                db.close()
        if writable:
            try:
                os.replace(private, path)
                _maintain_predictions(path, path.stat().st_size)
            except OSError:
                pass  # A concurrent reader or unavailable cache never blocks output.
