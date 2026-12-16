"""Disposable, source-bound catalogue of decoded episode commit markers."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

from .episode_marker import read_episode_marker
from .staging_asset_cache import archive_stamp
from ..tools.stt_model_hash import _on_local_ntfs


_MIN_REVISION_BYTES = 256 * 1024


def scan_episode_ids(folder):
    """Return a complete marker inventory or None if it could not be verified."""
    try:
        if folder.resolve() != folder:
            return None
        before = folder.stat()
        with os.scandir(folder) as entries:
            ids = {Path(entry.name).stem for entry in entries
                   if Path(entry.name).suffix.casefold() == '.parquet'}
        after = folder.stat()
        if (before.st_dev, before.st_ino, before.st_mtime_ns) == (
            after.st_dev, after.st_ino, after.st_mtime_ns
        ):
            return ids
    except OSError:
        pass
    return None


def prune_cached_episodes(db, table, folder, *, listed=None):
    """Reclaim derived rows only after confirming the source inventory."""
    try:
        cached = {episode for episode, in db.execute(f'SELECT episode FROM {table}')}
        if not cached or (listed is not None and cached <= listed):
            return
        observed = scan_episode_ids(folder)
        if observed is None or (listed is not None and observed != listed):
            return
        stale = cached - observed
        if stale:
            with db:
                db.executemany(f'DELETE FROM {table} WHERE episode=?', ((episode,) for episode in stale))
    except sqlite3.Error:
        pass  # Optional cache maintenance must not affect the source walk.


class EpisodeCatalog:
    @staticmethod
    def create_table(db):
        db.execute('CREATE TABLE IF NOT EXISTS markers_v1 ('
                   'episode TEXT PRIMARY KEY, source BLOB NOT NULL, '
                   'payload BLOB NOT NULL, digest BLOB NOT NULL)')

    def __init__(self, db, *, local_markers=None, read_only=False):
        self.db = db
        self.local_markers = local_markers
        self.read_only = read_only
        self.pending = {}

    def read(self, path, *, invalid_message='invalid episode commit marker'):
        if self.db is None:
            return read_episode_marker(path, invalid_message=invalid_message)
        return self.read_with_digest(path, invalid_message=invalid_message)[0]

    def read_with_digest(self, path, *, key=None, expected_digest=None,
                         invalid_message='invalid episode commit marker'):
        if key is None:
            key = path.stem
        # Small markers are cheaper to read than to query for NTFS change time.
        saved = saved_source = None
        stamp = None
        try:
            if self.db is not None:
                saved = self.db.execute(
                    'SELECT source, payload, digest FROM markers_v1 WHERE episode=?', (key,),
                ).fetchone()
            if saved is not None and len(saved[0]) >= 32 and sha256(saved[0] + saved[1]).digest() == saved[2]:
                row = json.loads(saved[1])
                if isinstance(row, dict) and row.get('episode_id') == path.stem and row.get('finalized') is True:
                    saved_source, payload = saved[:2]
        except (sqlite3.Error, TypeError, ValueError):
            pass  # Reparse the actual marker when the derived row is unavailable.

        if (self.local_markers is not None
                and (saved_source is None or saved_source[32:] or len(payload) >= _MIN_REVISION_BYTES)
                and path.absolute().parent == self.local_markers and not path.is_symlink()):
            stamp = archive_stamp(path)
            if stamp is not None and saved_source is not None and saved_source[32:] == stamp.encode():
                verified = saved_source[:32].hex()
                if expected_digest is None or verified == expected_digest:
                    return row, verified
        content = path.read_bytes()
        source = sha256(content).digest()
        verified = source.hex()
        if expected_digest is not None and verified != expected_digest:
            raise ValueError('changed episode marker')
        if saved_source is None or saved_source[:32] != source:
            row = read_episode_marker(path, content=content, invalid_message=invalid_message)
            if self.db is None or self.read_only:
                return row, verified
            try:
                payload = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
            except (TypeError, ValueError):
                return row, source.hex()  # Legacy extension columns may not round-trip through JSON.
            if json.loads(payload) != row:
                return row, source.hex()
        if self.read_only:
            return row, verified

        # Keep old hash-only rows readable. A revision joins the checksum
        # only after reading an unchanged large marker.
        revision = (stamp.encode() if len(content) >= _MIN_REVISION_BYTES and stamp is not None
                    and archive_stamp(path) == stamp else b'')
        identity = source + revision
        if identity != saved_source:
            self.pending[key] = (key, identity, payload, sha256(identity + payload).digest())
            if len(self.pending) >= 128:
                self.publish()
        return row, source.hex()

    def publish(self):
        if not self.pending:
            return
        try:
            with self.db:
                self.db.executemany('INSERT OR REPLACE INTO markers_v1 VALUES (?, ?, ?, ?)', self.pending.values())
        except sqlite3.Error:
            pass
        finally:
            self.pending.clear()


@contextmanager
def episode_catalog(root, *, enabled=True, read_only=False):
    db = None
    dataset = Path(root).resolve()
    folder = dataset / 'meta'
    path = folder / '.episode-catalog.sqlite3'
    try:
        managed_stage = enabled and any((base / 'staging_manifest.json').is_file() for base in (dataset, dataset.parent))
        if enabled and not managed_stage and folder.is_dir() and folder.resolve() == folder and not path.is_symlink():
            if read_only:
                if path.is_file():
                    db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=.1)
            else:
                db = sqlite3.connect(path, timeout=.1)
                EpisodeCatalog.create_table(db)
    except sqlite3.Error:
        if db is not None:
            db.close()
        db = None
    markers = folder / 'episodes'
    local_markers = (markers if db is not None and markers.is_dir()
                     and markers.resolve() == markers and _on_local_ntfs(markers) else None)
    catalog = EpisodeCatalog(db, local_markers=local_markers, read_only=read_only)
    try:
        yield catalog
        catalog.publish()
    finally:
        if db is not None:
            db.close()
