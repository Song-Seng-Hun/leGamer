"""Bounded local storage for verified video RGB blocks."""
from contextlib import ExitStack, closing, contextmanager, nullcontext
from itertools import groupby, islice
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sqlite3

import numpy as np
import pyarrow as pa


DEFAULT_FRAME_DISK_BYTES = 512 * 1024**2
FRAME_BLOCK_SIZE = 4
_APPLICATION_ID = 0x4C474652  # LGFR


@lru_cache(maxsize=1)
def _resize_recipe():
    from PIL import __version__
    from ..core import frame_stack, vision_geometry

    identity = sha256(repr((__version__, np.__version__)).encode())
    for module in (frame_stack, vision_geometry):
        identity.update(sha256(Path(module.__file__).read_bytes()).digest())
    return identity.digest()


def _used_pages(db, page_size, page_limit):
    has_usage = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rgb_usage_v1'"
    ).fetchone() is not None
    if has_usage:
        recorded = db.execute(
            'SELECT used_pages FROM rgb_usage_v1 WHERE singleton=1 AND page_size=?', (page_size,)
        ).fetchone()
        if recorded is not None:
            return recorded[0]

    used, = db.execute(
        'SELECT COALESCE(SUM((length(payload) + ?)/? + 1), 0) FROM rgb_blocks',
        (page_size-1, page_size),
    ).fetchone()
    if not has_usage:
        # A full legacy database may have no page for the new table. Keep
        # its original capacity path until a write can install the counter.
        if (db.execute('PRAGMA page_count').fetchone()[0] >= page_limit
            and not db.execute('PRAGMA freelist_count').fetchone()[0]):
            return used
        db.execute('CREATE TABLE rgb_usage_v1 (singleton INTEGER PRIMARY KEY CHECK(singleton=1), '
                   'page_size INTEGER NOT NULL, used_pages INTEGER NOT NULL) WITHOUT ROWID')
        new_cost = '((length(NEW.payload) + page_size - 1)/page_size + 1)'
        old_cost = '((length(OLD.payload) + page_size - 1)/page_size + 1)'
        # Track writes through older cache clients as well as payload repair.
        for name, event, delta in (
            ('insert', 'INSERT', '+' + new_cost),
            ('delete', 'DELETE', '-' + old_cost),
            ('update', 'UPDATE OF payload', '+' + new_cost + '-' + old_cost),
        ):
            db.execute(f'CREATE TRIGGER rgb_usage_v1_{name} AFTER {event} ON rgb_blocks '
                       f'BEGIN UPDATE rgb_usage_v1 SET used_pages=used_pages{delta} WHERE singleton=1; END')
    db.execute('INSERT OR REPLACE INTO rgb_usage_v1 VALUES (1, ?, ?)', (page_size, used))
    return used


class DecodedFrameDiskCache:
    def __init__(self, path, budget=DEFAULT_FRAME_DISK_BYTES, *, read_only=False):
        if type(budget) is not int or budget < 64 * 1024:
            raise ValueError('decoded frame disk cache requires at least 64 KiB')
        self.path = Path(path).absolute()
        self.budget = budget
        self.read_only = read_only
        self.codec = pa.Codec('zstd', compression_level=1)
        if self.path.resolve() != self.path or self.path.drive.startswith('\\\\'):
            raise ValueError('decoded frame disk cache requires an unlinked local path')
        if not read_only and self.path.is_file() and self.path.stat().st_size > budget:
            # Previously verified entries are still usable. Stop publishing
            # until an operator selects a smaller database or raises the budget.
            self.read_only = True

    @staticmethod
    def _key(replay, start):
        eid = replay.episode_id
        assets = replay._asset_checksums
        return sha256(
            b'indexed-rgb-zstd-block-v1'
            + bytes.fromhex(assets[f'videos/screen/{eid}.mp4'])
            + bytes.fromhex(assets[f'frames/screen/{eid}.parquet'])
            + int(start).to_bytes(8, 'little')
        ).digest()

    @contextmanager
    def read_session(self):
        with ExitStack() as stack:
            db = None

            def lookup(key):
                nonlocal db
                # Defer opening until a memory miss needs it. A cold chunk can
                # create the cache before a later block asks for a reader.
                if db is None:
                    if not self.path.is_file() or self.path.is_symlink():
                        return None
                    try:
                        with ExitStack() as opening:
                            connection = opening.enter_context(closing(sqlite3.connect(
                                self.path.as_uri()+'?mode=ro', uri=True, timeout=.1,
                            )))
                            with closing(connection.execute('PRAGMA application_id')) as cursor:
                                if cursor.fetchone()[0] != _APPLICATION_ID:
                                    return None
                            stack.enter_context(opening.pop_all())
                            db = connection
                    except (OSError, sqlite3.Error):
                        return None
                try:
                    with closing(db.execute('SELECT payload FROM rgb_blocks WHERE key=?', (key,))) as cursor:
                        row = cursor.fetchone()
                    return None if row is None else row[0]
                except (OSError, sqlite3.Error):
                    return None

            yield lookup

    def _read(self, key):
        with self.read_session() as lookup:
            return lookup(key)

    @classmethod
    def sequence_key(cls, replay):
        # A complete sequential decode is specific to the verified assets and decoder.
        decoder = Path(replay.ffmpeg).resolve()
        stat = decoder.stat()
        digest = sha256(b'verified-frame-sequence-v1' + cls._key(replay, 0))
        digest.update(repr((len(replay.frames), str(decoder), stat.st_ino, stat.st_size,
                            stat.st_mtime_ns, stat.st_ctime_ns)).encode())
        return digest.digest()

    def sequence_verified(self, key, *, lookup=None):
        return (self._read if lookup is None else lookup)(key) == b'verified'

    def mark_sequence_verified(self, key, *, enqueue=None):
        (self._write if enqueue is None else enqueue)(key, b'verified')

    def read(self, replay, start, stop, *, lookup=None):
        payload = (self._read if lookup is None else lookup)(self._key(replay, start))
        if not isinstance(payload, bytes):
            return None
        try:
            height, width = (int(replay.frames[0].get(name, 256)) for name in ('frame_height', 'frame_width'))
            size = (stop-start) * height * width * 3
            data = self.codec.decompress(payload, size)
            images = np.frombuffer(data, dtype=np.uint8).reshape(stop-start, height, width, 3).transpose(0, 3, 1, 2)
            for i, image in enumerate(images, start):
                replay._check_image(image, replay.frames[i])
            return [image.copy() for image in images]
        except (OSError, sqlite3.Error, pa.ArrowException, ValueError):
            return None

    def iter_indexed_images(self, replay, first, stop, *, lookup=None):
        """Stream verified ranges, coalescing adjacent missing blocks into one seek."""
        def end_of(start):
            return min(start + FRAME_BLOCK_SIZE, len(replay.frames))

        starts = range(first // FRAME_BLOCK_SIZE * FRAME_BLOCK_SIZE, stop, FRAME_BLOCK_SIZE)
        with (self.buffered_writes() as enqueue,
              (self.read_session() if lookup is None else nullcontext(lookup)) as lookup):
            blocks = ((start, self.read(replay, start, end_of(start), lookup=lookup)) for start in starts)
            for hit, group in groupby(blocks, key=lambda block: block[1] is not None):
                if hit:
                    for start, images in group:
                        yield from images[max(0, first - start):stop - start]
                    continue
                start, _ = next(group)
                last = start
                for last, _ in group:
                    pass
                with closing(replay.iter_indexed_images(start, end_of(last))) as stream:
                    for block_start in range(start, last + 1, FRAME_BLOCK_SIZE):
                        images = list(islice(stream, end_of(block_start) - block_start))
                        if block_start == last:
                            next(stream, None)  # Finish the verified decode before caching the final block.
                        self.write(replay, block_start, images, enqueue=enqueue)
                        yield from images[max(0, first - block_start):stop - block_start]


    @classmethod
    def resized_key(cls, replay, index, size, *, sequence=b''):
        return sha256(b'training-resized-rgb-v1' + cls._key(replay, index)
                      + _resize_recipe() + repr(size).encode() + sequence).digest()

    def read_resized(self, key, size, *, lookup):
        payload = lookup(key)
        if not isinstance(payload, bytes) or len(payload) <= 32:
            return None
        checksum, packed = payload[:32], memoryview(payload)[32:]
        expected = sha256(key)
        expected.update(packed)
        if expected.digest() != checksum:
            return None
        try:
            data = self.codec.decompress(packed, 3 * size[0] * size[1])
            return np.frombuffer(data, dtype=np.uint8).reshape(3, *size)
        except (pa.ArrowException, ValueError):
            return None

    def write_resized(self, key, image, *, enqueue):
        if self.read_only:
            return
        packed = self.codec.compress(image.tobytes())
        checksum = sha256(key)
        checksum.update(packed)
        enqueue(key, checksum.digest() + packed.to_pybytes())

    @contextmanager
    def buffered_writes(self):
        pending = []
        queued_bytes = 0

        def enqueue(key, payload):
            nonlocal queued_bytes
            if pending and queued_bytes + len(payload) > 8 * 1024**2:
                self._write_many(pending)
                pending.clear()
                queued_bytes = 0
            pending.append((key, payload))
            queued_bytes += len(payload)
            if len(pending) == 4 or queued_bytes >= 8 * 1024**2:
                self._write_many(pending)
                pending.clear()
                queued_bytes = 0

        try:
            yield enqueue
        finally:
            if pending:
                self._write_many(pending)

    def write(self, replay, start, images, *, enqueue=None):
        if self.read_only or self.path.is_symlink():
            return
        # HWC layout matches the committed frame hashes and avoids a hash copy on a hit.
        rgb = np.empty((len(images), *images[0].shape[1:], 3), dtype=np.uint8)
        for target, image in zip(rgb, images, strict=True):
            target[:] = image.transpose(1, 2, 0)
        payload = self.codec.compress(memoryview(rgb).cast('B'))
        (self._write if enqueue is None else enqueue)(self._key(replay, start), payload)

    def _write(self, key, payload):
        self._write_many(((key, payload),))

    def _write_many(self, rows):
        if self.read_only:
            return
        rows = [(key, payload) for key, payload in rows if len(payload) <= self.budget * 9 // 10]
        if not rows or self.path.is_symlink():
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=.1)) as db, db:
                page_size, = db.execute('PRAGMA page_size').fetchone()
                page_limit = self.budget // page_size
                if db.execute(f'PRAGMA max_page_count={page_limit}').fetchone()[0] > page_limit:
                    return
                db.execute('BEGIN IMMEDIATE')
                application, = db.execute('PRAGMA application_id').fetchone()
                if application == 0 and db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone() is None:
                    db.execute(f'PRAGMA application_id={_APPLICATION_ID}')
                    db.execute('CREATE TABLE IF NOT EXISTS rgb_blocks (key BLOB UNIQUE, payload BLOB NOT NULL)')
                elif application != _APPLICATION_ID:
                    return
                for key, payload in rows:
                    if db.execute('SELECT 1 FROM rgb_blocks WHERE key=? AND payload=?',
                                  (key, memoryview(payload))).fetchone() is not None:
                        continue
                    db.execute('DELETE FROM rgb_blocks WHERE key=?', (key,))
                    # Reserve table/index pages and round blocks up to whole SQLite pages.
                    used = _used_pages(db, page_size, page_limit)
                    block_pages = (len(payload)+page_size-1)//page_size + 1
                    remaining = page_limit - 4 - block_pages
                    if remaining < 0:
                        continue
                    if used > remaining:
                        for rowid, pages in db.execute(
                            'SELECT rowid, (length(payload) + ?)/? + 1 FROM rgb_blocks ORDER BY rowid',
                            (page_size-1, page_size),
                        ):
                            used -= pages
                            if used <= remaining:
                                db.execute('DELETE FROM rgb_blocks WHERE rowid<=?', (rowid,))
                                break
                    db.execute('INSERT INTO rgb_blocks(key, payload) VALUES (?, ?)', (key, memoryview(payload)))
        except sqlite3.Error as error:
            # A full cache can roll back a whole transaction. Retain the
            # original per-block recovery when only some of the rows fit.
            if len(rows) > 1 and (
                getattr(error, 'sqlite_errorname', None) == 'SQLITE_FULL'
                or str(error) == 'database or disk is full'
            ):
                for key, payload in rows:
                    self._write(key, payload)
        except OSError:
            pass  # The already verified decoder result remains usable.
