"""Disposable sample-domain Silero results for offline STT."""
from array import array
from contextlib import ExitStack, closing, contextmanager
from functools import cached_property
from hashlib import sha256
import json
import sqlite3
import sys

from .stt_cache_limits import cache_page_limit, evict_oldest, write_with_pressure
from .stt_vad import validate_reviews


_CACHE_BYTES = 64 * 1024**2
_MAX_PENDING_SOURCES = 8
_MAX_PENDING_SCORE_BYTES = 1024**2
_CACHE_COLUMNS = {'scores_v1': 'scores', 'spans_v1': 'payload', 'validated_stt_v1': 'proof'}
_CACHE_PRIORITY = tuple(_CACHE_COLUMNS)


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


@contextmanager
def vad_cache_session(path, *, pair_scores=False):
    with ExitStack() as stack:
        reader = writer = None
        initialized = set()
        pending = {}

        def lookup(table, column, source, key):
            nonlocal reader
            source = str(source)
            if table == 'scores_v1' and source in pending:
                _, stored_key, payload, checksum = pending[source]
                return (payload, checksum) if key == stored_key else None
            if reader is None:
                if path.is_symlink() or not path.is_file():
                    return None
                reader = stack.enter_context(closing(sqlite3.connect(
                    path.as_uri()+'?mode=ro', uri=True, timeout=.1,
                )))
            with closing(reader.execute(
                f'SELECT {column}, checksum FROM {table} WHERE source=? AND key=?', (source, key)
            )) as cursor:
                return cursor.fetchone()

        def persist(rows):
            nonlocal writer
            if path.is_symlink():
                return
            rows = tuple((table, column, row) for table, column, row in rows if len(row[2]) <= _CACHE_BYTES // 4)
            if not rows:
                return
            try:
                if writer is None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with ExitStack() as opening:
                        db = opening.enter_context(closing(sqlite3.connect(path, timeout=.1)))
                        if not cache_page_limit(db, _CACHE_BYTES):
                            return
                        stack.enter_context(opening.pop_all())
                        writer = db
                columns = dict((table, column) for table, column, _ in rows)
                with writer:
                    for table, column in columns.items():
                        if table not in initialized:
                            writer.execute(f'CREATE TABLE IF NOT EXISTS {table} (source TEXT PRIMARY KEY, '
                                           f'key BLOB, {column} BLOB, checksum BLOB)')
                initialized.update(columns)

                def save():
                    for table, column, row in rows:
                        writer.execute(f'INSERT OR REPLACE INTO {table} SELECT ?, ?, ?, ? '
                                       f'WHERE NOT EXISTS (SELECT 1 FROM {table} WHERE '
                                       f'source=? AND key=? AND {column}=? AND checksum=?)', (*row, *row))

                def evict():
                    available = {name for name, in writer.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'")}
                    highest = max(_CACHE_PRIORITY.index(table) for table in columns)
                    page_size, = writer.execute('PRAGMA page_size').fetchone()
                    needed = page_size + sum(len(row[0].encode('utf-8')) + len(row[2]) + 256
                                             for _, _, row in rows)
                    for table in _CACHE_PRIORITY[:highest+1]:
                        if table in available:
                            # Evict only classes that are no more expensive to
                            # recompute than the data being admitted.
                            payload = _CACHE_COLUMNS[table]
                            needed = evict_oldest(writer, table, f'length({payload}) + 256', needed)
                            if needed <= 0:
                                break

                write_with_pressure(writer, save, evict)
            except (OSError, sqlite3.Error):
                pass  # Cache writes cannot invalidate a completed transcription.

        def flush_scores():
            if pending:
                persist(('scores_v1', 'scores', row) for row in pending.values())
                pending.clear()

        def cache_row(source, key, payload):
            return str(source), key, payload, sha256(key + payload).digest()

        def write_many(table, column, items):
            persist((table, column, cache_row(source, key, payload)) for source, key, payload in items)

        def write(table, column, source, key, payload):
            source = str(source)
            row = cache_row(source, key, payload)
            if pair_scores and table == 'scores_v1' and len(payload) <= _MAX_PENDING_SCORE_BYTES:
                pending.pop(source, None)
                if (len(pending) >= _MAX_PENDING_SOURCES
                        or sum(len(item[2]) for item in pending.values()) + len(payload) > _MAX_PENDING_SCORE_BYTES):
                    flush_scores()
                pending[source] = row
                return
            rows = []
            if pair_scores and table in ('spans_v1', 'scores_v1'):
                candidate = pending.pop(source, None)
                if table == 'spans_v1' and candidate is not None:
                    rows.append(('scores_v1', 'scores', candidate))
            rows.append((table, column, row))
            persist(rows)

        try:
            yield lookup, write, write_many
        finally:
            flush_scores()


class VadSpanCache:
    def __init__(self, database, recipe, sample_count, *, confirmation, lookup, write):
        self.legacy_folder = database.parent / 'vad-spans-v1'
        self.recipe = recipe
        self.sample_count = sample_count
        self.confirmation = confirmation
        self.lookup = lookup
        self.write = write

    @cached_property
    def recipe_key(self):
        recipe = self.recipe()
        return sha256(_encoded(recipe)).hexdigest() if recipe is not None else None

    def _key(self, source, checksum):
        return sha256(_encoded((str(source), self.recipe_key, checksum))).digest()

    def _read(self, source, key):
        try:
            row = self.lookup('spans_v1', 'payload', source, key)
            if row is not None and sha256(key + row[0]).digest() == row[1]:
                return json.loads(row[0])
        except (OSError, sqlite3.Error, ValueError, TypeError):
            pass
        return None

    def _legacy(self, source, checksum):
        path = self.legacy_folder / (sha256(str(source).encode()).hexdigest() + '.json')
        if self.legacy_folder.is_symlink() or path.is_symlink():
            return None
        try:
            record = json.loads(path.read_bytes())
            payload = record['payload']
            if (isinstance(payload, dict) and record['sha256'] == sha256(_encoded(payload)).hexdigest()
                and payload.get('recipe') == self.recipe_key and payload.get('audio_sha256') == checksum):
                return payload
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return None

    def _validated(self, payload, expected_size):
        if not isinstance(payload, dict):
            return None
        size = payload.get('size')
        spans = payload.get('spans')
        if type(size) is not int or size < 0 or (expected_size is not None and size != expected_size):
            return None
        if not isinstance(spans, list) or any(
            not isinstance(pair, list) or len(pair) != 2
            or any(type(x) is not int for x in pair) or not 0 <= pair[0] < pair[1] <= size
            for pair in spans
        ) or any(a[1] >= b[0] for a, b in zip(spans, spans[1:])):
            return None
        try:
            reviews = validate_reviews(payload.get('reviews'), size, enabled=self.confirmation)
        except (ValueError, TypeError):
            return None
        return size, [tuple(pair) for pair in spans], reviews

    def load(self, source, checksum, expected_size=None):
        if self.recipe_key is None:
            return None
        key = self._key(source, checksum)
        result = self._validated(self._read(source, key), expected_size)
        legacy = result is None
        if legacy:
            result = self._validated(self._legacy(source, checksum), expected_size)
        if result is None or self.sample_count(source) != result[0]:
            return None
        if legacy:
            self._store(source, key, *result)
        return result

    def store(self, source, checksum, size, spans, reviews):
        if self.recipe_key is not None and self.sample_count(source) == size:
            self._store(source, self._key(source, checksum), size, spans, reviews)

    def _store(self, source, key, size, spans, reviews):
        try:
            payload = json.dumps(dict(size=size, spans=spans, reviews=reviews),
                                 separators=(',', ':'), allow_nan=False).encode()
        except (ValueError, TypeError):
            return
        self.write('spans_v1', 'payload', source, key, payload)


class VadScoreCache:
    """One set of binary64 scores per source, independent of VAD thresholds."""
    def __init__(self, recipe, *, lookup, write):
        self.recipe = recipe
        self.lookup = lookup
        self.write = write

    @cached_property
    def recipe_key(self):
        recipe = self.recipe()
        if recipe is None:
            return None
        return sha256(_encoded({key: value for key, value in recipe.items() if key != 'config'})).digest()

    def key(self, source_recipe):
        if source_recipe is None or self.recipe_key is None:
            return None
        return sha256(b'silero-frame-scores-v1' + self.recipe_key + _encoded(source_recipe)).digest()

    def load(self, source, key, size):
        if key is None:
            return None
        try:
            row = self.lookup('scores_v1', 'scores', source, key)
            if row is None:
                return None
            payload, checksum = row
            if (len(payload) != ((size+511)//512)*8
                or sha256(key + payload).digest() != checksum):
                return None
            values = array('d')
            values.frombytes(payload)
            if sys.byteorder != 'little':
                values.byteswap()
            return values if all(0. <= value <= 1. for value in values) else None
        except (sqlite3.Error, OSError, ValueError, TypeError):
            return None

    def store(self, source, key, size, values):
        if (key is None or values is None or len(values) != (size+511)//512
            or not all(0. <= value <= 1. for value in values)):
            return
        if sys.byteorder != 'little':
            values = array('d', values)
            values.byteswap()
        self.write('scores_v1', 'scores', source, key, values.tobytes())
