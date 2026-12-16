"""Opt-in local SQLite storage of validated teacher answers."""
from contextlib import closing, contextmanager, ExitStack
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, build_opener

from ..llm_client import _NoRedirect


_RESPONSE_WRITE_BATCH = 16
_RESPONSE_WRITE_BYTES = 256 * 1024
DEFAULT_RESPONSE_CACHE_BYTES = 512 * 1024**2


class ResponseCacheBlocked(RuntimeError):
    """An explicit cache ceiling prevents making another uncached request."""


def deployment_revision(url, revision, revision_path, *, api_key=None):
    """Pin a run to an explicit same-origin deployment revision, if supported."""
    if revision_path is None:
        return revision
    path = urlsplit(revision_path)
    if (not path.path.startswith('/') or revision_path.startswith('//') or path.scheme
            or path.netloc or path.query or path.fragment or '\\' in revision_path
            or any(ord(char) <= 32 for char in revision_path)):
        raise ValueError('revision path must be an absolute path on the configured model server')
    origin = urlsplit(url)
    endpoint = urlunsplit((origin.scheme, origin.netloc, path.path, '', ''))
    headers = {'Accept': 'application/json'}
    if api_key:
        headers['Authorization'] = 'Bearer ' + str(api_key)
    try:
        opener = build_opener(_NoRedirect())
        with opener.open(Request(endpoint, headers=headers), timeout=5) as response:
            raw = response.read(16 * 1024 + 1)
        if len(raw) > 16 * 1024:
            raise ValueError
        value = json.loads(raw)['revision']
        if not isinstance(value, str) or not value.strip() or len(value) > 512:
            raise ValueError
    except (OSError, ValueError, TypeError, KeyError):
        raise ValueError('could not verify deployed model revision; check the revision endpoint') from None
    return [revision, value.strip()]


class DeploymentRevisionChanged(RuntimeError):
    """A configured deployment changed or could no longer be verified."""


def verify_deployment_revision(url, pinned, revision_path, *, api_key=None):
    if revision_path is None:
        return
    try:
        current = deployment_revision(url, pinned[0], revision_path, api_key=api_key)
    except ValueError as exc:
        raise DeploymentRevisionChanged('could not recheck model deployment revision') from exc
    if current != pinned:
        raise DeploymentRevisionChanged('model deployment revision changed during the request')


class TeacherResponseCache:
    def __init__(self, path, revision, *, namespace='lumine-response-v1', max_bytes=None):
        self.path = Path(path).absolute()
        self.revision = revision
        self.namespace = namespace
        if max_bytes is None:
            max_bytes = DEFAULT_RESPONSE_CACHE_BYTES
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError('response cache budget must be positive')
        self.max_bytes = max_bytes
        self._start_bytes = self._file_bytes()
        self.skipped_writes = 0
        self.blocked = False

    def _file_bytes(self):
        try:
            return self.path.stat().st_size if not self.path.is_symlink() and self.path.is_file() else 0
        except OSError:
            return None

    def storage_report(self):
        current = self._file_bytes()
        start = self._start_bytes
        return dict(bytes=current, growth_bytes=current-start if current is not None and start is not None else None,
                    limit_bytes=self.max_bytes, skipped_writes=self.skipped_writes, blocked=self.blocked)

    def _has_headroom(self, reserve_bytes):
        try:
            if not self.blocked and not self.path.is_symlink():
                if self.path.exists():
                    with closing(sqlite3.connect(self.path.as_uri()+'?mode=ro', uri=True, timeout=.1)) as db:
                        page_size, = db.execute('PRAGMA page_size').fetchone()
                        page_count, = db.execute('PRAGMA page_count').fetchone()
                        free_count, = db.execute('PRAGMA freelist_count').fetchone()
                    headroom = self.max_bytes // page_size * page_size - (page_count-free_count)*page_size
                    return page_count*page_size <= self.max_bytes and headroom >= reserve_bytes
                return self.max_bytes >= reserve_bytes + 64 * 1024
        except (OSError, sqlite3.Error):
            pass
        return False

    def require_headroom(self, reserve_bytes):
        """Check the capped DB only after a cache miss and before provider I/O."""
        if self._has_headroom(reserve_bytes):
            return
        self.blocked = True
        raise ResponseCacheBlocked('response cache has insufficient writable capacity')

    def key(self, url, model, messages, *, temperature, max_tokens):
        return self.request_key(url, model, temperature, max_tokens, messages)

    def request_key(self, *fields):
        request = (self.namespace, self.revision, *fields)
        return sha256(json.dumps(request, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

    @contextmanager
    def read_session(self):
        with ExitStack() as stack:
            db = None

            def lookup(key):
                nonlocal db
                try:
                    if db is None:
                        if self.path.is_symlink() or not self.path.is_file():
                            return None
                        db = stack.enter_context(closing(sqlite3.connect(
                            self.path.as_uri()+'?mode=ro', uri=True, timeout=.1,
                        )))
                    # Release the SELECT cursor before a caller writes a new answer.
                    with closing(db.execute('SELECT payload FROM responses_v1 WHERE key=?', (key,))) as rows:
                        row = rows.fetchone()
                    value = json.loads(row[0]) if row else None
                    return value if isinstance(value, dict) else None
                except (OSError, sqlite3.Error, ValueError, TypeError):
                    return None

            yield lookup

    def read(self, key):
        with self.read_session() as lookup:
            return lookup(key)

    def legacy_promotion_session(self):
        # Aliases of durable legacy responses can wait for a batch commit.
        return self._buffered_session(self._write_many, byte_limit=_RESPONSE_WRITE_BYTES)

    @contextmanager
    def buffered_session(self, *, reserve_bytes=0):
        with self._write_rows_session() as write_rows:
            with self._buffered_session(write_rows, byte_limit=_RESPONSE_WRITE_BYTES,
                                        reserve_bytes=reserve_bytes) as session:
                yield session

    @contextmanager
    def _buffered_session(self, write_rows, *, byte_limit, reserve_bytes=0):
        pending = {}
        pending_bytes = 0

        def flush():
            nonlocal pending_bytes
            if pending:
                write_rows((key, payload) for key, (_, payload, _) in pending.items())
                pending.clear()
                pending_bytes = 0

        def store(key, answer):
            nonlocal pending_bytes
            if self.path.is_symlink():
                return
            payload = self._payload(answer)
            size = len(payload.encode('utf-8'))
            previous = pending.pop(key, None)
            if previous is not None:
                pending_bytes -= previous[2]
            if pending_bytes + size > byte_limit:
                flush()
                if size > byte_limit:
                    write_rows(((key, payload),))
                    return
            pending[key] = (answer, payload, size)
            pending_bytes += size
            if len(pending) >= _RESPONSE_WRITE_BATCH:
                flush()

        with self.read_session() as read:
            def lookup(key):
                return pending[key][0] if key in pending else read(key)

            def reserve():
                if pending:
                    if self._has_headroom(reserve_bytes * (len(pending) + 1)):
                        return
                    flush()  # Try with actual SQLite usage before pausing requests.
                self.require_headroom(reserve_bytes)

            try:
                yield (lookup, store, reserve) if reserve_bytes else (lookup, store)
            finally:
                flush()

    def write(self, key, answer):
        if not self.path.is_symlink():
            self._write_many(((key, self._payload(answer)),))

    @contextmanager
    def write_session(self):
        with self._write_rows_session() as write_rows:
            def store(key, answer):
                if not self.path.is_symlink():
                    write_rows(((key, self._payload(answer)),))

            yield store

    @staticmethod
    def _payload(answer):
        return json.dumps(answer, ensure_ascii=False, allow_nan=False, separators=(',', ':'))

    def _write_many(self, rows):
        with self._write_rows_session() as write_rows:
            write_rows(rows)

    @contextmanager
    def _write_rows_session(self):
        with ExitStack() as stack:
            db = None

            def write_rows(rows):
                nonlocal db
                rows = tuple(rows)
                if not rows:
                    return
                if self.path.is_symlink():
                    return
                try:
                    if db is None:
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                        with ExitStack() as opening:
                            candidate = opening.enter_context(closing(sqlite3.connect(self.path, timeout=.1)))
                            page_size, = candidate.execute('PRAGMA page_size').fetchone()
                            page_limit = self.max_bytes // page_size
                            if candidate.execute(f'PRAGMA max_page_count={page_limit}').fetchone()[0] > page_limit:
                                raise ResponseCacheBlocked('response cache exceeds its configured limit')
                            candidate.execute('CREATE TABLE IF NOT EXISTS responses_v1 '
                                              '(key TEXT PRIMARY KEY, payload TEXT NOT NULL)')
                            stack.enter_context(opening.pop_all())
                            db = candidate
                    with db:
                        db.executemany('INSERT INTO responses_v1 VALUES (?, ?) ON CONFLICT(key) '
                                       'DO UPDATE SET payload=excluded.payload '
                                       'WHERE responses_v1.payload IS NOT excluded.payload', rows)
                except (OSError, sqlite3.Error, ResponseCacheBlocked):
                    self.skipped_writes += len(rows)
                    self.blocked = True

            yield write_rows
