"""Dataset-local memoization for derived aligned-label Arrow tables."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import re
import time

import pyarrow as pa



_DIRECTORY_BYTES = 512 * 1024**2
_DIRECTORY_ENTRIES = 8192
_ENTRY_BYTES = 32 * 1024**2
_RECHECK_BYTES = 16 * 1024**2
_RECHECK_WRITES = 64
_ABANDONED_TEMP_NS = 24 * 60 * 60 * 1_000_000_000


@lru_cache(maxsize=64)
def _write_counter(folder):
    return [0, 0]


def maintain_cache_directory(folder, published, size, *, suffix, byte_limit, file_limit,
                             name_pattern=None, temp_prefix=None):
    """Periodically evict old, disposable files of one format after publishing."""
    counter = _write_counter(folder.absolute())
    writes, written = counter
    if writes and writes < _RECHECK_WRITES and written + size < _RECHECK_BYTES:
        counter[:] = [writes + 1, written + size]
        return
    counter[:] = [1, 0]
    entries = []
    total = 0
    temp_pattern = (re.compile(re.escape(temp_prefix) + r'[a-z0-9_]{8}\.tmp')
                    if temp_prefix is not None and folder.resolve() == folder.absolute() else None)
    cutoff = time.time_ns() - _ABANDONED_TEMP_NS
    with os.scandir(folder) as listing:
        for entry in listing:
            if temp_pattern is not None and temp_pattern.fullmatch(entry.name):
                try:
                    if entry.is_file(follow_symlinks=False):
                        info = entry.stat(follow_symlinks=False)
                        if info.st_mtime_ns < cutoff:
                            os.unlink(entry.path)
                except OSError:
                    pass
                continue
            if (not entry.name.endswith(suffix) or (name_pattern is not None and not name_pattern.fullmatch(entry.name))
                    or not entry.is_file(follow_symlinks=False)):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            total += info.st_size
            entries.append((info.st_mtime_ns, entry.name, info.st_size))
    count = len(entries)
    if count > file_limit or total > byte_limit:
        for stamp, name, length in sorted(entries):
            if count <= file_limit and total <= byte_limit:
                break
            if name == published.name:
                continue
            candidate = folder/name
            try:
                info = candidate.stat(follow_symlinks=False)
                if (info.st_mtime_ns, info.st_size) != (stamp, length):
                    continue
                candidate.unlink()
            except OSError:
                continue
            count -= 1
            total -= length


def load_or_compile(cache_dir, episode_id, key, compile_table=None, *, validate=None):
    """Read a cached table, or compile and publish one if a callback is supplied."""
    cache_dir = Path(cache_dir)
    path = cache_dir / f'{episode_id}.arrow'
    # Treat a linked cache directory or entry as unavailable.
    if cache_dir.is_symlink() or path.is_symlink():
        return compile_table() if compile_table is not None else None
    try:
        with path.open('rb') as stream:
            header = stream.read(64)
            payload = stream.read(_ENTRY_BYTES + 1) if header[:32] == key else None
        if payload is not None and len(payload) <= _ENTRY_BYTES and header[32:] == sha256(payload).digest():
            with pa.ipc.open_file(pa.BufferReader(payload)) as reader:
                table = reader.read_all()
            if validate is None or validate(table):
                return table
    except (OSError, pa.ArrowInvalid):
        pass

    if compile_table is None:
        return None

    table = compile_table()
    if table.nbytes > _ENTRY_BYTES:
        return table

    temporary = None
    try:
        cache_dir.mkdir(exist_ok=True)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
        payload = memoryview(sink.getvalue())
        if len(payload) > _ENTRY_BYTES:
            return table
        with NamedTemporaryFile(dir=cache_dir, prefix='labels-', suffix='.tmp', delete=False) as output:
            temporary = Path(output.name)
            output.write(key)
            output.write(sha256(payload).digest())
            output.write(payload)
        os.replace(temporary, path)
        maintain_cache_directory(cache_dir, path, len(payload) + 64, suffix='.arrow',
                                 byte_limit=_DIRECTORY_BYTES, file_limit=_DIRECTORY_ENTRIES, temp_prefix='labels-')
    except (OSError, pa.ArrowInvalid):
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass  # A cache directory may become unwritable while publishing.
    return table
