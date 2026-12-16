"""Bounded, checksum-verified Rust acceleration for cold raw-event indexes."""
import ctypes as C
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path

import pyarrow as pa

from ..core.schema import RAW_INPUT_EVENT_KINDS
from .raw_event_index import _SCHEMA

# Limit the FFI message and temporary JSON, not the size of the finished Arrow table.
_BLOCK_BYTES = 1024 * 1024
_DLL = Path(__file__).resolve().parents[1] / 'exec/_native/legamer_events.dll'


@lru_cache(maxsize=1)
def _library():
    if not _DLL.is_file():
        return None
    try:
        lib = C.CDLL(str(_DLL))
        lib.legamer_events_version.argtypes = []
        lib.legamer_events_version.restype = C.c_uint32
        if lib.legamer_events_version() != 1:
            return None
        lib.batch_events.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
        lib.batch_events.restype = C.c_void_p
        lib.free_bytes.argtypes = [C.c_void_p, C.c_size_t]
        lib.free_bytes.restype = None
        return lib
    except (OSError, AttributeError):
        return None


@lru_cache(maxsize=1)
def native_event_recipe():
    if _library() is None:
        return ''
    # Bind a native-produced receipt to the exact deployed code as well as Python's schema.
    from .recorder import digest
    return digest(_DLL), getsource(_decode_batch)


def _decode_batch(library, data):
    length = C.c_size_t()
    pointer = library.batch_events(data, len(data), C.byref(length))
    if not pointer:
        return None
    try:
        columns = json.loads(C.string_at(pointer, length.value))
        if any(kind not in RAW_INPUT_EVENT_KINDS for kind in columns['kind']):
            return None
        columns['value_json'] = [json.dumps(value, separators=(',', ':')) for value in columns['value_json']]
        return pa.Table.from_pydict(columns, schema=_SCHEMA)
    except (ValueError, pa.ArrowException):
        return None
    finally:
        library.free_bytes(pointer, length.value)


def native_event_table(path, expected):
    """Return a verified index or let the existing parser handle legacy records."""
    library = _library()
    if library is None:
        return None
    checksum = sha256()
    batches = []
    pending = b''
    supported = True
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(_BLOCK_BYTES), b''):
            checksum.update(block)
            if not supported:
                continue
            data = pending + block
            end = data.rfind(b'\n') + 1
            pending = data[end:]
            if len(pending) >= _BLOCK_BYTES:
                supported = False
            elif end:
                table = _decode_batch(library, data[:end])
                if table is None:
                    supported = False
                else:
                    batches.append(table)
            if not supported:
                batches.clear()
                pending = b''
    if checksum.hexdigest() != expected:
        raise ValueError('asset checksum/path mismatch')
    if not supported:
        return None
    if pending:
        table = _decode_batch(library, pending)
        if table is None:
            return None
        batches.append(table)
    return pa.concat_tables(batches) if batches else pa.Table.from_batches([], schema=_SCHEMA)
