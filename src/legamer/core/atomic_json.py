"""Atomic writes for UTF-8 JSON documents."""
import json
import os
from uuid import uuid4


def write_json_atomic(path, value, *, indent=None):
    """Sync a new sibling file before replacing the destination."""
    temp = path.with_name(f'.{path.name}-{uuid4().hex}.tmp')
    stream = temp.open('x', encoding='utf8')
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=indent, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
