"""Ephemeral lock for individual audio jobs."""
import os

from ..core.writer_lease import _open_windows


def open_writer_lease(path):
    if os.name == 'nt':
        return _open_windows(path, 1)  # CREATE_NEW
    return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)


def close_writer_lease(path, fd):
    try:
        if os.name != 'nt' and os.path.samestat(path.stat(), os.fstat(fd)):
            path.unlink()
    finally:
        os.close(fd)
