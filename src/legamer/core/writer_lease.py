"""Kernel-managed writer lease for recording and staging."""
import errno
import os
from pathlib import Path

_POSIX_MARKER = b'legamer-flock-v1\n'


def _open_posix(path):
    import fcntl

    flags = os.O_RDWR | os.O_NOFOLLOW
    try:
        fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
        created = True
    except FileExistsError:
        fd = os.open(path, flags)
        created = False
    try:
        if not created and os.read(fd, len(_POSIX_MARKER) + 1) != _POSIX_MARKER:
            raise FileExistsError(errno.EEXIST, 'legacy or initializing writer lock', str(path))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EAGAIN, errno.EACCES):
                raise
            raise FileExistsError(errno.EEXIST, 'dataset already has a writer lock', str(path)) from error
        if created:
            if os.write(fd, _POSIX_MARKER) != len(_POSIX_MARKER):
                raise OSError('incomplete writer lock marker')
        return fd
    except BaseException:
        os.close(fd)
        raise


def open_writer_lease(path):
    path = Path(path)
    if os.name != 'nt':
        return _open_posix(path)
    if path.is_symlink():
        raise FileExistsError(errno.EEXIST, 'linked writer lock', str(path))

    return _open_windows(path, 4)


def _open_windows(path, disposition):
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    generic_write = 0x40000000
    delete_on_close = 0x04000000
    open_reparse_point = 0x00200000
    # Zero sharing also excludes a live legacy writer. An abandoned pathname
    # can be opened exclusively and then removed by the kernel at last close.
    handle = create(str(path), generic_write, 0, None, disposition,
                    delete_on_close | open_reparse_point, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error == 5:  # Access denied also covers a lease pending kernel deletion.
            raise FileExistsError(17, 'writer lease unavailable: access denied or deletion pending', str(path))
        if error in (32, 80, 183):  # Sharing violation or existing lock
            raise FileExistsError(17, 'dataset already has a writer lock', str(path))
        raise ctypes.WinError(error)
    try:
        return msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle(handle)
        raise


def close_writer_lease(path, fd):
    # A POSIX lock must keep the same inode for every contender.
    os.close(fd)
