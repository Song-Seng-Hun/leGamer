"""Small per-user receipts for successful static FFmpeg probes on Windows."""

from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import sys

from ..core.atomic_json import write_json_atomic
from ..tools.stt_model_hash import _on_local_ntfs
from .staging_asset_cache import archive_stamp

_MODES = {('-fps_mode', 'passthrough'), ('-vsync', '0')}


def _checksum(row):
    return sha256(json.dumps(row, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class FFmpegProbeReceipt:
    """One bounded entry: a different executable may replace it harmlessly."""

    def __init__(self, executable):
        self.path = None
        self.key = None
        self.mode = None
        self.hit = False
        self.executable = executable
        base = os.environ.get('LOCALAPPDATA')
        if os.name != 'nt' or not base or executable.suffix.lower() != '.exe':
            return
        try:
            path = Path(base).resolve() / 'legamer' / 'ffmpeg-probes-v1.json'
            if (path.parent.is_symlink() or path.is_symlink() or executable.stat().st_size < 1024**2
                    or not _on_local_ntfs(executable)):
                return
            stamp = archive_stamp(executable)
            if stamp is None:
                return
            self.path = path
            self.key = [str(executable), stamp, list(sys.getwindowsversion().platform_version)]
            if not path.is_file() or path.stat().st_size > 4096:
                return
            row = json.loads(path.read_bytes())
            if (not isinstance(row, dict) or row.get('checksum') != _checksum(row.get('data'))):
                return
            data = row['data']
            if not isinstance(data, dict) or data.get('key') != self.key:
                return
            mode = data.get('mode')
            if mode is not None:
                if not isinstance(mode, list) or not all(isinstance(part, str) for part in mode):
                    return
                mode = tuple(mode)
                if mode not in _MODES:
                    return
            self.mode = mode
            self.hit = True
        except (OSError, ValueError):
            pass  # Cache availability does not determine executable availability.

    def remember_encoder(self, version_output):
        if self.path is None:
            return
        prefix = b'configuration: '
        config = next((line[len(prefix):] for line in version_output.splitlines() if line.startswith(prefix)), b'')
        flags = config.split()
        if b'--enable-static' not in flags or b'--enable-shared' in flags:
            return
        # A launcher can forward the version output. Require the same build
        # configuration to be present inside the executable that was probed.
        try:
            with self.executable.open('rb') as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as binary:
                if binary.find(config + b'\0') < 0:
                    return
        except (OSError, ValueError):
            return
        self._write(None)

    def remember_mode(self, mode):
        if self.hit:
            self._write(mode)

    def _write(self, mode):
        if archive_stamp(self.executable) != self.key[1]:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = dict(key=self.key, mode=mode)
            write_json_atomic(self.path, dict(data=data, checksum=_checksum(data)))
        except (OSError, ValueError):
            pass
