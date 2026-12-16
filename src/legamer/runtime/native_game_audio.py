"""Lifecycle for the recorder's per-process WASAPI helper."""
from pathlib import Path
import subprocess
import threading

from ..dataset.video import _NO_WINDOW


PART_BYTES = 8 * 1024 * 1024
FRAME_BYTES = 8
SAMPLE_RATE = 48_000


class NativeGameAudio:
    def __init__(self, pid, folder, *, part_bytes=PART_BYTES, executable=None):
        self.pid = pid
        self.folder = Path(folder)
        self.part_bytes = part_bytes
        self.executable = executable or Path(__file__).with_name('_native') / 'legamer_game_audio.exe'
        self.process = None

    def start(self):
        if not Path(self.executable).is_file():
            raise OSError('game audio helper missing; build with scripts/build_game_audio.py')
        self.folder.mkdir(exist_ok=False)
        self.process = subprocess.Popen([str(self.executable), str(self.pid), str(self.folder), str(self.part_bytes)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_NO_WINDOW)
        received = []
        reader = threading.Thread(target=lambda: received.append(self.process.stdout.readline()),
                                  name='legamer-game-audio-ready')
        reader.start()
        reader.join(10)
        if reader.is_alive():
            self.process.kill()
            reader.join()
            self.process.communicate()
            raise OSError('game audio activation did not finish')
        fields = received[0].split() if received else []
        if len(fields) != 3 or fields[0] != b'READY':
            self.process.kill()
            _, error = self.process.communicate()
            raise OSError('game audio activation failed: '+error.decode('utf-8', 'replace').strip())
        self.start_ticks, self.frequency = map(int, fields[1:])

    def stop(self):
        process = self.process
        if process is None:
            return None
        self.process = None
        try:
            output, error = process.communicate(input=b'\n', timeout=8)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.communicate()
            raise OSError('game audio worker did not stop; raw parts retained') from exc
        fields = output.split()
        if process.returncode or len(fields) != 6 or fields[0] != b'DONE':
            raise OSError('game audio worker failed; raw parts retained: '+error.decode('utf-8', 'replace').strip())
        frames, first_qpc, max_clock_error, discontinuities, timestamp_errors = map(int, fields[1:])
        return dict(frames=frames, first_qpc_100ns=first_qpc, max_clock_error_100ns=max_clock_error,
                    discontinuities=discontinuities, timestamp_errors=timestamp_errors)


def pcm_parts(folder,*,start_index=0,part_bytes=None):
    """Enumerate closed parts, with absolute sample indices after prefix reclaim."""
    files = [path for path in sorted(Path(folder).glob('*.pcm')) if path.stem >= f'{start_index:08d}']
    result = []
    cursor = start_index * ((part_bytes or 0) // FRAME_BYTES)
    for i, path in enumerate(files,start_index):
        if path.name != f'{i:08d}.pcm' or path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError('invalid PCM part path or missing part')
        count, remainder = divmod(path.stat().st_size, FRAME_BYTES)
        part_size=count*FRAME_BYTES
        if (not count or remainder or part_size > (part_bytes or 1024**3) or
                (part_bytes is not None and i-start_index < len(files)-1 and part_size!=part_bytes)):
            raise ValueError('invalid game PCM part length')
        result.append((path, cursor, cursor + count))
        cursor += count
    return result, cursor
