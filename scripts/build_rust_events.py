"""Build and verify the optional event-index DLL with the installed offline toolchain."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile


def main():
    root = Path(__file__).resolve().parents[1]
    target = root / '.cargo-target'
    cargo = shutil.which('cargo')
    if cargo is None:
        raise RuntimeError('Rust/MSVC toolchain unavailable')
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), RUSTUP_AUTO_INSTALL='0')
    subprocess.run([cargo, 'build', '--offline', '--locked', '--release',
                    '--manifest-path', str(root/'rust/legamer_events/Cargo.toml')],
                   cwd=root, env=env, check=True)
    compiled = target/'release/legamer_events.dll'
    library = ctypes.CDLL(str(compiled))
    library.legamer_events_version.argtypes = []
    library.legamer_events_version.restype = ctypes.c_uint32
    if library.legamer_events_version() != 1:
        raise RuntimeError('event-index ABI mismatch')
    output = root/'src/legamer/exec/_native/legamer_events.dll'
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        with compiled.open('rb') as source:
            shutil.copyfileobj(source, stream)
    try:
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print('Built offline, event-index ABI1:', output)


if __name__ == '__main__':
    main()
