"""Build pure-image DLL offline; independent of an in-use input/motor DLL."""
import os,shutil,subprocess,ctypes,argparse
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build-only',action='store_true',help='compile and verify candidate without replacing a DLL held by the tray');args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];target=root/'.cargo-target'
    cargo=shutil.which('cargo')
    if not cargo:raise RuntimeError('approved Rust/MSVC toolchain unavailable')
    env=dict(os.environ,CARGO_TARGET_DIR=str(target),CARGO_HOME=str(target/'cargo-home'),RUSTUP_AUTO_INSTALL='0')
    subprocess.run([cargo,'build','--offline','--release','--manifest-path',str(root/'rust/legamer_vision/Cargo.toml')],cwd=root,env=env,check=True)
    output=root/'src/legamer/exec/_native/legamer_vision.dll';output.parent.mkdir(exist_ok=True)
    if args.build_only:output=target/'release/legamer_vision.dll'
    else:shutil.copyfile(target/'release/legamer_vision.dll',output)
    lib=ctypes.CDLL(str(output));lib.legamer_vision_version.restype=ctypes.c_uint32
    if lib.legamer_vision_version()!=1:raise RuntimeError('vision ABI mismatch')
    print('Built offline, pure-image ABI1:',output)

if __name__=='__main__':main()
