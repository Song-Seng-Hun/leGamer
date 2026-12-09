"""Build the zero-dependency runtime offline, entirely under E:/repo/.cargo-target."""
import ctypes,os,shutil,subprocess
from pathlib import Path

def main():
    root=Path(__file__).resolve().parents[1]
    if root.drive.upper()!='E:':raise RuntimeError('build must run from the E: checkout')
    cargo=shutil.which('cargo')
    if not cargo:raise RuntimeError('cargo missing: install/activate the approved Rust MSVC toolchain')
    target=root/'.cargo-target';env=dict(os.environ,CARGO_TARGET_DIR=str(target),CARGO_HOME=str(target/'cargo-home'),RUSTUP_AUTO_INSTALL='0')
    command=[cargo,'build','--offline','--release','--manifest-path',str(root/'rust/legamer_rt/Cargo.toml')]
    subprocess.run(command,cwd=root,env=env,check=True)
    output=root/'src/legamer/exec/_native';output.mkdir(exist_ok=True)
    for ext in ('dll','pdb'):
        src=target/'release'/('legamer_rt.'+ext)
        if src.exists():shutil.copyfile(src,output/src.name)
    path=output/'legamer_rt.dll'
    if not path.exists():raise RuntimeError('MSVC DLL not produced; use the Windows Rust/MSVC toolchain')
    lib=ctypes.CDLL(str(path));lib.legamer_rt_version.restype=ctypes.c_uint32
    if lib.legamer_rt_version()!=1:raise RuntimeError('runtime ABI version mismatch')
    lib.legamer_rt_raw_input_version.restype=ctypes.c_uint32
    if lib.legamer_rt_raw_input_version()!=1:raise RuntimeError('raw input ABI version mismatch')
    print('Built offline; ABI1:',path)

if __name__=='__main__':main()
