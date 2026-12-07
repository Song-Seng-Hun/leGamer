"""Verify that importing leGamer core packages never pulls torch into memory."""

import importlib
import sys
import subprocess
from pathlib import Path


def test_core_packages_are_torch_free() -> None:
    # Measure these imports, independent of earlier explicit model tests.
    code='''import sys,importlib
sys.path.insert(0,sys.argv[1])
assert "torch" not in sys.modules
for mod_name in ("legamer","legamer.core","legamer.dataset","legamer.envs","legamer.runtime","legamer.adapters"):
    mod=importlib.import_module(mod_name)
    assert mod is not None
assert "torch" not in sys.modules
'''
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(Path(__file__).resolve().parents[1]/'src')],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
