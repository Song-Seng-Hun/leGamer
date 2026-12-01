"""Verify that importing leGamer core packages never pulls torch into memory."""

import importlib
import sys


def test_core_packages_are_torch_free() -> None:
    assert "torch" not in sys.modules
    for mod_name in (
        "legamer",
        "legamer.core",
        "legamer.dataset",
        "legamer.envs",
        "legamer.runtime",
        "legamer.adapters",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None
    assert "torch" not in sys.modules
