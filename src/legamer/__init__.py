"""leGamer: LeRobot-inspired PC & game agent data, capture, and execution pipeline.

The core package is intentionally torch-free so CPU I/O owners, recorders,
and executors never pull GPU runtimes into memory.
"""

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
