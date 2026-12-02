"""Torch-free selected-window capture. Native resources open only on explicit use."""
from .backend import WindowState, CaptureBackend, QPCClock, Win32Backend
