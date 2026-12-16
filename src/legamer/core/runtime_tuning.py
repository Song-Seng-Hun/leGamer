"""Machine-local performance settings shared by the tray and async runtime."""
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
import json
import os


class RuntimeTuningError(ValueError):
    """Machine-local tuning could not be loaded safely."""


@dataclass(frozen=True)
class RuntimeTuning:
    preview_poll_ms: int
    capture_prewarm_interval_ms: int
    window_settle_ms: int
    auto_game_delay_ms: int
    audio_finalize_slots: int
    audio_backlog: int
    model_frame_poll_ms: int
    model_state_poll_ms: int
    runtime_wait_poll_ms: int
    runtime_shutdown_wait_ms: int


_LIMITS = {
    'preview_poll_ms': (5, 200),
    'capture_prewarm_interval_ms': (100, 60_000),
    'window_settle_ms': (50, 5000),
    'auto_game_delay_ms': (0, 5000),
    'audio_finalize_slots': (1, 16),
    'audio_backlog': (2, 64),
    'model_frame_poll_ms': (1, 20),
    'model_state_poll_ms': (1, 20),
    'runtime_wait_poll_ms': (1, 100),
    'runtime_shutdown_wait_ms': (1, 30_000),
}


@lru_cache(maxsize=1)
def runtime_tuning():
    """Read the profile once per process. Spawned runtime roles receive the same snapshot."""
    defaults = files(__package__).joinpath('runtime_tuning.json')
    override = os.environ.get('LEGAMER_RUNTIME_TUNING')
    appdata = os.environ.get('LOCALAPPDATA') or Path.home()/'AppData'/'Local'
    path = Path(override) if override else Path(appdata)/'legamer'/'runtime_tuning.json'
    settings = json.loads(defaults.read_text(encoding='utf-8'))
    try:
        values = json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        if override:
            raise RuntimeTuningError(f'Runtime tuning file not found: {path}') from None
        values = {}
    except (OSError, ValueError) as error:
        raise RuntimeTuningError(f'Cannot read runtime tuning file {path}: {error}') from error
    if not isinstance(values, dict):
        raise RuntimeTuningError(f'Runtime tuning file must contain a JSON object: {path}')
    unknown = values.keys() - _LIMITS.keys()
    if unknown:
        raise RuntimeTuningError(f'Unknown runtime tuning keys in {path}: {", ".join(sorted(unknown))}')
    settings.update(values)
    for key, (minimum, maximum) in _LIMITS.items():
        value = settings[key]
        if type(value) is not int or not minimum <= value <= maximum:
            raise RuntimeTuningError(f'{key} must be an integer in {minimum}..{maximum}: {path}')
    if settings['audio_finalize_slots'] > settings['audio_backlog']:
        raise RuntimeTuningError(f'audio_finalize_slots cannot exceed audio_backlog: {path}')
    return RuntimeTuning(**settings)
