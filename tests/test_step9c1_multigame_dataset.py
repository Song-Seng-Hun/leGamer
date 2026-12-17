"""Step 9C-1: aspect-fit 768px capture/replay, per-process folders, idle filtering, and MixedGameDataset."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from legamer.capture.backend import WindowState
from legamer.capture.session import CaptureSession, ObservedInput
from legamer.core.action import ActionStep, MotionSpec, encode_label
from legamer.core.action_registry import ACTION_WIRE_FORMAT
from legamer.dataset.mixed import (
    MixedGameDataset,
    aspect_fit_even,
    discover_game_roots,
    filter_idle_ticks,
    resolve_game_folder,
    sanitize_game_name,
)
from legamer.dataset.replay import ReplayEnv, list_episodes


class FakeClock:
    def __init__(self):
        self.t = 1_000_000_000

    def now_ns(self):
        self.t += 10_000_000
        return self.t

    def metadata(self):
        return dict(kind='fake')


class FakeWideBackend:
    """Produces deterministic 768x432 uint8 CHW frames without touching the OS desktop."""
    def __init__(self, height=432, width=768, pid=4242):
        self.height = height
        self.width = width
        self.pid = pid
        self.frame_idx = 0

    def status(self, hwnd):
        return WindowState(
            hwnd=hwnd, pid=self.pid, valid=True, visible=True, minimized=False,
            foreground=True, width=self.width, height=self.height,
            origin_x=0, origin_y=0, cursor_x=100, cursor_y=100, cursor_visible=True,
        )

    def capture_client(self, state):
        img = np.zeros((3, self.height, self.width), dtype=np.uint8)
        x = (self.frame_idx * 40) % (self.width - 64)
        img[0, 100:220, x:x + 64] = 220
        img[1, 120:200, x + 10:x + 54] = 180
        self.frame_idx += 1
        return img


def _write_dummy_supervised_game(root, *, num_active, num_idle, profile='ui_client_px'):
    """Create a minimal committed dataset folder with known active/idle supervised ticks."""
    root = Path(root)
    (root / 'meta' / 'episodes').mkdir(parents=True, exist_ok=True)
    (root / 'signals').mkdir(parents=True, exist_ok=True)
    (root / 'meta' / 'info.json').write_text(json.dumps(dict(profile=profile,action_format=ACTION_WIRE_FORMAT)), encoding='utf-8')
    eid = 'ep001'
    pq.write_table(
        pa.Table.from_pylist([dict(episode_id=eid, finalized=True)]),
        root / 'meta' / 'episodes' / f'{eid}.parquet',
    )
    rows = []
    for i in range(num_active):
        step = ActionStep(f'a{i}', i * 50, dx=0 + 2, dy=0)
        rows.append(dict(
            episode_id=eid, tick_index=i, decision_ns=i * 50_000_000, frame_id=f'{eid}:f{i}',
            loss_mask=True, action_format=ACTION_WIRE_FORMAT,
            action_json=encode_label(step,motion=MotionSpec(),observed_label_mask=(True,)*112),
        ))
    for j in range(num_idle):
        idx = num_active + j
        step = ActionStep(f'i{j}', idx * 50, dx=0, dy=0)
        rows.append(dict(
            episode_id=eid, tick_index=idx, decision_ns=idx * 50_000_000, frame_id=f'{eid}:f{idx}',
            loss_mask=True, action_format=ACTION_WIRE_FORMAT,
            action_json=encode_label(step,motion=MotionSpec(),observed_label_mask=(True,)*112),
        ))
    # Also include an unlabeled row that must be excluded.
    rows.append(dict(
        episode_id=eid, tick_index=num_active + num_idle, decision_ns=(num_active + num_idle) * 50_000_000,
        frame_id=None, loss_mask=False, action_format=ACTION_WIRE_FORMAT, action_json=None,
    ))
    pq.write_table(pa.Table.from_pylist(rows), root / 'signals' / f'{eid}.parquet')
    return root


def test_aspect_fit_even_and_process_folder_sanitization(tmp_path):
    assert aspect_fit_even(1920, 1080, 768) == (768, 432)
    assert aspect_fit_even(1024, 768, 768) == (768, 576)
    assert aspect_fit_even(256, 256, 768) == (256, 256)
    assert aspect_fit_even(1366, 768, 768) == (768, 432)
    with pytest.raises(ValueError):
        aspect_fit_even(1, 100, 768)

    assert sanitize_game_name(r'C:\Games\EldenRing.exe') == 'eldenring'
    assert sanitize_game_name('..\\..\\Evil Game!.EXE') == 'evil_game'
    assert sanitize_game_name('') == 'unknown_game'
    folder = resolve_game_folder(tmp_path, 'HollowKnight.exe')
    assert folder == (tmp_path / 'hollowknight').resolve()
    import subprocess
    src = str(Path(__file__).resolve().parents[1] / 'src')
    code = f"import sys; sys.path.insert(0, {src!r}); import legamer.dataset.mixed; assert 'torch' not in sys.modules and 'PyQt5' not in sys.modules and 'PySide6' not in sys.modules"
    assert subprocess.run([sys.executable, '-I', '-c', code], check=False).returncode == 0


def test_wide_768x432_capture_encode_and_replay(tmp_path):
    game_dir = resolve_game_folder(tmp_path, 'TestGame768.exe')
    backend = FakeWideBackend(height=432, width=768)
    clock = FakeClock()
    with CaptureSession(game_dir, 1234, backend=backend, clock=clock, segment_max_frames=4) as session:
        for _ in range(4):
            assert session.poll() is True
    episodes = list_episodes(game_dir)
    assert len(episodes) == 1
    replay = ReplayEnv(game_dir, episodes[0])
    obs = list(replay.observations())
    assert len(obs) == 4
    assert all(o.image.shape == (3, 432, 768) for o in obs)
    report = replay.validate()
    assert report['frames_valid'] is True and report['frame_count'] == 4


def test_idle_filter_and_mixed_game_dataset_balanced_sampling(tmp_path,monkeypatch):
    from legamer.dataset import mixed
    game_a = _write_dummy_supervised_game(resolve_game_folder(tmp_path, 'GameA.exe'), num_active=50, num_idle=1000)
    game_b = _write_dummy_supervised_game(resolve_game_folder(tmp_path, 'GameB.exe'), num_active=10, num_idle=200)
    _write_dummy_supervised_game(resolve_game_folder(tmp_path, 'FpsGame.exe'), num_active=20, num_idle=200, profile='game_raw_counts')

    discovered = discover_game_roots(tmp_path)
    assert set(discovered.keys()) == {'gamea', 'gameb', 'fpsgame'}

    # Profile filtering prevents mixing incompatible input spaces.
    decode = mixed.decode_training_label
    calls = 0

    def count_decode(*args):
        nonlocal calls
        calls += 1
        return decode(*args)

    with monkeypatch.context() as patch:
        patch.setattr(mixed, 'decode_training_label', count_decode)
        ds = MixedGameDataset(tmp_path, keep_idle_ratio=0.05, weighting='equal', seed=7, allowed_profiles={'ui_client_px'})
    assert calls == sum(stats['total_valid'] for stats in ds.stats.values())
    assert set(ds.game_names) == {'gamea', 'gameb'}
    assert ds.stats['gamea']['active'] == 50
    assert 20 <= ds.stats['gamea']['idle_kept'] <= 90  # ~5% of 1000 idle ticks

    # Equal weighting keeps gamea (~5x larger) and gameb balanced near 50/50.
    rng = np.random.default_rng(123)
    batch = ds.sample_batch(400, rng)
    a_ratio = sum(1 for r in batch if r.game == 'gamea') / len(batch)
    assert 0.40 <= a_ratio <= 0.60
    assert all(r.profile == 'ui_client_px' for r in batch)
    assert all(r.action is not None for r in batch)

    training = MixedGameDataset(tmp_path, keep_idle_ratio=0.05, weighting='equal', seed=7,
                                allowed_profiles={'ui_client_px'}, _training_index=True)
    assert training.stats == ds.stats
    np.testing.assert_array_equal(training.probabilities, ds.probabilities)
    expected = [(r.game, r.episode_id, r.tick_index, r.decision_ns) for r in batch]
    drawn = training.sample_batch(400, np.random.default_rng(123))
    assert [(r.game, r.episode_id, r.tick_index, r.decision_ns) for r in drawn] == expected
    assert all(not hasattr(r, 'action') for r in drawn)

    # Direct filter_idle_ticks edge check: keep_idle_ratio=0 drops all pure idle ticks.
    rows = pq.read_table(game_a / 'signals' / 'ep001.parquet').to_pylist()
    zero_idle = filter_idle_ticks(rows, keep_idle_ratio=0.0, rng=np.random.default_rng(0))
    assert zero_idle.active_count == 50 and zero_idle.idle_kept == 0 and len(zero_idle.kept_indices) == 50


@pytest.mark.skipif(os.name != 'nt', reason='Windows process lookup only')
def test_win32_backend_process_name_reads_current_python():
    from legamer.capture.backend import Win32Backend
    name = Win32Backend().process_name(os.getpid())
    assert name.lower().endswith('.exe') and 'python' in name.lower()


def test_tray_session_controller_auto_game_dir_routes_window_and_monitor(tmp_path):
    from legamer.ui.state import SessionController

    class StubBackend:
        def status(self, hwnd):
            return WindowState(hwnd=hwnd, pid=777, width=1920, height=1080)
        def process_name(self, pid):
            return 'HollowKnight.exe' if pid == 777 else ''
        def foreground_process_name(self):
            return 'EldenRing.exe'

    class StubMonitorBackend:
        def monitors(self):
            from legamer.capture.monitor import MonitorInfo
            return [MonitorInfo(handle=1, left=0, top=0, right=1920, bottom=1080, primary=True)]

    opened = []
    class StubSession:
        def __init__(self, root, hwnd, **kwargs):
            opened.append(Path(root))
            self.hwnd = hwnd; self.pid = 777; self.drop_count = 0; self.segment_index = 0; self.discontinuity = ''
        def close(self): pass

    ctrl = SessionController(
        tmp_path,
        backend=StubBackend(),
        monitor_backend=StubMonitorBackend(),
        clock_factory=FakeClock,
        session_factory=StubSession,
        auto_game_dir=True,
    )
    # Monitor mode uses foreground process name.
    ctrl.start()
    ctrl.stop()
    assert opened[-1] == (tmp_path / 'eldenring').resolve()

    # Monitor mode waits auto_game_delay_s (e.g. 0.5s for Alt+Tab) before resolving game name.
    slept = []
    switched = {'name': 'OldWindow.exe'}
    def fake_sleep(sec):
        slept.append(sec)
        switched['name'] = 'AltTabGame.exe'

    class DelayedBackend(StubBackend):
        def foreground_process_name(self, *, monitor_rect=None):
            return switched['name']

    ctrl_delayed = SessionController(
        tmp_path,
        backend=DelayedBackend(),
        monitor_backend=StubMonitorBackend(),
        clock_factory=FakeClock,
        session_factory=StubSession,
        auto_game_dir=True,
        auto_game_delay_s=0.5,
        sleep_fn=fake_sleep,
    )
    ctrl_delayed.start()
    ctrl_delayed.stop()
    assert slept == [0.5]
    assert opened[-1] == (tmp_path / 'alttabgame').resolve()

    # Window mode uses selected window's process name.
    ctrl.select_target(99)
    ctrl.start()
    ctrl.stop()
    assert opened[-1] == (tmp_path / 'hollowknight').resolve()


def test_foreground_process_name_skips_taskbar_and_prefers_target_monitor():
    from legamer.capture.backend import Win32Backend, is_ignored_shell_process

    assert is_ignored_shell_process('explorer.exe') is True
    assert is_ignored_shell_process('ShellExperienceHost.exe') is True
    assert is_ignored_shell_process('EldenRing.exe') is False

    # Construct a lightweight Win32Backend instance without calling Win32 DLLs in test.
    backend = object.__new__(Win32Backend)

    backend.foreground_window=lambda:None  # taskbar is excluded by the shared foreground selector
    names = {100: 'explorer.exe', 200: 'chrome.exe', 300: 'DarkSouls.exe'}
    backend.process_name = lambda pid: names.get(pid, '')
    backend.list_windows = lambda: [
        dict(hwnd=10, title='', pid=100, client_rect=(1920, 40, 0, 1040), visible=True, minimized=False),
        # Browser on right monitor (x=1920..3840)
        dict(hwnd=20, title='Browser', pid=200, client_rect=(1920, 1080, 1920, 0), visible=True, minimized=False),
        # Game on target left monitor (x=0..1920)
        dict(hwnd=30, title='Dark Souls', pid=300, client_rect=(1920, 1080, 0, 0), visible=True, minimized=False),
    ]
    assert backend.foreground_process_name(monitor_rect=(0, 0, 1920, 1080)) == 'DarkSouls.exe'
    assert backend.foreground_process_name() == 'chrome.exe'
