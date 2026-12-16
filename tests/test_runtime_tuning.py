import json
import pickle

import pytest

from legamer.core.frame_stack import FRAME_PERIOD_NS
from legamer.core.runtime_tuning import runtime_tuning
from legamer.runtime.async_pipeline import AsyncConfig
from legamer.ui.state import SessionController, _settle_window_candidate


@pytest.fixture(autouse=True)
def isolated_profile(tmp_path, monkeypatch):
    monkeypatch.delenv('LEGAMER_RUNTIME_TUNING', raising=False)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    runtime_tuning.cache_clear()
    yield
    runtime_tuning.cache_clear()


def test_machine_profile_reaches_recording_and_runtime(tmp_path, monkeypatch):
    defaults = runtime_tuning()
    assert (defaults.window_settle_ms, defaults.model_frame_poll_ms, defaults.audio_backlog) == (350, 2, 8)
    assert AsyncConfig().join_timeout_s == 3

    path = tmp_path/'legamer'/'runtime_tuning.json'
    path.parent.mkdir()
    path.write_text(json.dumps(dict(window_settle_ms=500, auto_game_delay_ms=100,
                                    model_frame_poll_ms=4, runtime_shutdown_wait_ms=2500,
                                    audio_backlog=6)), encoding='utf8')
    # Workers keep the same tuning until process restart.
    assert runtime_tuning() is defaults
    runtime_tuning.cache_clear()
    controller = SessionController(tmp_path)
    assert controller.auto_game_delay_s == .1
    assert SessionController(tmp_path, auto_game_delay_s=0).auto_game_delay_s == 0
    assert controller.tuning.audio_backlog == 6
    now_ns = 1_000_000_000
    key = (1, 2)
    pending, _ = _settle_window_candidate(None, key, now_ns, controller.window_settle_ns)
    assert not _settle_window_candidate(pending, key, now_ns+499_000_000, controller.window_settle_ns)[1]
    assert _settle_window_candidate(pending, key, now_ns+500_000_000, controller.window_settle_ns)[1]
    runtime = pickle.loads(pickle.dumps(AsyncConfig()))
    assert runtime.tuning is not defaults and runtime.tuning.model_frame_poll_ms == 4
    assert runtime.join_timeout_s == 2.5 and runtime.period_ns == FRAME_PERIOD_NS
    assert AsyncConfig(join_timeout_s=1).join_timeout_s == 1

    explicit = tmp_path/'override.json'
    explicit.write_text('{"preview_poll_ms":30}', encoding='utf8')
    monkeypatch.setenv('LEGAMER_RUNTIME_TUNING', str(explicit))
    runtime_tuning.cache_clear()
    profile = runtime_tuning()
    assert profile.preview_poll_ms == 30 and profile.window_settle_ms == 350


@pytest.mark.parametrize(('data', 'message'), [
    ({'preview_pol_ms': 20}, 'Unknown runtime tuning keys'),
    ({'model_state_poll_ms': True}, 'model_state_poll_ms must be an integer'),
    ({'audio_backlog': 2}, 'audio_finalize_slots cannot exceed audio_backlog'),
    ([], 'must contain a JSON object'),
    (None, 'Runtime tuning file not found'),
])
def test_bad_explicit_profile_errors(tmp_path, monkeypatch, data, message):
    path = tmp_path/'perf.json'
    if data is not None:
        path.write_text(json.dumps(data), encoding='utf8')
    monkeypatch.setenv('LEGAMER_RUNTIME_TUNING', str(path))
    with pytest.raises(ValueError, match=message):
        AsyncConfig()
