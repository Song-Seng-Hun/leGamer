from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

from legamer.adapters import auto_grader
from legamer.adapters.rl_finetune import compute_episode_advantages
from legamer.dataset.feedback import FeedbackEvent, compute_tick_weights, read_episode_feedback, write_episode_feedback


def test_regrade_backs_up_removed_rows_and_preserves_posthoc(tmp_path, monkeypatch):
    eid = 'regrade'
    marker = tmp_path/'meta'/'episodes'/f'{eid}.parquet'
    marker.parent.mkdir(parents=True)
    marker.touch()
    hits = [(100, 0)]
    monkeypatch.setattr(auto_grader, 'ReplayEnv', lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(auto_grader, 'cached_grade_matches', lambda *_args: (1, hits))
    rule = auto_grader.GradeRule('judged', reward=-1., outcome='loss')
    manual = FeedbackEvent(eid, 100, 'posthoc', 1., event_tag='episode_summary', outcome='win')
    custom = FeedbackEvent(eid, 100, 'posthoc', .5, event_tag='auto:custom')
    write_episode_feedback(tmp_path, eid, [manual, custom])

    def grade(write=True):
        return auto_grader.grade_episode_offline(tmp_path, eid, [rule], embedder=object(), write_sidecar=write)

    initial = grade()
    rows = read_episode_feedback(tmp_path, eid)
    assert initial['ambiguous_posthoc_events'] == 1
    assert [r['source'] for r in rows] == ['posthoc', 'posthoc', 'auto_grade']
    signal = [{'decision_ns': 100}, {'decision_ns': 200}]
    manual_only = rows[:2]
    assert np.array_equal(compute_tick_weights(signal, rows), compute_tick_weights(signal, manual_only))
    assert np.array_equal(compute_episode_advantages(signal, rows), compute_episode_advantages(signal, manual_only))
    active = tmp_path/'feedback'/f'{eid}.parquet'
    saved = active.read_bytes()

    hits.clear()
    assert grade(False)['removed_events'] == 1
    backup = tmp_path/'feedback-auto-previous'/f'{eid}.parquet'
    assert not backup.exists() and active.read_bytes() == saved
    backup.parent.mkdir()
    backup.mkdir()  # Cannot publish the backup, so active feedback must stay intact.
    with pytest.raises(OSError):
        grade()
    assert active.read_bytes() == saved
    backup.rmdir()
    report = grade()
    assert report['added_events'] == 0 and report['removed_events'] == 1
    assert report['previous_auto_backup'] == backup.relative_to(tmp_path).as_posix()
    assert pq.read_table(backup).to_pylist() == rows[2:]
    assert read_episode_feedback(tmp_path, eid) == manual_only
    before = backup.read_bytes()
    assert grade()['removed_events'] == 0 and backup.read_bytes() == before


@pytest.mark.parametrize('source', ['posthoc', 'hotkey', 'mod_bridge'])
def test_manual_summary_beats_automatic_loss_in_bc_and_rl(source):
    signals = [{'decision_ns': 100}, {'decision_ns': 200}]
    manual = FeedbackEvent('manual', 200, source, 1., event_tag='episode_summary', outcome='win')
    automatic = FeedbackEvent('manual', 200, 'auto_grade', -1., event_tag='episode_summary', outcome='loss')
    assert compute_tick_weights(signals, [manual, automatic]).tolist() == [3., 3.]
    assert np.array_equal(compute_episode_advantages(signals, [manual, automatic]),
                          compute_episode_advantages(signals, [manual]))
    assert compute_tick_weights(signals, [automatic]).tolist() == [0., 0.]
