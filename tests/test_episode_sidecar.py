import pyarrow.parquet as pq
import pytest

from legamer.dataset import episode_sidecar
from legamer.dataset.feedback import FeedbackEvent, read_episode_feedback, write_episode_feedback
from legamer.dataset.voice_goals import GoalSegment, read_episode_goals, write_episode_goals


@pytest.mark.parametrize(
    ('folder', 'write', 'read', 'rows'),
    [
        ('feedback', write_episode_feedback, read_episode_feedback,
         [FeedbackEvent('episode', n, 'hotkey', float(n)) for n in (1, 2)]),
        ('goals', write_episode_goals, read_episode_goals,
         [GoalSegment('episode', 0, 1, text, 'manual_timeline') for text in ('first', 'second')]),
    ],
)
def test_sidecar_preserves_previous_file_when_publish_fails(tmp_path, monkeypatch, folder, write, read, rows):
    eid = 'episode'
    with pytest.raises(ValueError, match='a committed episode'):
        write(tmp_path, eid, rows[:1])
    marker = tmp_path / 'meta/episodes/episode.parquet'
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b'unchanged marker')
    path = write(tmp_path, eid, rows[:1])
    assert path == tmp_path / folder / 'episode.parquet'
    before = path.read_bytes()
    previous = read(tmp_path, eid)

    def fail_publish(source, destination):
        assert destination == path
        assert pq.read_metadata(source).row_group(0).column(0).compression == 'ZSTD'
        raise OSError('injected replacement failure')

    with monkeypatch.context() as patch:
        patch.setattr(episode_sidecar.os, 'replace', fail_publish)
        with pytest.raises(OSError, match='injected replacement failure'):
            write(tmp_path, eid, rows[1:])
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]
    assert marker.read_bytes() == b'unchanged marker'
    assert read(tmp_path, eid) == previous
    write(tmp_path, eid, rows[1:])
    assert read(tmp_path, eid) != previous
