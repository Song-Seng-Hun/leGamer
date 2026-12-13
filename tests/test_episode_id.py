"""Shared episode ID rules at dataset path boundaries."""
import pytest

from legamer.core.episode_id import validate_episode_id
from legamer.dataset.mic_source import select_microphone_audio
from legamer.dataset.recorder import EpisodeRecorder
from legamer.dataset.replay import ReplayEnv
from legamer.dataset.staging import _episode
from legamer.tools.stt_batch import _marker


@pytest.mark.parametrize('episode_id', ['A', 'Game_01-test', 'f' * 64])
def test_episode_id_keeps_valid_values(tmp_path, episode_id):
    assert validate_episode_id(episode_id) == episode_id
    source = tmp_path / f'{episode_id}.flac'
    source.touch()
    assert select_microphone_audio(tmp_path, episode_id) == source


@pytest.mark.parametrize('episode_id', ['../outside', r'..\outside', 'a' * 65, '한글', 7])
def test_episode_path_boundaries_reject_invalid_ids(tmp_path, episode_id):
    root = tmp_path / 'not-created'
    with pytest.raises(ValueError, match='unsafe episode ID'):
        EpisodeRecorder(root, None, episode_id=episode_id)
    for boundary in (
        lambda: ReplayEnv(root, episode_id),
        lambda: _episode(root, episode_id, None, {}),
        lambda: select_microphone_audio(root, episode_id),
        lambda: _marker(root, episode_id, dry_run=True),
    ):
        with pytest.raises(ValueError, match='unsafe episode ID'):
            boundary()
    assert not root.exists()
