"""Training and standalone readers keep the same split and samples."""
from collections import Counter
import json

import numpy as np
import pytest

from legamer.dataset.mixed import MixedGameDataset
from legamer.dataset.recorder import EpisodeRecorder
from legamer.dataset.replay import _episode_markers
from legamer.dataset.window import LeGamerWindowDataset
from legamer.envs.synthetic_ui import OracleRelativePolicy, SyntheticUIEnv


def test_shared_episode_metadata_keeps_split_sampling_and_first_batch(tmp_path, monkeypatch):
    for seed, split, eid in ((5, 'train', 'a'), (6, 'eval', 'b'), (7, 'train', 'c')):
        env = SyntheticUIEnv()
        env.reset(seed, split, 'click')
        with EpisodeRecorder(tmp_path, env, episode_id=eid) as recorder:
            assert OracleRelativePolicy().run(env, on_events=recorder.record_events)['success']
            recorder.finalize()
    markers = {row['meta_json']: eid for eid, row in _episode_markers(tmp_path)}
    parse = json.loads
    reads = Counter()

    def count_meta(text, *args, **kwargs):
        if isinstance(text, str) and text in markers:
            reads[markers[text]] += 1
        return parse(text, *args, **kwargs)

    games = {'demo': tmp_path}
    standalone_mixed = MixedGameDataset(games, keep_idle_ratio=.5, seed=19, _training_index=True)
    for split, expected in (('train', ('a', 'c')), ('eval', ('b',))):
        with monkeypatch.context() as context:
            context.setattr(json, 'loads', count_meta)
            reads.clear()
            mixed = MixedGameDataset(games, keep_idle_ratio=.5, seed=19, _training_index=True, _window_split=split)
            info, sources = mixed._window_inputs['demo']
            window = LeGamerWindowDataset(tmp_path, split=split, seed=19, frame_stack=4,
                                         _episode_inputs=sources, _dataset_info=info)
            assert reads == Counter(a=1, b=1, c=1)
            assert tuple(window.episodes) == expected
            assert all(meta == parse(marker['meta_json']) for _, marker, meta, _ in sources)
            reads.clear()
            standalone = LeGamerWindowDataset(tmp_path, split=split, seed=19, frame_stack=4)
            assert reads == Counter(a=1, b=1, c=1)
        assert mixed.sample_batch(24, np.random.default_rng(7)) == standalone_mixed.sample_batch(
            24, np.random.default_rng(7))
        assert window.index == standalone.index
        indices = range(min(4, len(window)))
        for active, reference in zip(window.load_chunk(indices), standalone.load_chunk(indices)):
            np.testing.assert_array_equal(active['images'], reference['images'])
            np.testing.assert_array_equal(active['action_loss_mask'], reference['action_loss_mask'])
            assert active['target_steps'] == reference['target_steps']
            assert active['decision_ns'] == reference['decision_ns']
