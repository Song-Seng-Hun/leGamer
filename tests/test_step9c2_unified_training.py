"""Step 9C-2: InstructionSlot autonomous+override and MixedGameTrainer E2E tests."""
import os
import runpy
import sys
from pathlib import Path
import numpy as np
import pytest

from legamer.dataset.mixed import resolve_game_folder
from legamer.dataset.recorder import EpisodeRecorder
from legamer.envs.synthetic_ui import SyntheticUIEnv, OracleRelativePolicy
from legamer.runtime.instruction_slot import InstructionSlot


def _record_dummy_game(root, *, seed_offset):
    env = SyntheticUIEnv()
    env.reset(seed_offset, 'train', 'click')
    with EpisodeRecorder(root, env, episode_id=f'ep-{seed_offset}', max_frames=32) as rec:
        OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=rec.record_events)
        rec.finalize()
    return root


def test_instruction_slot_autonomous_override_priority_and_expiry():
    slot = InstructionSlot(default_ttl_ns=5_000_000_000)
    assert slot.is_autonomous is True
    assert slot.poll(0) == ''

    # External System 2 override takes effect immediately.
    assert slot.inject('Open inventory', source='sys2', now_ns=1_000_000_000) is True
    assert slot.is_autonomous is False
    assert slot.poll(2_000_000_000) == '[SYS2] Open inventory'

    # Lower-priority self-thought cannot override active System 2 instruction.
    assert slot.inject('Maybe look around', source='self', now_ns=2_500_000_000) is False
    assert slot.poll(2_500_000_000) == '[SYS2] Open inventory'

    # Higher-priority user override replaces System 2 immediately.
    assert slot.inject('Heal now', source='user', now_ns=3_000_000_000, ttl_ns=2_000_000_000) is True
    assert slot.poll(3_500_000_000) == '[USER] Heal now'

    # TTL expiry automatically returns to autonomous IDLE mode.
    assert slot.poll(5_000_000_000) == ''
    assert slot.is_autonomous is True

    # Explicit completion also returns to IDLE immediately.
    assert slot.inject('Craft potion', source='sys2', now_ns=6_000_000_000) is True
    assert slot.complete() is True
    assert slot.poll(6_100_000_000) == ''
    import subprocess
    src = str(Path(__file__).resolve().parents[1] / 'src')
    code = f"import sys; sys.path.insert(0, {src!r}); import legamer.runtime.instruction_slot, legamer.adapters.trainer; assert 'torch' not in sys.modules and 'PyQt5' not in sys.modules and 'PySide6' not in sys.modules"
    assert subprocess.run([sys.executable, '-I', '-c', code], check=False).returncode == 0


def test_shared_training_frame_upload_preserves_views_and_respects_bound(monkeypatch):
    import torch
    from legamer.adapters import trainer

    slab = np.arange(10*3*8*12, dtype=np.uint8).reshape(10, 3, 8, 12).copy()
    rows = [('game', {'images': slab[i:i+4], 'decision_ns': i}) for i in (1, 2, 4)]
    native = torch.as_tensor
    uploads = []

    def counted(source, **kwargs):
        uploads.append(source.nbytes)
        return native(source, **kwargs)

    monkeypatch.setattr(torch, 'as_tensor', counted)
    staged = trainer._stage_shared_training_frames(rows, torch.device('cpu'))
    assert uploads == [7*3*8*12]
    assert len({item['images'].untyped_storage().data_ptr() for _, item in staged}) == 1
    for (_, old), (_, new) in zip(rows, staged, strict=True):
        assert new['decision_ns'] == old['decision_ns']
        np.testing.assert_array_equal(new['images'].numpy(), old['images'])
    independent = [('game', {'images': item['images'].copy()}) for _, item in rows]
    assert trainer._stage_shared_training_frames(independent, 'cpu') is independent
    disjoint = [('game', {'images': slab[i:i+4]}) for i in (0, 6)]
    assert trainer._stage_shared_training_frames(disjoint, 'cpu') is disjoint
    monkeypatch.setattr(trainer, '_TRAINING_FRAME_UPLOAD_LIMIT', 7*3*8*12-1)
    assert trainer._stage_shared_training_frames(rows, 'cpu') is rows
    assert uploads == [7*3*8*12]


def test_curriculum_condition_dropout_stages():
    from legamer.adapters.trainer import apply_condition_dropout

    rng = np.random.default_rng(42)
    assert apply_condition_dropout('Click red', stage='base', drop_prob=0.0, rng=rng) == ''
    assert apply_condition_dropout('Click red', stage='instruct', drop_prob=0.0, rng=rng) == '[SYS2] Click red'
    assert apply_condition_dropout('Click red', stage='thinking', drop_prob=0.0, rng=rng) == '[SELF] Click red'
    assert apply_condition_dropout('[USER] Stop', stage='instruct', drop_prob=0.0, rng=rng) == '[USER] Stop'

    samples = [apply_condition_dropout('Go north', stage='instruct', drop_prob=0.5, rng=rng) for _ in range(100)]
    empties = sum(1 for s in samples if s == '')
    assert 25 <= empties <= 75


def test_raw_candidate_cache_preserves_mixed_sampling_and_rechecks_signals(tmp_path, monkeypatch):
    import hashlib
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.dataset import mixed, window

    root = _record_dummy_game(tmp_path/'game', seed_offset=101)
    eid = 'ep-101'

    def load():
        def make_window(path, info, inputs):
            return window.LeGamerWindowDataset(path, split='train', _dataset_info=info, _episode_inputs=inputs)

        return mixed.MixedGameDataset({'game': root}, seed=77, keep_idle_ratio=.6,
                                      _training_index=True, _window_split='train', _window_factory=make_window)

    with monkeypatch.context() as guard:
        guard.setattr(window, '_RAW_CANDIDATE_MIN_ROWS', 10**9)
        baseline = load()
    monkeypatch.setattr(window, '_RAW_CANDIDATE_MIN_ROWS', 0)
    assert load().games == baseline.games

    def unexpected_decode(*args):
        pytest.fail('warm mixed dataset reparsed an action for idle filtering')

    with monkeypatch.context() as guard:
        guard.setattr(mixed, 'decode_training_label', unexpected_decode)
        warm = load()
    assert (warm.games, warm.stats) == (baseline.games, baseline.stats)
    cold_sample, warm_sample = baseline._windows['game'][0], warm._windows['game'][0]
    np.testing.assert_array_equal(cold_sample['images'], warm_sample['images'])
    np.testing.assert_array_equal(cold_sample['action_loss_mask'], warm_sample['action_loss_mask'])
    assert cold_sample['target_steps'] == warm_sample['target_steps']

    entry = root/'.raw-training-tick-cache'/f'{eid}.training-ticks.arrow'
    entry.write_bytes(b'bad')
    assert load().games == baseline.games

    signals = root/'signals'/f'{eid}.parquet'
    original = signals.read_bytes()
    signals.write_bytes(original + b'invalid')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        load()
    signals.write_bytes(original)
    table = pq.read_table(signals)
    masks = table['loss_mask'].to_pylist()
    masks[baseline.games['game'][0].tick_index] = False
    idx = table.schema.get_field_index('loss_mask')
    pq.write_table(table.set_column(idx, 'loss_mask', pa.array(masks, type=pa.bool_())), signals)
    marker = root/'meta'/'episodes'/f'{eid}.parquet'
    rows = pq.read_table(marker).to_pylist()
    assets = json.loads(rows[0]['assets_json'])
    assets[f'signals/{eid}.parquet'] = hashlib.sha256(signals.read_bytes()).hexdigest()
    rows[0]['assets_json'] = json.dumps(assets)
    pq.write_table(pa.Table.from_pylist(rows), marker)
    changed = load()
    with monkeypatch.context() as guard:
        guard.setattr(window, '_RAW_CANDIDATE_MIN_ROWS', 10**9)
        assert changed.games == load().games
    assert changed.stats['game']['total_valid'] == baseline.stats['game']['total_valid'] - 1


def test_training_chunks_reuse_decoded_actions_with_a_bounded_cache(tmp_path, monkeypatch):
    from legamer.dataset import window

    root = _record_dummy_game(tmp_path/'game', seed_offset=103)
    dataset = window.LeGamerWindowDataset(root, split='train', frame_stack=4)
    indexes = list(range(min(3, len(dataset))))
    assert indexes
    original = window.decode_training_label
    calls = []

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(window, 'decode_training_label', counted)
    first = dataset.load_chunk(indexes)
    assert calls
    calls.clear()
    second = dataset.load_chunk(indexes)
    assert not calls
    for sample, repeated in zip(first, second, strict=True):
        assert sample['state'] == repeated['state']
        assert sample['target_steps'] == repeated['target_steps']
        np.testing.assert_array_equal(sample['action_loss_mask'], repeated['action_loss_mask'])

    dataset._training_actions.clear()
    monkeypatch.setattr(window, '_TRAINING_ACTION_CACHE_ENTRIES', 2)
    dataset.load_chunk(indexes)
    assert 0 < len(dataset._training_actions) <= 2


def test_mixed_game_trainer_cpu_e2e_with_real_recorded_games(tmp_path, monkeypatch):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.adapters.trainer import MixedGameTrainer

    from collections import Counter
    from legamer.dataset.mixed import MixedGameDataset
    from legamer.dataset.window import LeGamerWindowDataset

    paths = [
        _record_dummy_game(resolve_game_folder(tmp_path, 'GameOne.exe'), seed_offset=101),
        _record_dummy_game(resolve_game_folder(tmp_path, 'GameTwo.exe'), seed_offset=202),
    ]
    info_reads = Counter()
    read_text = Path.read_text

    def count_info(path, *args, **kwargs):
        if path.name == 'info.json':
            info_reads[path] += 1
        return read_text(path, *args, **kwargs)

    setup = runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    base, _ = setup()
    policy = HNetBCPolicy(base.lm, max_center_tokens=32)
    policy.training_capabilities = base.training_capabilities
    assert policy.vision_backend == 'hit_learned'

    lm_before = {k: v.detach().clone() for k, v in policy.lm.state_dict().items()}
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'read_text', count_info)
        trainer = MixedGameTrainer(
            policy,
            tmp_path,
            stage='instruct',
            weighting='equal',
            keep_idle_ratio=0.1,
            recon_weight=0.1,
            lr=1e-3,
            seed=7,
        )
    assert info_reads == Counter(path/'meta/info.json' for path in paths)

    standalone = MixedGameDataset(tmp_path, keep_idle_ratio=0.1, seed=7, _training_index=True)
    assert trainer.mixed.sample_batch(32, np.random.default_rng(123)) == standalone.sample_batch(
        32, np.random.default_rng(123))
    for dataset in trainer.datasets.values():
        separate = LeGamerWindowDataset(
            dataset.root, split='train', seed=7, horizon=dataset.horizon,
            frame_stack=dataset.assembler.frame_stack, frame_size=dataset.assembler.frame_size or (256, 256),
        )
        assert dataset.index == separate.index
        np.testing.assert_array_equal(dataset[0]['images'], separate[0]['images'])
        assert dataset[0]['target_steps'] == separate[0]['target_steps']

    with pytest.raises(FileNotFoundError):
        LeGamerWindowDataset(tmp_path/'missing', split='train')
    with pytest.raises(ValueError, match='unknown dataset action format'):
        LeGamerWindowDataset(paths[0], split='train', action_format='unsupported')

    def check_training_gradients(*_):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.vision.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.action.parameters())

    with trainer.optimizer.register_step_pre_hook(check_training_gradients):
        history = trainer.train_steps(4)
    assert len(history) == 4
    for row in history:
        assert np.isfinite(row['loss']) and np.isfinite(row['action_loss']) and np.isfinite(row['recon_loss'])
        assert row['recon_loss'] > 0.0
    # Frozen LM must remain bit-exact and without gradients.
    for k, v in policy.lm.state_dict().items():
        assert torch.equal(v, lm_before[k])
    assert all(p.grad is None for p in policy.parameters())

    ckpt = trainer.save_checkpoint(tmp_path / 'out' / 'policy.pt')
    loaded = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert loaded and not any(k.startswith('lm.') for k in loaded)


@pytest.mark.skipif(os.environ.get('LEGAMER_GPU_TEST') != '1', reason='explicit RTX2060 test only')
def test_mixed_game_trainer_gpu_fp16_smoke(tmp_path):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.adapters.trainer import MixedGameTrainer

    _record_dummy_game(resolve_game_folder(tmp_path, 'GameGpu.exe'), seed_offset=303)
    setup = runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    base, sample = setup()
    policy = HNetBCPolicy(base.lm, max_center_tokens=32).cuda()
    policy.training_capabilities = base.training_capabilities
    trainer = MixedGameTrainer(policy, tmp_path, stage='instruct', recon_weight=0.1, seed=11)
    history = trainer.train_steps(2)
    assert len(history) == 2 and all(np.isfinite(r['loss']) for r in history)

    # Inference must still call reconstruction_decoder zero times.
    calls = []
    hook = policy.vision.reconstruction_decoder.register_forward_hook(lambda *a: calls.append(1))
    policy.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        policy.predict(sample)
    hook.remove()
    assert not calls
