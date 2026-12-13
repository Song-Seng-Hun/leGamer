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
    with pytest.raises(ValueError, match='action format mismatch'):
        LeGamerWindowDataset(paths[0], split='train', action_format='action-v2')

    history = trainer.train_steps(4)
    assert len(history) == 4
    for row in history:
        assert np.isfinite(row['loss']) and np.isfinite(row['action_loss']) and np.isfinite(row['recon_loss'])
        assert row['recon_loss'] > 0.0
    # Frozen LM must remain bit-exact and without gradients.
    for k, v in policy.lm.state_dict().items():
        assert torch.equal(v, lm_before[k])
    assert not any(p.grad is not None for p in policy.lm.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.vision.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.action.parameters())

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
