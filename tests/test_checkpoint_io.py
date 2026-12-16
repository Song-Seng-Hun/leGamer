from types import SimpleNamespace
from weakref import ref

import pytest

from legamer.adapters.trainer import MixedGameTrainer


@pytest.mark.parametrize('version', ('v1', 'v2'))
@pytest.mark.parametrize('modern_archive', (False, True))
def test_bc_checkpoint_preserves_previous_file_on_save_failure(tmp_path, monkeypatch, version, modern_archive):
    import torch

    def payload(value):
        learned = {'action.weight': torch.tensor([value])}
        if version == 'v1':
            return learned
        return dict(format='legamer-policy-v2', metadata={'action_format': 'action-v2'}, learned=learned)

    policy = SimpleNamespace(checkpoint_payload=lambda: payload(1))
    trainer = SimpleNamespace(policy=policy)
    path = tmp_path / 'checkpoints' / 'policy.pt'
    save = MixedGameTrainer.save_checkpoint
    assert save(trainer, path) == path
    if not modern_archive:
        torch.save(payload(1), path, _use_new_zipfile_serialization=False)
    before = path.read_bytes()
    policy.checkpoint_payload = lambda: payload(2)

    load = torch.load
    old_weight = None

    def track_loaded_weight(*args, **kwargs):
        nonlocal old_weight
        assert kwargs.get('mmap') is modern_archive
        assert kwargs.get('weights_only') is True
        data = load(*args, **kwargs)
        learned = data if version == 'v1' else data['learned']
        old_weight = ref(learned['action.weight'])
        return data

    def fail_after_write(data, stream):
        assert old_weight is not None and old_weight() is None
        stream.write(b'partial checkpoint')
        raise OSError('injected save failure')

    with monkeypatch.context() as patch:
        patch.setattr(torch, 'load', track_loaded_weight)
        patch.setattr(torch, 'save', fail_after_write)
        with pytest.raises(OSError, match='injected save failure'):
            save(trainer, path)

    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]
    save(trainer, path)
    assert torch.load(path, weights_only=True) == payload(2)

    policy.checkpoint_payload = lambda: {'format': 'legamer-vision-v1'}
    with pytest.raises(ValueError, match='different checkpoint format'):
        save(trainer, path)
    assert torch.load(path, weights_only=True) == payload(2)



def test_rejects_corrupt_archive_before_opening_replacement(tmp_path):
    import torch
    from legamer.adapters.checkpoint_io import save_checkpoint_atomic

    payload = {'format': 'vision', 'weights': torch.ones(8)}
    path = tmp_path / 'checkpoint.pt'
    torch.save(payload, path)
    damaged = path.read_bytes()[:-23]
    path.write_bytes(damaged)

    with pytest.raises(RuntimeError, match='zip archive'):
        save_checkpoint_atomic(payload, path)

    assert path.read_bytes() == damaged
    assert list(tmp_path.iterdir()) == [path]
