from types import SimpleNamespace

import pytest

from legamer.adapters.trainer import MixedGameTrainer


@pytest.mark.parametrize('version', ('v1', 'v2'))
def test_bc_checkpoint_preserves_previous_file_on_save_failure(tmp_path, monkeypatch, version):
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
    before = path.read_bytes()
    policy.checkpoint_payload = lambda: payload(2)

    def fail_after_write(data, stream):
        stream.write(b'partial checkpoint')
        raise OSError('injected save failure')

    with monkeypatch.context() as patch:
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
