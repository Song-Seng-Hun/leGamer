"""Shared optimizer update for an already-computed training loss."""
import math


def optimizer_step(model, optimizer, scaler, loss, grad_clip, *, check_finite=True):
    """Apply an update and report the unclipped gradient norm and AMP skip."""
    import torch

    if check_finite and not torch.isfinite(loss):
        raise ValueError('nonfinite training loss')
    parameters = [p for p in model.parameters() if p.requires_grad]
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

    grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, grad_clip))
    skipped = 0
    if scaler is None:
        if check_finite and not math.isfinite(grad_norm):
            raise ValueError('nonfinite training gradient')
        optimizer.step()
    else:
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = int(scaler.get_scale() < before)
    return dict(loss=float(loss.detach()), grad_norm=grad_norm, skipped=skipped)
