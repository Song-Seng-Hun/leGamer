"""Shared atomic checkpoint writer for leGamer trainers."""

import os
from pathlib import Path
from uuid import uuid4


def save_checkpoint_atomic(payload, path):
    """Publish only a complete checkpoint and refuse to replace a different format."""
    import torch

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        existing = torch.load(dest, map_location='cpu', weights_only=True)
        # Legacy BC and RL use flat tensor mappings without a format marker.
        if not isinstance(existing, dict) or existing.get('format') != payload.get('format'):
            raise ValueError('refusing to overwrite a different checkpoint format')

    temp = dest.with_name(f'{dest.name}.{uuid4().hex}.tmp')
    stream = temp.open('xb')
    try:
        with stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest
