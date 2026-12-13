"""Storage shared by committed-episode Parquet sidecars."""

import os
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from ..core.episode_id import validate_episode_id


def episode_sidecar_path(dataset_root, episode_id, folder, *, require_committed=False):
    """Resolve a sidecar path, requiring a commit marker for writes."""
    root = Path(dataset_root)
    filename = f'{validate_episode_id(episode_id)}.parquet'
    if require_committed and not (root / 'meta/episodes' / filename).is_file():
        raise ValueError(f'{folder} require{"s" if folder == "feedback" else ""} a committed episode')
    return root / folder / filename


def write_sidecar(path, rows, *, schema):
    """Publish a complete Zstandard Parquet file after syncing its contents."""
    path.parent.mkdir(exist_ok=True)
    temp = path.with_name(f'.{path.stem}-{uuid4().hex}.tmp')
    stream = temp.open('xb')
    try:
        with stream:
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), stream, compression='zstd')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path
