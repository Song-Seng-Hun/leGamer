"""Read a finalized episode marker without importing Arrow until needed."""


def read_episode_marker(path, *, content=None, invalid_message='invalid episode commit marker'):
    """Read the sole finalized row for this path, optionally from verified bytes."""
    import pyarrow.parquet as pq

    source = path
    if content is not None:
        from pyarrow import BufferReader
        source = BufferReader(content)
    rows = pq.read_table(source).to_pylist()
    if len(rows) != 1 or rows[0].get('episode_id') != path.stem or rows[0].get('finalized') is not True:
        raise ValueError(invalid_message)
    return rows[0]
