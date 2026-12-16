from hashlib import sha256

from legamer.dataset.staging_asset_cache import archive_stamp, staging_asset_cache


def test_staging_asset_eviction_preserves_other_aliases_and_rolls_back_failed_admissions(tmp_path):
    database = tmp_path/'assets.sqlite3'
    output = tmp_path/'staged'
    aliases = {}
    for name, data in (('first', b'AAA'), ('also-first', b'AAA'), ('second', b'BBBB'), ('new', b'CCCCC'),
                       ('bad', b'invalid'), ('oversize', b'x'*11)):
        path = tmp_path/name
        path.write_bytes(data)
        aliases[name] = (path, archive_stamp(path), {'sha256': sha256(data).hexdigest(), 'size': len(data)})

    def store(cache, name, *, expected=None, copied=None):
        source, stamp, proof = aliases[name]
        return cache.remember(source, stamp, expected or proof, copied or source)

    def restore(cache, name):
        return cache.restore(*aliases[name], output)

    with staging_asset_cache(database, 10) as cache:
        assert all(store(cache, name) for name in ('first', 'also-first', 'second'))
        modified = database.stat().st_mtime_ns
        assert restore(cache, 'first') and output.read_bytes() == b'AAA'
        assert store(cache, 'first')
        assert database.stat().st_mtime_ns == modified
        assert not store(cache, 'bad', expected={'sha256': '0'*64, 'size': 7})
        assert not store(cache, 'new', copied=tmp_path/'absent')
        assert not store(cache, 'oversize')
        assert all(restore(cache, name) for name in ('first', 'also-first', 'second'))
        assert cache.db.execute('SELECT used_bytes FROM stage_usage_v1').fetchone() == (7,)

        assert store(cache, 'new')
        for name in ('first', 'also-first'):
            assert not restore(cache, name)
            assert aliases[name][0].read_bytes() == b'AAA'
        assert restore(cache, 'second') and output.read_bytes() == b'BBBB'
        assert restore(cache, 'new') and output.read_bytes() == b'CCCCC'
        assert cache.db.execute('SELECT used_bytes FROM stage_usage_v1').fetchone() == (9,)
        old_key = aliases['first'][2]['sha256']
        for table in ('stage_object_v1', 'stage_chunk_v1', 'stage_source_v1'):
            assert cache.db.execute(f'SELECT 1 FROM {table} WHERE sha=?', (old_key,)).fetchone() is None
    with staging_asset_cache(database, 5) as cache:
        assert not restore(cache, 'second')
        assert restore(cache, 'new')
        assert cache.db.execute('SELECT used_bytes FROM stage_usage_v1').fetchone() == (5,)


def test_lowered_staging_budget_reclaims_main_database_when_needed(tmp_path):
    import sqlite3
    from contextlib import closing

    database = tmp_path/'assets.sqlite3'
    source = tmp_path/'recording'
    data = b'x' * (2 * 1024**2)
    source.write_bytes(data)
    proof = {'sha256': sha256(data).hexdigest(), 'size': len(data)}
    with staging_asset_cache(database, len(data)) as cache:
        assert cache.remember(source, archive_stamp(source), proof, source)
    assert database.stat().st_size > 1024**2
    with staging_asset_cache(database, 0) as cache:
        assert cache is None
    assert database.stat().st_size <= 1024**2
    with closing(sqlite3.connect(database)) as db:
        assert all(db.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,)
                   for table in ('stage_object_v1', 'stage_chunk_v1', 'stage_source_v1'))
    stamp = database.stat().st_mtime_ns
    with staging_asset_cache(database, 0) as cache:
        assert cache is None
    assert database.stat().st_mtime_ns == stamp
    assert source.read_bytes() == data
