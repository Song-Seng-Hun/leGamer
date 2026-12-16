from contextlib import closing
from hashlib import sha256
import sqlite3

import numpy as np

from legamer.adapters import idm_feature_cache as idm
from legamer.adapters import rl_score_cache as rl
from legamer.tools import stt_model_hash as hashes


def test_idm_feature_pressure_admits_new_results_and_avoids_identical_rewrite(tmp_path, monkeypatch):
    path = tmp_path/'idm.sqlite3'
    budget = 96 * 1024
    monkeypatch.setattr(idm, '_CACHE_BYTES', budget)
    cache = idm.FrozenIDMFeatures(path)
    for index in range(120):
        key = index.to_bytes(32, 'big')
        name = '<f4'
        payload = np.full((1, 3, 320), index, dtype=name).tobytes()
        row = (key, name, payload, sha256(key + name.encode() + payload).digest())
        cache._write_many((row,))
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT payload FROM idm_frozen_features_v1 WHERE key=?', (key,)).fetchone() == (payload,)
        assert db.execute('SELECT 1 FROM idm_frozen_features_v1 WHERE key=?', (bytes(32),)).fetchone() is None
    assert path.stat().st_size <= budget
    stamp = path.stat().st_mtime_ns
    cache._write_many((row,))
    assert path.stat().st_mtime_ns == stamp


def test_rl_cpu_environment_ignores_ui_changes_only(tmp_path, monkeypatch):
    from pathlib import Path
    from legamer.adapters.hnets import HierarchicalHNetLM

    package = tmp_path/'legamer'
    ui = package/'ui'
    adapter = package/'adapters'
    other = tmp_path/'hnets'
    for folder in (ui, adapter, other):
        folder.mkdir(parents=True)
    presentation = ui/'tray.py'
    scoring = adapter/'policy.py'
    model = other/'model.py'
    for path in (presentation, scoring, model):
        path.write_bytes(b'version-1')
    monkeypatch.setattr(rl, '__file__', str(adapter/'rl_score_cache.py'))
    monkeypatch.setattr(rl, 'getfile', lambda _: str(model))
    try:
        before = rl.cpu_model_environment(('test',), HierarchicalHNetLM)
        presentation.write_bytes(b'version-2')
        assert rl.cpu_model_environment(('test',), HierarchicalHNetLM) == before
        scoring.write_bytes(b'version-2')
        changed = rl.cpu_model_environment(('test',), HierarchicalHNetLM)
        assert changed != before
        model.write_bytes(b'version-2')
        assert rl.cpu_model_environment(('test',), HierarchicalHNetLM) != changed
    finally:
        assert Path(rl.__file__).parent == adapter


def test_rl_advantage_and_score_pressure_preserve_recent_and_oversized_db_hits(tmp_path, monkeypatch):
    path = tmp_path/'scores.sqlite3'
    budget = 96 * 1024
    monkeypatch.setattr(rl, '_CACHE_BYTES', budget)
    with rl.frozen_score_cache(path) as cache:
        for i in range(600):
            key = b'score' + i.to_bytes(32, 'big')
            cache.store_point(key, float(i))
        for i in range(40):
            advantage_key = b'adv' + i.to_bytes(32, 'big')
            values = np.full(1000, i, dtype=np.float32)
            cache.write_advantages(advantage_key, values)
        np.testing.assert_array_equal(cache.read_advantages(advantage_key, len(values)), values)
        assert cache.read_advantages(b'adv'+bytes(32), len(values)) is None
        cache.store_point(key, 599.)
        stamp = path.stat().st_mtime_ns
        assert cache.read(key) == 599.
        cache.store_point(key, 599.)
        cache.write_advantages(advantage_key, values)
        assert path.stat().st_mtime_ns == stamp
    assert path.stat().st_size <= budget

    content = path.read_bytes()
    with rl.frozen_score_cache(path, max_bytes=4096) as cache:
        assert cache.read(key) == 599.
        cache.store_point(b'over-limit', .5)
        assert cache.read(b'over-limit') is None
    assert path.read_bytes() == content


def test_digest_pressure_rehashes_evicted_files_and_keeps_native_stamp_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(hashes, '_HASH_CACHE_BYTES', 48 * 1024)
    monkeypatch.setattr(hashes, '_on_local_ntfs', lambda path: True)
    db = 'hashes.sqlite3'
    folder = tmp_path/'cache'
    original = hashes.file_sha256
    computed = []

    def count(path):
        computed.append(path)
        return original(path)

    monkeypatch.setattr(hashes, 'file_sha256', count)
    with hashes.file_sha256_read_session(batch_writes=True) as digest:
        for i in range(230):
            media = tmp_path/(f'{i:04}'+'x'*80)
            data = f'bytes:{i}'.encode()
            media.write_bytes(data)
            assert digest(media, folder, database_name=db) == sha256(data).hexdigest()
    assert (folder/db).stat().st_size <= 48 * 1024
    computed.clear()
    stamp = (folder/db).stat().st_mtime_ns
    assert hashes.cached_file_sha256(media, folder, database_name=db) == sha256(data).hexdigest()
    assert not computed and (folder/db).stat().st_mtime_ns == stamp
    old = tmp_path/('0000'+'x'*80)
    assert hashes.cached_file_sha256(old, folder, database_name=db) == sha256(b'bytes:0').hexdigest()
    assert computed == [old]
    old.write_bytes(b'edited!')
    assert hashes.cached_file_sha256(old, folder, database_name=db) == sha256(b'edited!').hexdigest()
    assert computed == [old, old]
