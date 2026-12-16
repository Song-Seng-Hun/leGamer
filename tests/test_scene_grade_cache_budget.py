from contextlib import closing
import hashlib
import sqlite3

import numpy as np

from legamer.adapters import grade_embedding_cache as grading
from legamer.dataset import aligned_label_cache as maintenance
from legamer.dataset import dialogue_context as scene


def test_scene_pressure_preserves_newest_and_does_not_touch_identical_or_other_tables(tmp_path, monkeypatch):
    budget = 96 * 1024
    monkeypatch.setattr(scene, '_SCENE_CACHE_BYTES', budget)
    path = tmp_path/'scene.sqlite3'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE responses_v1 (key TEXT PRIMARY KEY, payload TEXT)')
        db.execute('INSERT INTO responses_v1 VALUES (?, ?)', ('verified_reply', 'retained'))
    for i in range(40):
        payload = bytes([i])*6000
        digest = hashlib.sha256(payload).hexdigest()
        scene._write_scene_rows(path, [(str(i), payload, digest)])
    assert path.stat().st_size <= budget
    with scene._scene_cache_rows(path) as read:
        assert read('0') is None
        assert read('39') == (payload, digest)
    stamp = path.stat().st_mtime_ns
    scene._write_scene_rows(path, [('39', payload, digest)])
    assert path.stat().st_mtime_ns == stamp
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT * FROM responses_v1').fetchall() == [('verified_reply', 'retained')]


def test_grading_directory_prunes_only_matrix_cache_files_and_rebuilds_old_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(grading, '_FOLDER_BYTES', 9000)
    monkeypatch.setattr(grading, '_FOLDER_ENTRIES', 4)
    monkeypatch.setattr(maintenance, '_RECHECK_WRITES', 1)
    folder = tmp_path/'.grade-embeddings'
    folder.mkdir()
    feedback = folder/'original-feedback.parquet'
    feedback.write_bytes(b'preserve')
    other = tmp_path/'original-video.bin'
    other.write_bytes(b'original')
    dtype = np.dtype('<f4')
    for index in range(12):
        matrix = np.full((100, 5), index, dtype=dtype)
        key = bytes([index])*32
        grading._write_matrix(folder/f'{index:02}.bin', key, matrix)
    files = tuple(folder.glob('*.bin'))
    assert len(files) <= 4 and sum(path.stat().st_size for path in files) <= 9000
    current = folder/'11.bin'
    stamp = current.stat().st_mtime_ns
    np.testing.assert_array_equal(grading._read_matrix(current, key, 100, dtype), matrix)
    assert current.stat().st_mtime_ns == stamp
    evicted = folder/'00.bin'
    old_key = bytes(32)
    assert grading._read_matrix(evicted, old_key, 100, dtype) is None
    grading._write_matrix(evicted, old_key, np.zeros_like(matrix))
    np.testing.assert_array_equal(grading._read_matrix(evicted, old_key, 100, dtype), np.zeros_like(matrix))
    assert other.read_bytes() == b'original' and feedback.read_bytes() == b'preserve'
