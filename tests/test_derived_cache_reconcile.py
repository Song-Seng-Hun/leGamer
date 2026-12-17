from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import sqlite3

import pytest

from legamer.adapters import idm_prediction_cache as prediction
from legamer.core.action import ActionStep
from legamer.dataset import aligned_label_cache, speech_fill, staging_index


def test_prediction_directory_pressure_prunes_only_owned_dbs_and_large_episode_still_yields(tmp_path, monkeypatch):
    folder = tmp_path/'.idm-predictions'
    folder.mkdir()
    other = folder/'user.sqlite3'
    other.write_bytes(b'preserve')
    original = tmp_path/'recorded.mp4'
    original.write_bytes(b'original')
    monkeypatch.setattr(prediction, '_FOLDER_FILES', 2)
    monkeypatch.setattr(prediction, '_FOLDER_BYTES', 96 * 1024)
    monkeypatch.setattr(aligned_label_cache, '_RECHECK_WRITES', 1)
    rows = [(i, ActionStep(str(i), i*50), .75, 1) for i in range(10)]
    for eid in ('old', 'second', 'third', 'latest'):
        assert list(prediction.cached_predictions(folder, original, eid, eid, lambda: (row for row in rows))) == rows
    assert not prediction.prediction_cache_path(folder, original, 'old').exists()

    def fail_on_hit():
        raise AssertionError('latest predictions should be retained')

    assert list(prediction.cached_predictions(folder, original, 'latest', 'latest', fail_on_hit)) == rows
    assert other.read_bytes() == b'preserve' and original.read_bytes() == b'original'
    monkeypatch.setattr(prediction, '_DATABASE_BYTES', 16 * 1024)
    large = [(i, ActionStep(str(i), i*50), .75, 1) for i in range(400)]
    assert list(prediction.cached_predictions(folder, original, 'large', 'large', lambda: (row for row in large))) == large
    assert not prediction.prediction_cache_path(folder, original, 'large').exists()


def test_speech_fill_prunes_window_after_plan_acceptance(tmp_path, monkeypatch):
    folder = tmp_path/'speech_fill'
    folder.mkdir()
    path = folder/'.context-evidence.sqlite3'
    payload = b'[]'
    key = b'k'*32
    check = sha256(key+payload).digest()
    speech_fill._write_receipts(path, {'removed': b'r', 'current': b'c'},
                               [(epoch, key, payload, check) for epoch in ('removed', 'current')])

    def derive(root, seed, policy, *, context_receipts=None, **kwargs):
        if context_receipts is not None:
            context_receipts.pop('removed', None)
        return {'session_epochs': ['current']}

    monkeypatch.setattr(speech_fill, '_derive', derive)
    plan_path = speech_fill._path(tmp_path)
    plan_path.write_text(json.dumps({'session_epochs': ['removed', 'current']}), encoding='utf-8')
    before = plan_path.read_bytes()
    assert speech_fill.build_speech_fill_plan(tmp_path, dry_run=True) == {'session_epochs': ['current']}
    with pytest.raises(ValueError, match='mismatch'):
        speech_fill.build_speech_fill_plan(tmp_path)
    assert plan_path.read_bytes() == before
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM window_receipts_v1').fetchone() == (2,)
    speech_fill.build_speech_fill_plan(tmp_path, overwrite=True)
    with closing(sqlite3.connect(path)) as db:
        for table in ('context_receipts_v1', 'window_receipts_v1'):
            assert db.execute(f'SELECT epoch FROM {table}').fetchall() == [('current',)]
    stamp = path.stat().st_mtime_ns
    speech_fill.build_speech_fill_plan(tmp_path)
    assert path.stat().st_mtime_ns == stamp


def test_staging_prunes_only_strictly_observed_game_inventory(tmp_path, monkeypatch):
    game, other = (tmp_path/name for name in ('game', 'other'))

    def folder(root):
        return root/'meta'/'episodes'

    for root in (game, other):
        folder(root).mkdir(parents=True)
        (folder(root)/'current.parquet').write_bytes(b'original marker')

    with staging_index.staging_index(tmp_path) as cache:
        for root in (game, other):
            with cache.db:
                for eid in ('current', 'deleted'):
                    cache.db.execute('INSERT INTO durations_v1 VALUES (?,?,?,?,?)', (str(root), eid, 'sha', 'stamp', 9))
                    cache.db.execute('INSERT INTO markers_v1 VALUES (?,?,?,?)',
                                     (str(folder(root)/f'{eid}.parquet'), b'x', b'y', b'z'))

    actual_scan = staging_index.os.scandir

    def blocked(path):
        if Path(path) == folder(game):
            raise OSError('simulated network failure')
        return actual_scan(path)

    with monkeypatch.context() as scoped:
        scoped.setattr(staging_index.os, 'scandir', blocked)
        with staging_index.staging_index(tmp_path) as cache:
            cache.observe_episode_inventory(game, {'current'})
    with staging_index.staging_index(tmp_path) as cache:
        assert cache.db.execute('SELECT count(*) FROM durations_v1').fetchone() == (4,)
        cache.observe_episode_inventory(game, set())  # incomplete initial listing
    with staging_index.staging_index(tmp_path) as cache:
        assert cache.db.execute('SELECT count(*) FROM durations_v1').fetchone() == (4,)
        cache.observe_episode_inventory(game, {'current'})
    with staging_index.staging_index(tmp_path) as cache:
        assert cache.db.execute('SELECT root, episode FROM durations_v1 ORDER BY root, episode').fetchall() == [
            (str(game), 'current'), (str(other), 'current'), (str(other), 'deleted'),
        ]
        assert cache.db.execute('SELECT episode FROM markers_v1 WHERE episode=?',
                                (str(folder(game)/'deleted.parquet'),)).fetchone() is None
    assert (folder(game)/'current.parquet').read_bytes() == b'original marker'


def test_staging_discovery_reconciles_existing_empty_game_before_refusing_empty_cohort(tmp_path):
    from legamer.dataset.staging import stage_from_archive

    source = tmp_path/'archive'
    empty, unavailable = (source/name for name in ('empty', 'unavailable'))
    (empty/'meta'/'episodes').mkdir(parents=True)
    (unavailable/'meta').mkdir(parents=True)
    with staging_index.staging_index(tmp_path) as cache:
        for game in (empty, unavailable):
            cache.db.execute('INSERT INTO durations_v1 VALUES (?,?,?,?,?)',
                             (str(game), 'deleted', 'sha', 'stamp', 9))
            cache.db.execute('INSERT INTO markers_v1 VALUES (?,?,?,?)',
                             (str(game/'meta'/'episodes'/'deleted.parquet'), b'x', b'y', b'z'))
        cache.db.commit()
    with pytest.raises(ValueError, match='no committed games'):
        stage_from_archive(source, tmp_path/'cohort')
    with staging_index.staging_index(tmp_path) as cache:
        assert cache.db.execute('SELECT root FROM durations_v1').fetchall() == [(str(unavailable),)]
        assert cache.db.execute('SELECT episode FROM markers_v1').fetchall() == [
            (str(unavailable/'meta'/'episodes'/'deleted.parquet'),)]


def test_staging_caps_cached_rows_across_moved_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(staging_index, '_MAX_EPISODE_CACHE_ROWS', 2)
    for name in ('oldest', 'old', 'current'):
        root = tmp_path/name
        folder = root/'meta'/'episodes'
        folder.mkdir(parents=True)
        marker = folder/'episode.parquet'
        marker.write_bytes(b'original marker')
        with staging_index.staging_index(tmp_path) as cache, cache.db:
            cache.db.execute('INSERT INTO durations_v1 VALUES (?,?,?,?,?)',
                             (str(root), 'episode', 'sha', 'stamp', 9))
            cache.db.execute('INSERT INTO markers_v1 VALUES (?,?,?,?)',
                             (str(marker), b'x', b'y', b'z'))
            cache.observe_episode_inventory(root, {'episode'})
    with staging_index.staging_index(tmp_path) as cache:
        assert cache.db.execute('SELECT root FROM durations_v1 ORDER BY rowid').fetchall() == [
            (str(tmp_path/'old'),), (str(tmp_path/'current'),),
        ]
        assert cache.db.execute('SELECT episode FROM markers_v1 ORDER BY rowid').fetchall() == [
            (str(tmp_path/name/'meta'/'episodes'/'episode.parquet'),) for name in ('old', 'current')
        ]
    assert (tmp_path/'oldest'/'meta'/'episodes'/'episode.parquet').read_bytes() == b'original marker'


@pytest.mark.parametrize('prefix', ['labels-', 'grade-'])
def test_cache_writers_remove_only_old_owned_temporary_files(tmp_path, prefix):
    import os
    import time

    folder = tmp_path/'cache'
    folder.mkdir()
    names = [prefix+'abcdefgh.tmp', prefix+'12345678.tmp', 'foreign-abcdefgh.tmp',
             prefix+'keep-this-note.tmp']
    paths = [folder/name for name in names]
    for path in paths:
        path.write_bytes(b'temporary')
    old = time.time() - 48 * 3600
    for path in (paths[0], *paths[2:]):
        os.utime(path, (old, old))
    if prefix == 'labels-':
        import pyarrow as pa

        aligned_label_cache.load_or_compile(folder, 'current', b'a'*32,
                                            lambda: pa.table({'value': [1]}))
        assert (folder/'current.arrow').is_file()
    else:
        import numpy as np
        from legamer.adapters.grade_embedding_cache import _write_matrix

        _write_matrix(folder/'current.bin', b'a'*32, np.ones((1, 1), dtype=np.float32))
        assert (folder/'current.bin').is_file()
    assert not paths[0].exists()
    assert all(path.read_bytes() == b'temporary' for path in paths[1:])
