from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sqlite3
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from legamer.dataset import episode_rgb_stats, replay, teacher_response_cache
from legamer.dataset import voice_goals
from legamer.runtime import voice_override


_SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


def test_inventory_counts_sidecars_and_overlapping_roots_without_writes(tmp_path):
    owned = tmp_path / 'teacher.sqlite'
    unrelated = tmp_path / 'other.sqlite'
    with closing(sqlite3.connect(unrelated)) as db:
        db.execute('CREATE TABLE user_data (value)')
    cache_dir = tmp_path / '.replay-frame-cache'
    cache_dir.mkdir()
    arrow = cache_dir / 'one.arrow'
    arrow.write_bytes(b'arrow')
    inventory = runpy.run_path(str(_SCRIPTS / 'cache_inventory.py'))['inventory']
    with closing(sqlite3.connect(owned)) as db:
        db.execute('CREATE TABLE responses_v1 (payload)')
        db.commit()
        db.execute('PRAGMA journal_mode=WAL')
        with db:
            db.execute('INSERT INTO responses_v1 VALUES (1)')
        files = [path for path in tmp_path.iterdir() if path.is_file()]
        before = {path: (path.stat().st_mtime_ns, path.stat().st_size) for path in files}
        report = inventory([tmp_path, cache_dir, owned])
        assert not report['errors']
        rows = {row['path']: row for row in report['entries']}
        assert rows[str(owned)]['files'] == 3
        assert rows[str(cache_dir)]['files'] == 1
        assert report['total_bytes'] == arrow.stat().st_size + sum(
            size for path, (_, size) in before.items() if path != unrelated)
        assert all(row['latest_modified_utc'].endswith('+00:00') for row in rows.values())
        assert before == {path: (path.stat().st_mtime_ns, path.stat().st_size) for path in files}
    renamed = owned.with_suffix('')
    owned.rename(renamed)
    assert {row['path'] for row in inventory([tmp_path, renamed])['entries']} == {
        str(cache_dir), str(renamed),
    }

    active = tmp_path / 'active.sqlite'
    with closing(sqlite3.connect(active)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA wal_autocheckpoint=0')
        with db:
            db.execute('CREATE TABLE responses_v1 (payload)')
        report = inventory([tmp_path])
        assert report['unclassified'][0]['path'] == str(active)
        assert report['unclassified'][0]['files'] == 3
        assert report['unclassified_bytes'] > active.stat().st_size
        assert all(row['path'] != str(active) for row in report['entries'])
        assert not report['errors']


def test_voice_cache_reuses_hit_and_blocks_full_miss_before_upload(tmp_path, monkeypatch, capsys):
    path = tmp_path / 'voice.sqlite'
    cache_type = teacher_response_cache.TeacherResponseCache
    cache = cache_type(path, 'test', namespace='voice-goal-http-stt-v1')
    url = 'http://127.0.0.1:1234/stt'
    fragments = [dict(start=.1, end=.3, text='go')]
    key = cache.request_key(url, 'multipart', 'wav', sha256(b'wav').hexdigest())
    cache.write(key, dict(segments=fragments, sha256=cache.request_key(key, fragments)))
    ceiling = path.stat().st_size
    monkeypatch.setattr(teacher_response_cache, 'TeacherResponseCache',
                        lambda path, revision, *, namespace, max_bytes:
                        cache_type(path, revision, namespace=namespace, max_bytes=ceiling))
    monkeypatch.setattr(replay, 'ReplayEnv', lambda *_: SimpleNamespace(meta=SimpleNamespace(start_ns=0)))
    writes = []
    monkeypatch.setattr(voice_goals, 'write_episode_goals', lambda *args, **kwargs: writes.append(args) or path)
    monkeypatch.setattr(voice_override.HttpTranscriptProvider, '_transcribe_audio',
                        lambda *_: pytest.fail('Full cache must not cause an upload'))
    monkeypatch.setattr(sys, 'argv', ['align_voice_goals', '--dataset-root', str(tmp_path / 'dataset'),
                                    '--episode-id', 'ep', '--wav', str(tmp_path / 'audio.wav'),
                                    '--stt-url', url, '--stt-cache', str(path), '--stt-revision', 'test'])
    main = runpy.run_path(str(_SCRIPTS / 'align_voice_goals.py'))['main']
    monkeypatch.setattr(voice_override, 'read_stt_audio', lambda _: (b'wav', 'wav'))
    assert main() is None
    hit = json.loads(capsys.readouterr().out)
    assert hit['stt_cache_hit'] and hit['stt_cache']['bytes'] == ceiling
    monkeypatch.setattr(voice_override, 'read_stt_audio', lambda _: (b'changed', 'wav'))
    assert main() == 2
    failure = json.loads(capsys.readouterr().out)
    assert failure['status'] == 'response_cache_blocked' and failure['stt_cache']['blocked']
    assert path.stat().st_size == ceiling and len(writes) == 1


def test_episode_caches_prune_only_after_complete_marker_scan(tmp_path):
    folder = tmp_path / 'meta' / 'episodes'
    folder.mkdir(parents=True)
    for name in ('a', 'b'):
        pq.write_table(pa.Table.from_pylist([dict(episode_id=name, finalized=True, meta_json='{}')]),
                       folder / f'{name}.parquet')

    def cached_ids(name, table):
        with closing(sqlite3.connect(folder.parent / name)) as db:
            return {eid for eid, in db.execute(f'SELECT episode FROM {table}')}

    assert replay.list_episodes(tmp_path) == ['a', 'b']
    with episode_rgb_stats.episode_rgb_stats_cache(tmp_path) as cache:
        cache.store('a', b'key', b'stats')
        cache.store('b', b'key', b'stats')
    (folder / 'b.parquet').unlink()
    catalogue = ('.episode-catalog.sqlite3', 'markers_v1')
    rgb = ('.episode-rgb-stats.sqlite3', 'rgb_v1')
    with closing(replay._episode_markers(tmp_path)) as markers:
        assert next(markers)[0] == 'a'
    with pytest.raises(ValueError, match='interrupted'), episode_rgb_stats.episode_rgb_stats_cache(tmp_path):
        raise ValueError('interrupted')
    unavailable = folder.with_name('episodes-unavailable')
    folder.rename(unavailable)
    try:
        assert replay.list_episodes(tmp_path) == []
        with episode_rgb_stats.episode_rgb_stats_cache(tmp_path):
            pass
    finally:
        unavailable.rename(folder)
    assert cached_ids(*catalogue) == cached_ids(*rgb) == {'a', 'b'}
    assert replay.list_episodes(tmp_path) == ['a']
    with episode_rgb_stats.episode_rgb_stats_cache(tmp_path):
        pass
    assert cached_ids(*catalogue) == cached_ids(*rgb) == {'a'}
    assert (folder / 'a.parquet').is_file()
