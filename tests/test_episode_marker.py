"""A finalized marker is shared across replay, STT and microphone recovery."""
from hashlib import sha256
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from legamer.dataset.replay import _read_marker, _read_marker_with_digest
from legamer.runtime.voice_capture import RecordingAudioSidecar
from legamer.tools.stt_batch import _marker
from test_step9g_voice_goals import FakeAudioSource


def test_episode_catalog_shares_parsed_bytes_and_tracks_marker_changes(tmp_path, monkeypatch):
    from legamer.dataset.episode_catalog import episode_catalog
    from legamer.dataset.replay import _episode_markers

    folder = tmp_path/'meta'/'episodes'
    folder.mkdir(parents=True)

    def write(eid, start, *, finalized=True):
        meta = dict(start_ns=start, split='train', session_epoch='session')
        pq.write_table(pa.Table.from_pylist([
            dict(episode_id=eid, finalized=finalized, meta_json=json.dumps(meta)),
        ]), folder/f'{eid}.parquet')

    write('b', 20)
    write('a', 10)
    original = pq.read_table
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(pq, 'read_table', counted)
    first = list(_episode_markers(tmp_path))
    assert [eid for eid, _ in first] == ['a', 'b']
    assert len(calls) == 2
    assert list(_episode_markers(tmp_path)) == first
    assert list(_episode_markers(tmp_path, with_digest=True)) == [
        (eid, (row, sha256((folder/f'{eid}.parquet').read_bytes()).hexdigest()))
        for eid, row in first
    ]
    with episode_catalog(tmp_path) as catalogue:
        assert _marker(tmp_path, 'a', catalog=catalogue)['start_ns'] == 10
    assert len(calls) == 2

    (folder/'a.parquet').unlink()
    write('b', 21)
    write('c', 22)
    assert [(eid, json.loads(row['meta_json'])['start_ns']) for eid, row in _episode_markers(tmp_path)] == [
        ('b', 21), ('c', 22),
    ]
    assert len(calls) == 4
    write('b', 21, finalized=False)
    with pytest.raises(ValueError, match='invalid episode commit marker'):
        list(_episode_markers(tmp_path, with_digest=True))


def test_local_catalog_revision_hit_rechecks_same_stat_rewrite(tmp_path, monkeypatch):
    from contextlib import closing
    import os
    from pathlib import Path
    import sqlite3
    from legamer.dataset.replay import _episode_markers
    from legamer.tools.stt_model_hash import _on_local_ntfs

    if not _on_local_ntfs(tmp_path):
        pytest.skip('revision shortcut requires fixed Windows NTFS')
    folder = tmp_path/'meta/episodes'
    folder.mkdir(parents=True)
    marker = folder/'sample.parquet'

    def write(tag):
        pq.write_table(pa.Table.from_pylist([
            dict(episode_id='sample', finalized=True, meta_json=tag, padding='x' * (256 * 1024)),
        ]), marker, compression=None)

    write('aaa')
    original = list(_episode_markers(tmp_path))
    assert original[0][1]['meta_json'] == 'aaa'
    read_bytes = Path.read_bytes
    reads = []

    def counted(path):
        if path == marker:
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, 'read_bytes', counted)
    assert list(_episode_markers(tmp_path)) == original and not reads

    old = marker.stat()
    write('bbb')
    os.utime(marker, ns=(old.st_atime_ns, old.st_mtime_ns))
    current = marker.stat()
    assert (old.st_ino, old.st_size, old.st_mtime_ns) == (current.st_ino, current.st_size, current.st_mtime_ns)
    modified = list(_episode_markers(tmp_path))
    assert modified[0][1]['meta_json'] == 'bbb' and reads == [marker]
    assert list(_episode_markers(tmp_path)) == modified and reads == [marker]

    with closing(sqlite3.connect(tmp_path/'meta/.episode-catalog.sqlite3')) as db, db:
        db.execute("UPDATE markers_v1 SET digest=x'00'")
    assert list(_episode_markers(tmp_path)) == modified and reads == [marker, marker]
    marker.unlink()
    assert list(_episode_markers(tmp_path)) == []


def test_video_reuse_catalog_keeps_first_valid_candidate_and_refreshes_marker(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset.video_import import _previous_cfr_videos

    markers = tmp_path/'meta/episodes'
    markers.mkdir(parents=True)
    (tmp_path/'videos/screen').mkdir(parents=True)

    def write(eid, key, *, finalized=True):
        relative = f'videos/screen/{eid}.mp4'
        frames = f'frames/screen/{eid}.parquet'
        video = tmp_path/relative
        video.touch()
        pq.write_table(pa.Table.from_pylist([dict(
            episode_id=eid, finalized=finalized, source_kind='video_import', video_key=key,
            verifier='v1', assets_json=json.dumps({relative: eid, frames: 'frames-'+eid}),
        )]), markers/f'{eid}.parquet')
        return video, eid, 'v1', frames, 'frames-'+eid

    b = write('b', 'shared')
    a = write('a', 'shared')
    z = write('z', 'other')
    parse = pq.read_table
    parses = []

    def lookup():
        return list(_previous_cfr_videos(tmp_path, 'video_key', ('video_import',),
                                         verification_field='verifier').items())

    def counted(*args, **kwargs):
        parses.append(1)
        return parse(*args, **kwargs)

    monkeypatch.setattr(pq, 'read_table', counted)
    assert lookup() == [('shared', a), ('other', z)] and len(parses) == 3
    assert lookup() == [('shared', a), ('other', z)] and len(parses) == 3
    with closing(sqlite3.connect(tmp_path/'meta/.episode-catalog.sqlite3')) as db, db:
        db.execute("UPDATE markers_v1 SET payload=x'00' WHERE episode='b'")
    write('a', 'shared', finalized=False)
    assert lookup() == [('shared', b), ('other', z)] and len(parses) == 5


@pytest.mark.parametrize('invalid', ('extra_row', 'episode_id', 'finalized'))
def test_malformed_marker_rejected_before_audio_export(tmp_path, invalid):
    path = tmp_path / 'meta/episodes/clip.parquet'
    path.parent.mkdir(parents=True)
    row = dict(episode_id='clip', finalized=True, meta_json=json.dumps(dict(start_ns=500_000_000, end_ns=1_000_000_000)))
    rows = {
        'extra_row': [row, row],
        'episode_id': [dict(row, episode_id='different')],
        'finalized': [dict(row, finalized=False)],
    }[invalid]
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match='invalid episode commit marker'):
        _read_marker(path)
    with pytest.raises(ValueError, match='invalid committed episode marker'):
        _marker(tmp_path, 'clip')
    assert _marker(tmp_path, 'clip', dry_run=True) is None
    audio = RecordingAudioSidecar(FakeAudioSource(), spool_dir=tmp_path/'spool', clock=lambda: 0, background=False)
    try:
        audio.pump()
        with pytest.raises(ValueError, match='invalid episode commit marker'):
            audio.commit(tmp_path, 'clip', replay=True)
        assert not (tmp_path / 'audio').exists()
        assert audio.path.is_file()

        pq.write_table(pa.Table.from_pylist([row]), path)
        assert _read_marker_with_digest(path)[0] == row
        assert _marker(tmp_path, 'clip') == json.loads(row['meta_json'])
        dest = audio.commit(tmp_path, 'clip', replay=True)
        result = json.loads(dest.with_suffix('.json').read_text(encoding='utf-8'))
        assert (result['audio_start_ns'], result['frames']) == (500_000_000, 8000)
    finally:
        audio.discard()
