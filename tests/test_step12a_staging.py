"""Disposable local archives only; no SMB, GPU or OS input resources."""
from pathlib import Path
import json
import os
import runpy
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from legamer.dataset.recorder import EpisodeRecorder, digest
from legamer.dataset.replay import list_episodes, ReplayEnv
from legamer.dataset.staging import archive_game_episodes, stage_from_archive, clean_staging
from legamer.dataset.mixed import MixedGameDataset
from legamer.dataset.window import LeGamerWindowDataset
from legamer.core.codec import Event
from legamer.envs.synthetic_ui import SyntheticUIEnv


@pytest.fixture
def cold_source(tmp_path):
    source=tmp_path/'source'
    for game,count in (('long_game',4),('short_game',1)):
        root=source/game
        for index in range(count):
            env=SyntheticUIEnv();env.reset(100+index,'train','click')
            with EpisodeRecorder(root,env,episode_id=f'ep{index}') as writer:
                writer.record_events((Event(10,'move',value=(2,1)),))
                writer.record_events((Event(110,'move',value=(2,1)),))
                writer.finalize()
            for folder,ext in (('feedback','parquet'),('goals','parquet'),('audio','wav'),('custom','json')):
                path=root/folder/f'ep{index}.{ext}';path.parent.mkdir(exist_ok=True)
                if ext=='parquet':
                    from legamer.dataset.recorder import write_table
                    write_table(path,[dict(episode_id=f'ep{index}',note='optional')])
                else:path.write_bytes(b'sidecar payload')
        pending=root/'.pending'/'not_committed';pending.mkdir(parents=True)
        (pending/'ep0.secret').write_text('not committed')
        (root/'ep0.part').write_text('partial')
    return source


def test_archive_bundle_idempotence_collision_and_verified_prune(cold_source, tmp_path, monkeypatch):
    from legamer.dataset import staging
    archive=tmp_path/'archive'
    result=archive_game_episodes(cold_source,archive)
    assert result['copied_episodes']==5 and result['pruned_episodes']==0
    assert not list(archive.rglob('*.part')) and not list(archive.rglob('.pending'))
    for game in ('long_game','short_game'):
        assert (archive/game/'custom/ep0.json').is_file()
        assert (archive/game/'audio/ep0.wav').is_file()
        assert ReplayEnv(archive/game,'ep0').validate()['frames_valid']
    with monkeypatch.context() as unchanged:
        def reject_write(*args, **kwargs):
            pytest.fail('unchanged archive metadata was encoded or written')

        unchanged.setattr(staging.pq, 'write_table', reject_write)
        unchanged.setattr(staging, '_put_bytes', reject_write)
        again = archive_game_episodes(cold_source, archive)
    assert again['skipped_episodes'] == 5 and again['copied_episodes'] == 0

    source_tasks = cold_source / 'long_game/meta/tasks.parquet'
    old_tasks = pq.read_table(source_tasks)
    additional = dict(old_tasks.to_pylist()[0], task_id='additional-task')
    pq.write_table(pa.Table.from_pylist([*old_tasks.to_pylist(), additional], schema=old_tasks.schema),
                   source_tasks)
    archive_game_episodes(cold_source, archive, games=['long_game'])
    assert pq.read_table(archive / 'long_game/meta/tasks.parquet').to_pylist() == [
        *old_tasks.to_pylist(), additional,
    ]
    target=archive/'long_game'/'custom/ep0.json';original=target.read_bytes();target.write_bytes(b'changed payload')
    with pytest.raises(ValueError,match='collision'):archive_game_episodes(cold_source,archive,prune_source=True)
    assert len(list_episodes(cold_source/'long_game'))==4
    target.write_bytes(original)
    from legamer.dataset.video_import import _receipt_checksum

    game_root = cold_source/'long_game'
    marker = 'meta/episodes/ep0.parquet'
    checksum = staging.digest(game_root/marker)

    def receipt(dirname, field, body, label, *, valid=True):
        key = _receipt_checksum(label)
        folder = game_root/dirname
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f'{key}.json'
        body = dict(body, key=key)
        path.write_text(json.dumps({field: body, 'sha256': _receipt_checksum(body) if valid else ''}),
                        encoding='utf8')
        return path

    distill = receipt('.distill-completed', 'record', dict(episode='ep0', files={marker: checksum}), 'distill')
    video = dict(result=dict(root=str(game_root), episodes=['ep0']), markers={'ep0': checksum})
    imported = receipt('meta/video-imports-v1', 'body', video, 'import')
    corrupt = receipt('meta/video-imports-v1', 'body', video, 'corrupt', valid=False)
    partial = dict(result=dict(root=str(game_root), episodes=['ep0', 'other']),
                   markers={'ep0': checksum, 'other': 'unknown'})
    incomplete = receipt('meta/video-imports-v1', 'body', partial, 'partial')
    archive_game_episodes(cold_source, archive, games=['long_game'])
    assert distill.is_file() and imported.is_file()
    pruned=archive_game_episodes(cold_source,archive,prune_source=True,verify_sha256=False)
    assert pruned['pruned_episodes']==5 and pruned['pruned_receipts']==2
    assert not distill.exists() and not imported.exists()
    assert corrupt.is_file() and incomplete.is_file()
    assert (cold_source/'long_game/meta/info.json').is_file()
    assert not list_episodes(cold_source/'long_game') and not (cold_source/'long_game/custom/ep0.json').exists()
    assert (cold_source/'long_game/.pending/not_committed/ep0.secret').is_file()


def test_stage_reuses_large_task_metadata_with_source_and_payload_validation(cold_source, tmp_path, monkeypatch):
    from contextlib import closing
    from hashlib import sha256
    import sqlite3
    from legamer.dataset import staging

    archive = tmp_path/'archive'
    game = 'short_game'
    archive_game_episodes(cold_source, archive, games=[game])
    source = archive/game/'meta/tasks.parquet'
    tasks = pa.table({
        'task_id': [sha256(str(i).encode()).hexdigest() for i in range(1800)],
        'goal_text': ['같은 명령'] * 1800,
    }).replace_schema_metadata({b'fixture': b'kept'})
    pq.write_table(tasks, source, compression='snappy')

    def run(name):
        output = tmp_path/name
        result = stage_from_archive(archive, output, games=[game], seed=9)
        return result, (output/game/'meta/tasks.parquet').read_bytes()

    expected = staging._metadata(archive/game)['meta/tasks.parquet']
    first, payload = run('first-stage')
    assert payload == expected and pq.read_table(pa.BufferReader(payload)).equals(tasks, check_metadata=True)
    with monkeypatch.context() as scoped:
        def reject_encode(*args):
            pytest.fail('a validated task cache hit should not recompress the Parquet')

        scoped.setattr(staging, '_encode_task_source', reject_encode)
        again, hit = run('warm-stage')
    assert hit == expected and again['games'] == first['games']
    assert again['total_bytes'] == first['total_bytes']

    with closing(sqlite3.connect(tmp_path/'.legamer-stage-index.sqlite3')) as db, db:
        db.execute("UPDATE task_metadata_v1 SET payload=x'00'")
    _, repaired = run('repaired-stage')
    assert repaired == expected

    # Same-length source with a deliberately restored modification time.
    saved = source.stat()
    revised = tasks.set_column(1, 'goal_text', pa.array(['다른 명령'] * len(tasks)))
    pq.write_table(revised, source, compression='snappy')
    assert source.stat().st_size == saved.st_size
    os.utime(source, ns=(saved.st_atime_ns, saved.st_mtime_ns))
    _, actual = run('changed-stage')
    assert pq.read_table(pa.BufferReader(actual)).equals(revised, check_metadata=True)


def test_archive_resume_reuses_local_hashes_and_rejects_changes(cold_source, tmp_path, monkeypatch):
    from legamer.dataset import staging, video_digests
    from legamer.tools import stt_model_hash

    archive = tmp_path/'archive'
    game = 'short_game'
    relative = 'videos/screen/ep0.mp4'
    source_video = cold_source/game/relative
    target_video = archive/game/relative
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(staging, '_MIN_CACHED_OUTPUT_BYTES', 0)
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    archive_game_episodes(cold_source, archive, games=[game])
    read_paths = []

    def track(hash_file):
        def read(path):
            if path in (source_video, target_video):
                read_paths.append(path)
            return hash_file(path)
        return read

    monkeypatch.setattr(staging, 'digest', track(staging.digest))
    monkeypatch.setattr(stt_model_hash, 'file_sha256', track(stt_model_hash.file_sha256))
    monkeypatch.setattr(video_digests, 'file_sha256', track(video_digests.file_sha256))
    assert archive_game_episodes(cold_source, archive, games=[game])['skipped_episodes'] == 1
    target_marker = archive/game/'meta/episodes/ep0.parquet'
    original_marker = target_marker.read_bytes()
    target_marker.rename(tmp_path/'simulated-missing-marker.parquet')
    read_paths.clear()
    assert archive_game_episodes(cold_source, archive, games=[game])['copied_episodes'] == 1
    assert target_marker.read_bytes() == original_marker
    if stt_model_hash._on_local_ntfs(source_video):
        assert source_video not in read_paths
    else:
        assert source_video in read_paths
    if stt_model_hash._on_local_ntfs(target_video):
        assert target_video not in read_paths

    source_stamp = source_video.stat()
    original = source_video.read_bytes()
    source_video.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    os.utime(source_video, ns=(source_stamp.st_atime_ns, source_stamp.st_mtime_ns))
    assert (source_video.stat().st_size, source_video.stat().st_mtime_ns) == (source_stamp.st_size, source_stamp.st_mtime_ns)
    for prune in (False, True):
        read_paths.clear()
        with pytest.raises(ValueError, match='source asset checksum/ownership mismatch'):
            archive_game_episodes(cold_source, archive, games=[game], prune_source=prune)
        assert source_video in read_paths and target_marker.read_bytes() == original_marker
    source_video.write_bytes(original)
    assert archive_game_episodes(cold_source, archive, games=[game])['skipped_episodes'] == 1

    copy = staging.shutil.copyfile
    def corrupt_new_copy(src, dest):
        path = copy(src, dest)
        if src == source_video:
            with Path(path).open('r+b') as out:
                first = out.read(1)
                out.seek(0)
                out.write(bytes([first[0] ^ 1]))
        return path

    failed_archive = tmp_path/'damaged-archive'
    with monkeypatch.context() as scope:
        scope.setattr(staging.shutil, 'copyfile', corrupt_new_copy)
        with pytest.raises(ValueError, match='copied asset checksum mismatch'):
            archive_game_episodes(cold_source, failed_archive, games=[game])
    assert not (failed_archive/game/'meta/episodes/ep0.parquet').exists()
    assert not list(failed_archive.rglob('*.part'))

    before = target_video.stat()
    with target_video.open('r+b') as stream:
        initial = stream.read(1)
        stream.seek(0)
        stream.write(bytes([initial[0] ^ 1]))
    os.utime(target_video, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (target_video.stat().st_size, target_video.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    for prune in (False, True):
        read_paths.clear()
        with pytest.raises(ValueError, match='episode ID/content collision'):
            archive_game_episodes(cold_source, archive, games=[game], prune_source=prune)
        assert target_video in read_paths and source_video.is_file() and target_marker.is_file()


def test_archive_target_digest_reuse_rejects_change_between_checks(cold_source, tmp_path, monkeypatch):
    from legamer.dataset import staging

    if not staging._on_local_ntfs(tmp_path):
        pytest.skip('archive target identity requires fixed local NTFS')
    game = 'short_game'
    relative = Path(game) / 'custom/ep0.large'
    (cold_source / relative).write_bytes(b'a' * staging._MIN_TARGET_REVISION_BYTES)
    archive = tmp_path / 'archive'
    archive_game_episodes(cold_source, archive, games=[game])
    target = archive / relative
    original_digest = staging.digest
    reads = []

    def traced(path):
        if path == target:
            reads.append(path)
        return original_digest(path)

    monkeypatch.setattr(staging, 'digest', traced)
    assert archive_game_episodes(cold_source, archive, games=[game])['skipped_episodes'] == 1
    assert reads == [target]

    original_copy = staging._copy_episode

    def mutate_between_checks(*args, **kwargs):
        stat = target.stat()
        with target.open('r+b') as stream:
            stream.write(b'b')
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert (target.stat().st_size, target.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
        return original_copy(*args, **kwargs)

    monkeypatch.setattr(staging, '_copy_episode', mutate_between_checks)
    reads.clear()
    with pytest.raises(ValueError, match='episode ID/content collision'):
        archive_game_episodes(cold_source, archive, games=[game])
    assert reads == [target, target]
    assert (cold_source / relative).is_file()


def test_archive_resume_reuses_wavpack_digests(cold_source, tmp_path, monkeypatch):
    from legamer.dataset import staging, video_digests
    from legamer.tools import stt_model_hash

    archive = tmp_path/'archive'
    game = 'short_game'
    relative = Path('game_audio/ep0.wv')
    original = cold_source/game/relative
    original.parent.mkdir()
    content = np.random.default_rng(42).bytes(128*1024)
    original.write_bytes(content)
    target = archive/game/relative
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(staging, '_MIN_CACHED_OUTPUT_BYTES', 64*1024)
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 64*1024)
    archive_game_episodes(cold_source, archive, games=[game])
    assert target.read_bytes() == content
    calls = []

    def track(function):
        def wrapped(path):
            if path in (original, target):
                calls.append(path)
            return function(path)
        return wrapped

    monkeypatch.setattr(staging, 'digest', track(staging.digest))
    monkeypatch.setattr(stt_model_hash, 'file_sha256', track(stt_model_hash.file_sha256))
    monkeypatch.setattr(video_digests, 'file_sha256', track(video_digests.file_sha256))
    assert archive_game_episodes(cold_source, archive, games=[game])['skipped_episodes'] == 1
    calls.clear()
    assert archive_game_episodes(cold_source, archive, games=[game])['skipped_episodes'] == 1
    for file in (original, target):
        assert (file not in calls) == stt_model_hash._on_local_ntfs(file)

    for file in (original, target):
        stat = file.stat()
        with file.open('r+b') as stream:
            stream.write(bytes([content[0] ^ 1]))
        os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert file.stat().st_size == stat.st_size and file.stat().st_mtime_ns == stat.st_mtime_ns
        for prune in (False, True):
            calls.clear()
            with pytest.raises(ValueError, match='episode ID/content collision'):
                archive_game_episodes(cold_source, archive, games=[game], prune_source=prune)
            assert file in calls and original.is_file() and target.is_file()
        file.write_bytes(content)


def test_replay_and_staging_manifest_policies(tmp_path):
    from legamer.dataset.recorder import write_table

    archive = tmp_path/'archive'
    game = archive/'game'
    env = SyntheticUIEnv()
    env.reset(100, 'train', 'click')
    with EpisodeRecorder(game, env, episode_id='ep0') as writer:
        writer.record_events((Event(10,'move',value=(2,1)),))
        writer.record_events((Event(110,'move',value=(2,1)),))
        writer.finalize()
    assert ReplayEnv(game, 'ep0').validate()['frames_valid']

    marker_path = game/'meta/episodes/ep0.parquet'
    marker = pq.read_table(marker_path).to_pylist()[0]
    assets = json.loads(marker['assets_json'])
    extra = 'custom/ep0.json'
    extra_path = game/extra
    extra_path.parent.mkdir()
    extra_path.write_bytes(b'{}')
    assets[extra] = digest(extra_path)
    marker['assets_json'] = json.dumps(assets)
    write_table(marker_path, [marker])

    with pytest.raises(ValueError, match='invalid asset manifest paths'):
        ReplayEnv(game, 'ep0')
    hot = tmp_path/'hot'
    stage_from_archive(archive, hot, seconds_per_game=.1)
    assert digest(hot/'game'/extra) == assets[extra]
    assert pq.read_table(hot/'game/meta/episodes/ep0.parquet').to_pylist()[0]['assets_json'] == marker['assets_json']

    del assets['signals/ep0.parquet']
    marker['assets_json'] = json.dumps(assets)
    write_table(marker_path, [marker])
    with pytest.raises(ValueError, match='invalid asset manifest paths'):
        ReplayEnv(game, 'ep0')
    with pytest.raises(ValueError, match='incomplete episode manifest'):
        stage_from_archive(archive, tmp_path/'incomplete', seconds_per_game=.1)


def test_stage_time_selection_budget_audio_and_actual_loaders(cold_source,tmp_path,monkeypatch):
    from collections import Counter

    archive=tmp_path/'archive';archive_game_episodes(cold_source,archive)
    marker_reads, signal_reads = Counter(), Counter()
    read_table = pq.read_table

    def count_tables(path, *args, **kwargs):
        if not isinstance(path, (str, Path)):
            marker_reads['buffer'] += 1
        elif Path(path).parent.name == 'signals':
            signal_reads[Path(path)] += 1
        elif Path(path).parent.name == 'episodes':
            pytest.fail('episode marker must not be reopened for Parquet parsing')
        return read_table(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pq, 'read_table', count_tables)
        result=stage_from_archive(archive,tmp_path/'hot1',seconds_per_game=.3,seed=17)
    assert marker_reads['buffer'] == len(signal_reads) == sum(signal_reads.values()) == 5
    other=stage_from_archive(archive,tmp_path/'hot2',seconds_per_game=.3,seed=17)
    assert result['games']==other['games']
    assert len(result['games']['long_game']['episode_ids'])==3
    assert result['games']['short_game']['shortfall_seconds']==pytest.approx(.2)
    hot=tmp_path/'hot1';assert not list(hot.rglob('*.wav'))
    assert (hot/'short_game/feedback/ep0.parquet').is_file() and (hot/'short_game/goals/ep0.parquet').is_file()
    dataset=MixedGameDataset(hot,keep_idle_ratio=1)
    assert dataset.sample(np.random.default_rng(1)).game in ('long_game','short_game')
    windows=LeGamerWindowDataset(hot/'short_game',split='train')
    assert windows[0]['images'].shape==(4,3,256,256)
    exact=sum(p.stat().st_size for p in hot.rglob('*') if p.is_file())
    assert result['total_bytes']+result['manifest_bytes']==exact
    with pytest.raises(ValueError,match='budget'):stage_from_archive(archive,tmp_path/'budget',seconds_per_game=.3,max_bytes=1)
    assert not (tmp_path/'budget').exists()
    audio=stage_from_archive(archive,tmp_path/'with_audio',seconds_per_game=.1,games=['short_game'],include_audio=True)
    assert (tmp_path/'with_audio/short_game/audio/ep0.wav').is_file()
    sequential=stage_from_archive(archive,tmp_path/'seq',seconds_per_game=.1,games=['long_game'],selection='sequential')
    assert sequential['games']['long_game']['episode_ids']==['ep0']
    newest=stage_from_archive(archive,tmp_path/'new',seconds_per_game=.1,games=['long_game'],selection='newest')
    assert newest['games']['long_game']['episode_ids']==['ep3']
    with pytest.raises(ValueError,match='filters'):
        stage_from_archive(archive,tmp_path/'profile',allowed_profiles=['game_raw_counts'])
    assert not (tmp_path/'profile').exists()


def test_archive_duration_index_pins_signals_and_reuses_validated_duration(cold_source, tmp_path, monkeypatch):
    from legamer.dataset import staging
    from legamer.tools.stt_model_hash import _on_local_ntfs

    if not _on_local_ntfs(cold_source.parent):
        pytest.skip('archive duration index requires fixed local NTFS')
    game = 'short_game'
    relative = 'signals/ep0.parquet'
    signal = cold_source/game/relative
    marker = cold_source/game/'meta/episodes/ep0.parquet'
    archive = tmp_path/'archive'
    durations = []
    read = staging._duration_ns

    def traced(path, eid, **kwargs):
        durations.append((path, kwargs.get('expected_sha')))
        return read(path, eid, **kwargs)

    monkeypatch.setattr(staging, '_duration_ns', traced)
    first = archive_game_episodes(cold_source, archive, games=[game])
    assert durations == [(signal, digest(signal))]
    second = archive_game_episodes(cold_source, archive, games=[game])
    assert first['games'] == second['games'] and second['skipped_episodes'] == 1
    assert len(durations) == 1
    assert (tmp_path/'.legamer-archive-index.sqlite3').is_file()
    assert not list(cold_source.rglob('*.sqlite3')) and not list(archive.rglob('*.sqlite3'))

    saved = signal.read_bytes()
    before = signal.stat()
    signal.write_bytes(bytes([saved[0] ^ 1]) + saved[1:])
    os.utime(signal, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (signal.stat().st_size, signal.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    with pytest.raises(ValueError, match='source asset checksum/ownership mismatch'):
        archive_game_episodes(cold_source, archive, games=[game])
    assert len(durations) == 1  # The archive still verifies the source bytes on an index hit.
    signal.write_bytes(saved)

    def repin(times):
        table = pq.read_table(signal)
        i = table.schema.get_field_index('decision_ns')
        pq.write_table(table.set_column(i, table.schema.field(i), pa.array(times, type=table.schema.field(i).type)),
                       signal)
        table = pq.read_table(marker)
        assets = json.loads(table['assets_json'][0].as_py())
        assets[relative] = digest(signal)
        i = table.schema.get_field_index('assets_json')
        pq.write_table(table.set_column(i, table.schema.field(i), pa.array([json.dumps(assets)])), marker)

    times = pq.read_table(signal, columns=['decision_ns'])['decision_ns'].to_pylist()
    repin([2*t for t in times])
    changed = archive_game_episodes(cold_source, tmp_path/'new-archive', games=[game])
    assert changed['games'][game]['seconds'] == first['games'][game]['seconds']*2
    assert durations[-1] == (signal, digest(signal)) and len(durations) == 2
    repin([0] * len(times))
    with pytest.raises(ValueError, match='invalid/zero episode duration'):
        archive_game_episodes(cold_source, tmp_path/'bad-archive', games=[game])
    assert not (tmp_path/'bad-archive').exists()


def test_archive_sidecar_inventory_refreshes_added_and_removed_files(cold_source, tmp_path, monkeypatch):
    from legamer.dataset import staging, staging_index as index

    if not index._on_local_ntfs(cold_source):
        pytest.skip('archive sidecar index requires fixed local NTFS')
    monkeypatch.setattr(index, '_MIN_SIDECAR_EPISODES', 1)
    scan = staging._sidecars
    scans = []

    def traced(root, episodes, **kwargs):
        scans.append(root.name)
        return scan(root, episodes, **kwargs)

    monkeypatch.setattr(staging, '_sidecars', traced)
    game = 'short_game'
    archive = tmp_path / 'first'
    assert archive_game_episodes(cold_source, archive, games=[game])['copied_episodes'] == 1
    assert archive_game_episodes(cold_source, archive, games=[game])['skipped_episodes'] == 1
    assert scans == [game]

    rel = Path(game) / 'custom/ep0.extra.json'
    source_file = cold_source / rel
    source_file.write_bytes(b'new archive sidecar')
    archive_game_episodes(cold_source, archive, games=[game])
    assert (archive / rel).read_bytes() == source_file.read_bytes()
    source_file.unlink()
    fresh = tmp_path / 'fresh'
    archive_game_episodes(cold_source, fresh, games=[game])
    assert scans == [game] * 3
    assert not (fresh / rel).exists() and (archive / rel).is_file()


def test_stage_duration_index_rereads_changes_and_discovers_new_sidecars(cold_source, tmp_path, monkeypatch):
    signal = cold_source/'short_game/signals/ep0.parquet'
    calls = []
    read_table = pq.read_table

    def traced_read(path, *args, **kwargs):
        if path == signal and kwargs.get('columns') == ['decision_ns']:
            calls.append(path)
        return read_table(path, *args, **kwargs)

    monkeypatch.setattr(pq, 'read_table', traced_read)
    options = dict(games=['short_game'], seconds_per_game=.1, seed=17)
    first = stage_from_archive(cold_source, tmp_path/'first', **options)
    assert calls == [signal]
    assert (tmp_path/'.legamer-stage-index.sqlite3').is_file()

    extra = cold_source/'short_game/extra/ep0.json'
    extra.parent.mkdir()
    extra.write_bytes(b'new optional sidecar')
    (extra.parent / 'uncommitted.json').write_bytes(b'uncommitted sidecar')
    (extra.parent / 'ep0.json.part').write_bytes(b'pending sidecar')
    second_root = tmp_path/'second'
    second = stage_from_archive(cold_source, second_root, **options)
    assert calls == [signal]
    assert first['games']['short_game']['episode_ids'] == second['games']['short_game']['episode_ids']
    assert first['games']['short_game']['seconds'] == second['games']['short_game']['seconds']
    assert (second_root/'short_game/extra/ep0.json').read_bytes() == extra.read_bytes()
    first_files = json.loads((tmp_path/'first/staging_manifest.json').read_bytes())['files']
    second_files = json.loads((second_root/'staging_manifest.json').read_bytes())['files']
    assert second_files == {**first_files, 'short_game/extra/ep0.json': extra.stat().st_size}

    pq.write_table(pa.table({'decision_ns': [0, 0]}), signal)
    with pytest.raises(ValueError, match='invalid/zero episode duration'):
        stage_from_archive(cold_source, tmp_path/'changed', **options)
    assert calls == [signal, signal]
    assert not (tmp_path/'changed').exists()


def test_local_sidecar_inventory_reuses_walk_and_refreshes_changes(cold_source, tmp_path, monkeypatch):
    from legamer.dataset import staging
    from legamer.dataset import staging_index as index

    if not index._on_local_ntfs(cold_source):
        pytest.skip('persistent directory inventory requires fixed local NTFS')
    original_scan = staging._sidecars
    scans = []

    def traced_scan(root, episodes, **kwargs):
        scans.append(root.name)
        return original_scan(root, episodes, **kwargs)

    monkeypatch.setattr(staging, '_sidecars', traced_scan)
    options = dict(games=['short_game'], seconds_per_game=.1, seed=17)
    def stage(name):
        destination = tmp_path/name
        stage_from_archive(cold_source, destination, **options)
        return json.loads((destination/'staging_manifest.json').read_bytes())

    small = stage('small-sidecars')
    monkeypatch.setattr(index, '_MIN_SIDECAR_EPISODES', 1)
    cold = stage('cold-sidecars')
    warm = stage('warm-sidecars')
    assert scans == ['short_game'] * 2
    assert (warm['games'], warm['files']) == (cold['games'], cold['files']) == (small['games'], small['files'])

    extra = cold_source/'short_game/custom/ep0.extra.json'
    extra.write_bytes(b'added to an existing directory')
    added = stage('added-sidecars')
    relative = 'short_game/custom/ep0.extra.json'
    assert added['files'] == {**cold['files'], relative: extra.stat().st_size}
    assert (tmp_path/'added-sidecars'/relative).read_bytes() == extra.read_bytes()
    extra.unlink()
    removed = stage('removed-sidecars')
    assert (removed['games'], removed['files']) == (cold['games'], cold['files'])
    assert scans == ['short_game'] * 4

    monkeypatch.setattr(index, '_on_local_ntfs', lambda path: False)
    fallback = stage('fallback-sidecars')
    assert (fallback['games'], fallback['files']) == (cold['games'], cold['files'])
    assert scans == ['short_game'] * 5


def test_stage_marker_cache_reuses_verified_rows_and_repairs_corruption(cold_source, tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset import episode_catalog

    parse = episode_catalog.read_episode_marker
    calls = []

    def traced_parse(path, **options):
        calls.append(path)
        return parse(path, **options)

    monkeypatch.setattr(episode_catalog, 'read_episode_marker', traced_parse)
    options = dict(selection='sequential', seconds_per_game=.1, seed=17)
    first = stage_from_archive(cold_source, tmp_path/'first-marker', **options)
    assert len(calls) == 5
    calls.clear()
    warm_root = tmp_path/'warm-marker'
    warm = stage_from_archive(cold_source, warm_root, **options)
    assert not calls
    assert not list(cold_source.rglob('*.sqlite3'))
    assert warm['games'] == first['games'] and warm['total_bytes'] == first['total_bytes']
    marker = cold_source/'short_game/meta/episodes/ep0.parquet'
    other = cold_source/'long_game/meta/episodes/ep0.parquet'
    for source in (marker, other):
        assert digest(warm_root/source.relative_to(cold_source)) == digest(source)

    with closing(sqlite3.connect(tmp_path/'.legamer-stage-index.sqlite3')) as db, db:
        db.execute('UPDATE markers_v1 SET payload=? WHERE episode=?', (b'{}', str(marker)))
    repaired = stage_from_archive(cold_source, tmp_path/'repaired-marker', **options)
    assert calls == [marker]
    assert repaired['games'] == first['games']

    calls.clear()
    row, = pq.read_table(marker).to_pylist()
    row['finalized'] = False
    pq.write_table(pa.Table.from_pylist([row]), marker)
    with pytest.raises(ValueError, match='invalid episode commit marker'):
        stage_from_archive(cold_source, tmp_path/'bad-marker', **options)
    assert calls == [marker] and not (tmp_path/'bad-marker').exists()


def test_stage_validates_decision_times_across_arrow_chunks(cold_source, tmp_path, monkeypatch):
    signal_path = cold_source/'short_game/signals/ep0.parquet'
    read_table = pq.read_table

    for name, chunks in {
        'duplicate': [[0, 10], [10, 20]],
        'reverse': [[0, 10], [9, 20]],
        'missing': [[0, None], [10, 20]],
        'negative': [[-1, 0], [10, 20]],
        'noninteger': [[0., 1.], [2., 3.]],
        'single': [[10]],
    }.items():
        column = pa.chunked_array(chunks)

        def substitute(path, *args, **kwargs):
            if path == signal_path and kwargs.get('columns') == ['decision_ns']:
                return pa.table({'decision_ns': column})
            return read_table(path, *args, **kwargs)

        target = tmp_path/name
        with monkeypatch.context() as patch:
            patch.setattr(pq, 'read_table', substitute)
            with pytest.raises(ValueError, match='invalid/zero episode duration: ep0'):
                stage_from_archive(cold_source, target, games=['short_game'], seconds_per_game=.1)
        assert not target.exists()


def test_schema_preflight_and_injected_copy_failure_do_not_publish(cold_source,tmp_path,monkeypatch):
    import legamer.dataset.staging as module
    archive=tmp_path/'archive';archive_game_episodes(cold_source,archive)
    info=archive/'short_game/meta/info.json';old=info.read_text();changed=json.loads(old);changed['fps']=99;info.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='schema/config'):archive_game_episodes(cold_source,archive)
    info.write_text(old)
    marker = archive/'long_game/meta/episodes/ep0.parquet'
    saved = marker.read_bytes()
    original=module.shutil.copyfile

    def change_marker(source, dest, *args, **kwargs):
        if Path(source) == marker:
            marker.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
        return original(source, dest, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(module.shutil, 'copyfile', change_marker)
        with pytest.raises(ValueError, match='copied asset checksum.*meta/episodes'):
            stage_from_archive(archive,tmp_path/'stale_marker',selection='sequential')
    assert not (tmp_path/'stale_marker').exists()
    assert not list(tmp_path.glob('.stale_marker-staging-*'))
    marker.write_bytes(saved)
    def fail(source,dest,*args,**kw):
        if 'videos' in str(source):raise OSError('injected copy failure')
        return original(source,dest,*args,**kw)
    monkeypatch.setattr(module.shutil,'copyfile',fail)
    with pytest.raises(OSError,match='injected'):stage_from_archive(archive,tmp_path/'failed')
    assert not (tmp_path/'failed').exists() and not list(tmp_path.glob('.failed-staging-*'))
    with pytest.raises(OSError,match='injected'):
        archive_game_episodes(cold_source,tmp_path/'broken_archive',prune_source=True)
    assert list_episodes(cold_source/'long_game') and not list((tmp_path/'broken_archive').rglob('meta/episodes/*.parquet'))
    def corrupt(source,dest,*args,**kw):
        result=original(source,dest,*args,**kw)
        if 'videos' in str(source):
            path=Path(dest);data=bytearray(path.read_bytes());data[0]^=1;path.write_bytes(data)
        return result
    monkeypatch.setattr(module.shutil,'copyfile',corrupt)
    with pytest.raises(ValueError,match='copied asset checksum'):
        archive_game_episodes(cold_source,tmp_path/'corrupt_archive',verify_sha256=False,prune_source=True)
    assert len(list_episodes(cold_source/'long_game'))==4


def test_staging_checks_pinned_copies_and_pins_optional_files(cold_source, tmp_path, monkeypatch):
    from collections import Counter
    from legamer.dataset import staging

    archive = tmp_path/'archive'
    archive_game_episodes(cold_source, archive)
    video = archive/'short_game/videos/screen/ep0.mp4'
    sidecar = archive/'short_game/custom/ep0.json'
    original_copy = staging.shutil.copyfile
    checked, copied = Counter(), Counter()

    def traced_digest(path):
        checked[Path(path)] += 1
        return digest(path)

    def traced_copy(source, target, *args, **kwargs):
        copied[Path(source)] += 1
        return original_copy(source, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(staging, 'digest', traced_digest)
        patch.setattr(staging.shutil, 'copyfile', traced_copy)
        hot = tmp_path/'hot'
        stage_from_archive(archive, hot, games=['short_game'], seconds_per_game=.1)
    assert copied[video] == copied[sidecar] == 1
    assert checked[video] == 0 and checked[sidecar] == 1
    assert digest(hot/'short_game/videos/screen/ep0.mp4') == digest(video)

    for source in (video, sidecar):
        saved = source.read_bytes()
        target = tmp_path/source.suffix[1:]

        def mutate_then_copy(path, dest, *args, **kwargs):
            if Path(path) == source:
                source.write_bytes(bytes([saved[0] ^ 1]) + saved[1:])
            return original_copy(path, dest, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(staging.shutil, 'copyfile', mutate_then_copy)
            with pytest.raises(ValueError, match='copied asset checksum mismatch'):
                stage_from_archive(archive, target, games=['short_game'], seconds_per_game=.1)
        assert not target.exists() and not list(tmp_path.glob(f'.{target.name}-staging-*'))
        source.write_bytes(saved)


def test_local_asset_cache_reuses_verified_archive_and_rejects_source_change(cold_source,tmp_path,monkeypatch):
    import os
    import sqlite3
    from contextlib import closing
    from legamer.dataset import staging
    from legamer.dataset.staging_asset_cache import archive_stamp

    archive = tmp_path/'archive'
    archive_game_episodes(cold_source, archive)
    game = archive/'short_game'
    relative = 'videos/screen/ep0.mp4'
    video = game/relative
    with video.open('ab') as stream:
        stream.write((131072).to_bytes(4,'big')+b'free'+b'\0'*(131072-8))
    marker = game/'meta'/'episodes'/'ep0.parquet'
    row = pq.read_table(marker).to_pylist()[0]
    assets = json.loads(row['assets_json'])
    assets[relative] = digest(video)
    row['assets_json'] = json.dumps(assets)
    pq.write_table(pa.Table.from_pylist([row]),marker)
    assert archive_stamp(video) is not None
    db = tmp_path/'asset-cache.sqlite'
    copied = []
    copyfile = staging.shutil.copyfile

    def record_copy(source,target):
        copied.append(Path(source))
        return copyfile(source,target)

    monkeypatch.setattr(staging.shutil,'copyfile',record_copy)
    options = dict(games=['short_game'],seconds_per_game=.1,local_cache=db)
    first, second = tmp_path/'stage1', tmp_path/'stage2'
    readers = []
    open_path = Path.open

    def track_reads(path, mode='r', *args, **kwargs):
        if mode == 'rb' and path.name.startswith('.ep0.mp4.') and path.suffix == '.part':
            readers.append(path)
        return open_path(path, mode, *args, **kwargs)

    from legamer.dataset.staging_asset_cache import StagingAssetCache
    streamed = []
    remember = StagingAssetCache.remember

    def record_stream(cache, source, stamp, expected, read_from, *, part=None):
        if part is not None:
            streamed.append(read_from)
        return remember(cache, source, stamp, expected, read_from, part=part)

    monkeypatch.setattr(StagingAssetCache, 'remember', record_stream)
    monkeypatch.setattr(staging, '_remote_archive', lambda _: True)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', track_reads)
        stage_from_archive(archive,first,**options)
    assert streamed.count(video) == 1 and video not in copied and not readers
    streamed.clear()
    copied.clear()
    stage_from_archive(archive,second,**options)
    assert video not in copied and video not in streamed
    a,b = (folder/'short_game'/relative for folder in (first,second))
    assert not a.samefile(b) and digest(a)==digest(b)==assets[relative]
    clean_staging(first)
    assert db.is_file() and b.is_file()

    with closing(sqlite3.connect(db)) as sql,sql:
        sql.execute('UPDATE stage_chunk_v1 SET data=? WHERE sha=?',(b'damaged',assets[relative]))
    copied.clear()
    stage_from_archive(archive,tmp_path/'repaired',**options)
    assert streamed.count(video) == 1 and video not in copied

    capped = tmp_path/'capped-cache.sqlite'
    stage_from_archive(archive,tmp_path/'capped',games=['short_game'],seconds_per_game=.1,
                       local_cache=capped,cache_max_bytes=1)
    with closing(sqlite3.connect(capped)) as sql:
        assert sql.execute('SELECT count(*) FROM stage_object_v1').fetchone() == (0,)

    stat = video.stat()
    stamp = archive_stamp(video)
    original = video.read_bytes()
    video.write_bytes(original[:-1]+b'X')
    os.utime(video,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    assert archive_stamp(video) != stamp
    with pytest.raises(ValueError,match='copied asset checksum mismatch'):
        stage_from_archive(archive,tmp_path/'invalid',**options)
    assert not (tmp_path/'invalid').exists()
    fresh = tmp_path/'invalid-fresh-cache.sqlite'
    with pytest.raises(ValueError,match='copied asset checksum mismatch'):
        stage_from_archive(archive,tmp_path/'invalid-fresh',games=['short_game'],
                           seconds_per_game=.1,local_cache=fresh)
    assert not (tmp_path/'invalid-fresh').exists()
    with closing(sqlite3.connect(fresh)) as sql:
        for table in ('stage_chunk_v1', 'stage_object_v1', 'stage_source_v1'):
            assert sql.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,)


def test_asset_cache_keeps_transactional_payload_total(tmp_path):
    from hashlib import sha256
    from legamer.dataset.staging_asset_cache import staging_asset_cache

    database = tmp_path/'assets.sqlite3'
    asset = tmp_path/'copied'
    asset.write_bytes(b'payload')
    checksum = sha256(asset.read_bytes()).hexdigest()
    expected = dict(sha256=checksum, size=7)
    trace = []
    with staging_asset_cache(database, 13) as cache:
        with cache.db:
            cache.db.execute('INSERT INTO stage_object_v1 VALUES (?,?)', ('legacy', 6))
        cache.db.set_trace_callback(trace.append)
        cache.remember(asset, 'source-stamp', expected, asset)
        assert cache.db.execute('SELECT used_bytes FROM stage_usage_v1').fetchone() == (13,)

    with staging_asset_cache(database, 13) as cache:
        cache.db.set_trace_callback(trace.append)
        for i in range(3):
            cache.remember(asset, 'source-stamp', {'sha256': f'extra-{i}', 'size': 7}, asset)
        assert cache.db.execute('SELECT count(*) FROM stage_object_v1').fetchone() == (2,)
        assert sum('SUM(size)' in sql for sql in trace) == 1
        assert cache.db.execute('SELECT used_bytes FROM stage_usage_v1').fetchone() == (13,)

        with cache.db:
            cache.db.execute("UPDATE stage_object_v1 SET size=5 WHERE sha='legacy'")
            cache.db.execute("DELETE FROM stage_object_v1 WHERE sha='legacy'")
        assert cache.db.execute('SELECT used_bytes FROM stage_usage_v1').fetchone() == (7,)

        # An unreadable copied asset aborts both the object and its usage change.
        cache.remember(asset, 'source-stamp', {'sha256': 'rolled-back', 'size': 6}, tmp_path/'absent')
        assert cache.db.execute('SELECT used_bytes FROM stage_usage_v1').fetchone() == (7,)
        assert cache.db.execute("SELECT sha FROM stage_object_v1 WHERE sha='rolled-back'").fetchone() is None
        cache.remember(asset, 'source-stamp', expected, asset)
        assert cache.db.execute('SELECT used_bytes FROM stage_usage_v1').fetchone() == (7,)


def test_staging_cache_reuses_verified_shared_microphone(cold_source, tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing
    from legamer.dataset import staging
    from legamer.dataset.staging_asset_cache import MIN_ASSET_BYTES, archive_stamp
    from legamer.tools.stt_batch import read_mic_audio

    import soundfile as sf

    recordings = cold_source/'long_game'
    name = 'a'*32
    relative = Path('audio_sessions')/f'{name}.flac'
    mic = recordings/relative
    mic.parent.mkdir()
    samples = np.random.default_rng(13).integers(-32768, 32768, size=64_000, dtype=np.int16)
    sf.write(mic, samples, 16000, subtype='PCM_16')
    checksum = digest(mic)
    origin = 1_000_000_000
    for i in range(2):
        ref = recordings/'audio'/f'ep{i}.micref'
        start = i*24_000
        ref.write_text(json.dumps(dict(continuous_recording_id=name, format='legamer-mic-v1',
                                       codec='flac-range', file=ref.name, sample_rate=16000,
                                       archive_episode_count=2, first_sample=start, frames=24_000,
                                       archive_origin_ns=origin, audio_start_ns=origin+start*62_500,
                                       archive_sha256=checksum)), encoding='utf8')

    archive = tmp_path/'archive'
    archive_game_episodes(cold_source, archive, games=['long_game'])
    source = archive/'long_game'/relative
    assert source.stat().st_size >= MIN_ASSET_BYTES
    stamp = archive_stamp(source)
    assert stamp is not None
    db = tmp_path/'mic-cache.sqlite'
    bytes_read = []
    copyfile, digest_file = staging.shutil.copyfile, staging.digest

    def counted_copy(src, dest):
        if Path(src) == source:
            bytes_read.append(source.stat().st_size)
        return copyfile(src, dest)

    def counted_digest(path):
        if Path(path) == source:
            bytes_read.append(source.stat().st_size)
        return digest_file(path)

    from legamer.dataset.staging_asset_cache import StagingAssetCache
    remember = StagingAssetCache.remember

    def counted_stream(cache, src, stamp, expected, read_from, *, part=None):
        if part is not None and read_from == source:
            bytes_read.append(source.stat().st_size)
        return remember(cache, src, stamp, expected, read_from, part=part)

    monkeypatch.setattr(StagingAssetCache, 'remember', counted_stream)
    monkeypatch.setattr(staging.shutil, 'copyfile', counted_copy)
    monkeypatch.setattr(staging, 'digest', counted_digest)
    options = dict(games=['long_game'], selection='sequential', include_audio=True, local_cache=db)
    with pytest.raises(ValueError, match='select every episode'):
        stage_from_archive(archive, tmp_path/'partial', seconds_per_game=.01, **options)
    assert not (tmp_path/'partial').exists() and not bytes_read

    def stage(name, expected_reads):
        bytes_read.clear()
        dest = tmp_path/name
        result = stage_from_archive(archive, dest, seconds_per_game=10, **options)
        assert len(result['games']['long_game']['episode_ids']) == 4
        assert bytes_read == [source.stat().st_size]*expected_reads
        game = dest/'long_game'
        assert digest(game/relative) == checksum
        for i in range(2):
            audio = read_mic_audio(game/'audio'/f'ep{i}.micref')
            np.testing.assert_array_equal(audio, samples[i*24_000:(i+1)*24_000]/32768.0)
        clean_staging(dest)

    stage('cold-mic', 1)
    stage('warm-mic', 0)
    with closing(sqlite3.connect(db)) as sql, sql:
        sql.execute('UPDATE stage_chunk_v1 SET data=? WHERE sha=?', (b'damaged', checksum))
    stage('repaired-mic', 1)
    stage('warm-mic-again', 0)

    stat = source.stat()
    content = source.read_bytes()
    source.write_bytes(content[:-1]+bytes([content[-1] ^ 1]))
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert archive_stamp(source) != stamp
    with pytest.raises(ValueError, match='copied asset checksum mismatch'):
        stage_from_archive(archive, tmp_path/'changed-mic', seconds_per_game=10, **options)
    assert not (tmp_path/'changed-mic').exists()


@pytest.mark.parametrize(('codec', 'extension'), [('flac', 'flac'), ('wavpack', 'wv')])
def test_staging_cache_reuses_verified_game_audio(cold_source, tmp_path, monkeypatch, codec, extension):
    import sqlite3
    from contextlib import closing
    from legamer.dataset import staging

    recordings = cold_source/'short_game'
    relative = Path('game_audio')/f'ep0.{extension}'
    track = recordings/relative
    track.parent.mkdir()
    audio = np.random.default_rng(42).bytes(128*1024)
    track.write_bytes(audio)
    receipt = dict(format='legamer-process-audio-v1', source='process_render_only',
                   codec=codec, file=track.name, encoded_sha256=digest(track))
    track.with_suffix('.json').write_text(json.dumps(receipt), encoding='utf8')
    archive = tmp_path/'archive'
    archive_game_episodes(cold_source, archive, games=['short_game'])
    source = archive/'short_game'/relative
    db = tmp_path/'game.sqlite'
    options = dict(games=['short_game'], seconds_per_game=.1, local_cache=db)
    reads = []
    copyfile, digest_file = staging.shutil.copyfile, staging.digest

    def counted_copy(src, dest):
        if Path(src) == source:
            reads.append('copy')
        return copyfile(src, dest)

    def counted_digest(path):
        if Path(path) == source:
            reads.append('hash')
        return digest_file(path)

    from legamer.dataset.staging_asset_cache import StagingAssetCache
    remember = StagingAssetCache.remember

    def counted_stream(cache, src, stamp, expected, read_from, *, part=None):
        if part is not None and read_from == source:
            reads.append('copy')
        return remember(cache, src, stamp, expected, read_from, part=part)

    monkeypatch.setattr(StagingAssetCache, 'remember', counted_stream)
    monkeypatch.setattr(staging.shutil, 'copyfile', counted_copy)
    monkeypatch.setattr(staging, 'digest', counted_digest)

    no_audio = tmp_path/'no-audio'
    stage_from_archive(archive, no_audio, **options)
    assert not (no_audio/'short_game'/'game_audio').exists() and not reads

    def stage(name, expected_reads):
        reads.clear()
        target = tmp_path/name
        stage_from_archive(archive, target, include_audio=True, **options)
        assert reads == expected_reads
        output = target/'short_game'/relative
        assert output.read_bytes() == audio and not output.samefile(source)
        assert json.loads(output.with_suffix('.json').read_bytes()) == receipt

    stage('cold', ['copy'])
    if staging.archive_stamp(source) is None:
        pytest.skip('usable archive file change stamp unavailable')
    stage('warm', [])
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute('UPDATE stage_chunk_v1 SET data=? WHERE sha=?',
                           (b'corrupt', receipt['encoded_sha256']))
    stage('repaired', ['copy'])
    stage('warm-again', [])
    with monkeypatch.context() as guard:
        guard.setattr(staging, 'archive_stamp', lambda src: None)
        stage('no-stamp', ['copy'])

    old = source.stat()
    stamp = staging.archive_stamp(source)
    source.write_bytes(audio[:-1]+bytes([audio[-1] ^ 1]))
    os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert staging.archive_stamp(source) != stamp
    with pytest.raises(ValueError, match='copied asset checksum mismatch'):
        stage_from_archive(archive, tmp_path/'invalid', include_audio=True, **options)
    assert not (tmp_path/'invalid').exists()


def test_stage_publication_retries_windows_access_denied(cold_source, tmp_path, monkeypatch):
    from legamer.dataset import staging

    target = tmp_path/'stage'
    replace = staging.os.replace
    attempts = []

    def publish(source, dest):
        if Path(dest) == target:
            attempts.append(source)
            assert not target.exists()
            assert (Path(source)/'staging_manifest.json').is_file()
            if len(attempts) == 1:
                error = PermissionError('transient access denial')
                error.winerror = 5
                raise error
        return replace(source, dest)

    monkeypatch.setattr(staging.os, 'replace', publish)
    stage_from_archive(cold_source, target, games=['short_game'])
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert (target/'staging_manifest.json').is_file()


def test_cleanup_guard_and_cli_roundtrip(cold_source,tmp_path):
    script=Path(__file__).resolve().parents[1]/'scripts/stage_dataset.py'
    def cli(*args):
        return subprocess.run([sys.executable,'-I','-B',str(script),*map(str,args)],capture_output=True,text=True,encoding='utf8',timeout=60)
    assert cli('--help').returncode==0
    archive=tmp_path/'archive';run=cli('archive','--source',cold_source,'--archive',archive)
    assert run.returncode==0,run.stderr
    hot=tmp_path/'hot';run=cli('stage','--archive',archive,'--staging',hot,'--game-seconds','long_game=0.1','--seconds-per-game','0.1','--max-gb','0.01','--profile','ui_client_px')
    assert run.returncode==0,run.stderr
    with pytest.raises(ValueError,match='manifest'):clean_staging(cold_source)
    assert cold_source.exists()
    extra=hot/'user_notes.txt';extra.write_text('preserve')
    with pytest.raises(ValueError,match='unmanaged'):clean_staging(hot)
    assert extra.exists() and (hot/'staging_manifest.json').is_file()
    extra.unlink();run=cli('clean','--staging',hot)
    assert run.returncode==0,run.stderr
    assert not hot.exists() and list_episodes(archive/'short_game')==['ep0']


def test_path_ownership_isolation_and_layer_import(cold_source,tmp_path):
    import legamer.dataset.staging as module
    with pytest.raises(ValueError,match='overlap'):archive_game_episodes(cold_source,cold_source/'archive')
    with pytest.raises(ValueError,match='unsafe'):module._path(tmp_path,'../outside')
    repo=Path(__file__).resolve().parents[1]
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.staging;assert 'torch' not in sys.modules and not any(n.startswith('PyQt') for n in sys.modules)"
    run=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
    outside=tmp_path/'outside';outside.write_text('keep')
    marker=cold_source/'long_game/meta/episodes/ep0.parquet'
    rows=pq.read_table(marker).to_pylist();assets=json.loads(rows[0]['assets_json']);assets['../outside']=digest(outside)
    rows[0]['assets_json']=json.dumps(assets)
    import pyarrow as pa
    pq.write_table(pa.Table.from_pylist(rows),marker)
    with pytest.raises(ValueError,match='unsafe'):archive_game_episodes(cold_source,tmp_path/'unsafe_archive',prune_source=True)
    assert outside.read_text()=='keep' and marker.exists() and not (tmp_path/'unsafe_archive').exists()


def test_stage_inventory_rechecks_missing_assets_even_outside_selected_quota(cold_source, tmp_path):
    archive = tmp_path/'archive'
    archive_game_episodes(cold_source, archive)
    options = dict(games=['long_game'], selection='sequential', seconds_per_game=.1)
    first = stage_from_archive(archive, tmp_path/'first', **options)
    assert first['games']['long_game']['episode_ids'] == ['ep0']

    missing = archive/'long_game/videos/screen/ep3.mp4'
    missing.unlink()
    for state in ('missing', 'directory'):
        if state == 'directory':
            missing.mkdir()
        target = tmp_path/state
        with pytest.raises(ValueError, match=r'checksum/ownership mismatch: videos/screen/ep3.mp4'):
            stage_from_archive(archive, target, **options)
        assert not target.exists()
