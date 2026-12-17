"""Committed episode archive and bounded hot staging. No torch, Qt or network client."""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import sleep
from stat import S_ISREG
from uuid import uuid4
from hashlib import sha256
import json
import math
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from .mixed import _discover_games
from .recorder import digest
from .video_digests import _MIN_CACHED_OUTPUT_BYTES, video_asset_digest_session
from .staging_index import staging_index
from .staging_asset_cache import MIN_ASSET_BYTES, archive_stamp, staging_asset_cache
from .replay import _read_marker_with_digest, _required_episode_assets
from ..core.writer_lease import close_writer_lease, open_writer_lease
from ..core.profiles import ActionProfile
from ..core.episode_id import validate_episode_id
from ..tools.stt_model_hash import _on_local_ntfs

FORMAT = 'legamer-staging-v1'


def _path(root, relative):
    """Validate paths from commit/ownership manifests before any file operation."""
    path = PurePosixPath(relative)
    if (not relative or path.is_absolute() or '\\' in relative or ':' in relative
            or any(p in ('', '.', '..') or p.startswith('.') or p.endswith((' ', '.')) for p in relative.split('/'))):
        raise ValueError('unsafe dataset path: ' + relative)
    candidate = root.joinpath(*path.parts)
    if not candidate.resolve().is_relative_to(root):
        raise ValueError('dataset path escaped root')
    for parent in (candidate, *candidate.parents):
        if parent == root: break
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            raise ValueError('linked dataset path')
    return candidate


def _separate(left, right):
    if left.is_relative_to(right) or right.is_relative_to(left):
        raise ValueError('source and destination must not overlap')


def _read_staging_marker(path, catalog=None):
    root = path.parents[2]
    checked = _path(root, path.relative_to(root).as_posix())
    if catalog is None:
        return _read_marker_with_digest(checked)
    return catalog.read_with_digest(checked, key=str(checked))


def _games(root, games, allowed_profiles=None, *, catalog=None, observe_empty=None):
    found = {name: (game, markers) for name, game, markers in
             _discover_games(root, marker_reader=lambda path: _read_staging_marker(path, catalog))}
    if observe_empty is not None and root.is_dir() and all(game != root for game, _ in found.values()):
        observe_empty(root)
        try:
            for child in root.iterdir():
                if child.name not in found and (child / 'meta' / 'episodes').is_dir():
                    observe_empty(child)
        except OSError:
            pass
    selected = set(found) if games is None else set(games)
    if selected - set(found): raise ValueError('unknown games: ' + ', '.join(sorted(selected-set(found))))
    profiles = None if allowed_profiles is None else {ActionProfile(p).value for p in allowed_profiles}
    result = {}
    for name in sorted(selected):
        discovered, markers = found[name]
        game = _path(root, name) if discovered != root else root
        if game.resolve() != discovered.resolve(): raise ValueError('invalid game root')
        info = json.loads(_path(game, 'meta/info.json').read_text(encoding='utf8'))
        if profiles is None or info.get('profile') in profiles: result[name] = (game, info, markers)
    if not result: raise ValueError('no committed games match filters')
    return result


def _sidecars(root, episode_ids, *, observe_directory=None):
    """Scan current files and index sidecars for the supplied committed episodes."""
    episode_ids = set(episode_ids)
    index = {}
    expected_dirs = {''} if observe_directory is not None else None
    if observe_directory is not None:
        observe_directory('')
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        relative = Path(folder).relative_to(root)
        prefix = relative.as_posix() + '/' if relative.parts else ''
        if expected_dirs is not None:
            expected_dirs.discard(prefix.rstrip('/'))
            for name in dirs:
                child = prefix + name
                expected_dirs.add(child)
                observe_directory(child)
        for name in files:
            if name.startswith('.') or name.endswith(('.part', '.tmp')):
                continue
            eid, dot, _ = name.partition('.')
            if dot and eid in episode_ids:
                index.setdefault(eid, []).append(prefix + name)
    if expected_dirs:
        # The current scan keeps its ordinary behavior on skipped directories,
        # but that incomplete snapshot cannot be trusted in another run.
        observe_directory(None)
    return index


def _staging_inventory():
    # Windows enumeration includes plain-file size and timestamps. The signal
    # duration index still needs a direct stat with the complete file identity.
    directories = {}

    def lookup(path):
        parent = path.parent
        if parent not in directories:
            try:
                with os.scandir(parent) as entries:
                    directories[parent] = {entry.name: entry for entry in entries}
            except OSError:
                directories[parent] = {}
        entry = directories[parent].get(path.name)
        if entry is not None:
            try:
                info = entry.stat(follow_symlinks=False)
                if S_ISREG(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400:
                    return info
            except OSError:
                pass
        return path.stat()

    return lookup


def _episode(root, eid, marker_snapshot, sidecars, *, include_audio=True, duration_index=None,
             verify_duration_source=False, inventory_lookup=None):
    validate_episode_id(eid)
    marker = f'meta/episodes/{eid}.parquet'
    row, marker_hash = marker_snapshot
    assets = json.loads(row['assets_json'])
    if not isinstance(assets, dict) or not _required_episode_assets(eid) <= assets.keys():
        raise ValueError('incomplete episode manifest')
    checksums = {**assets, marker: marker_hash}
    files = set(checksums) | set(sidecars.get(eid, ()))
    if not include_audio:
        optional_audio = {p for p in files if p not in assets and
                          (p.split('/')[0] in ('audio', 'game_audio')
                           or Path(p).suffix.lower() in ('.wav','.flac','.mp3','.m4a','.ogg'))}
        files -= optional_audio
    index=f'audio/{eid}.micref'
    shared_mic=None
    if include_audio and index in files:
        from .mic_source import microphone_archive
        path=_path(root,index)
        content=path.read_bytes()
        archive,_,_,checksum=microphone_archive(path,verify=False,content=content)
        shared_mic=(archive.name,checksum,json.loads(content)['archive_episode_count'])
        relative=archive.relative_to(root).as_posix()
        files.add(relative);checksums[relative]=checksum
    inventory = {}
    signal_path = f'signals/{eid}.parquet'
    for relative in sorted(files):
        path = _path(root, relative)
        if relative in assets and path.name.split('.', 1)[0] != eid:
            raise ValueError('source asset checksum/ownership mismatch: '+relative)
        try:
            stat = path.stat() if inventory_lookup is None or relative == signal_path else inventory_lookup(path)
        except (FileNotFoundError, NotADirectoryError):
            stat = None
        if stat is None or not S_ISREG(stat.st_mode):
            issue = 'source asset checksum/ownership mismatch: ' if relative in assets else 'missing episode file: '
            raise ValueError(issue + relative)
        if relative in assets and checksums[relative] is None:
            raise ValueError('source asset checksum/ownership mismatch: '+relative)
        inventory[relative] = dict(size=stat.st_size, sha256=checksums.get(relative))
        if relative == signal_path:
            signal, signal_stat = path, stat
        elif relative == marker:
            marker_mtime = stat.st_mtime_ns
    duration_ns = (_duration_ns(signal, eid) if duration_index is None else
                   duration_index.duration(root, eid, marker_hash, signal, signal_stat, _duration_ns,
                                           signal_hash=str(assets[signal_path]) if verify_duration_source else None))
    return dict(episode_id=eid, seconds=duration_ns/1e9, files=inventory,
                shared_mic=shared_mic, bytes=sum(v['size'] for v in inventory.values()),
                mtime_ns=marker_mtime)


def _duration_ns(path, eid, *, expected_sha=None):
    source = path
    if expected_sha is not None:
        content = path.read_bytes()
        if sha256(content).hexdigest() != expected_sha:
            raise ValueError(f'source asset checksum/ownership mismatch: signals/{eid}.parquet')
        source = pa.BufferReader(content)
    times = pq.read_table(source, columns=['decision_ns']).column(0)
    if pa.types.is_dictionary(times.type):
        times = times.cast(times.type.value_type)
    if (len(times) < 2 or not pa.types.is_integer(times.type) or times.null_count
            or times[0].as_py() < 0
            or not pc.all(pc.greater(times.slice(1), times.slice(0, len(times) - 1))).as_py()):
        raise ValueError('invalid/zero episode duration: '+eid)
    return times[-1].as_py() - times[0].as_py()


def _shared_digest(path, cache):
    if cache is None or path.parent.name!='audio_sessions':
        return digest(path)
    current=path.stat()
    identity=(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns,current.st_ctime_ns)
    if identity not in cache:cache[identity]=digest(path)
    return cache[identity]


def _archive_asset_digest(path, size, shared_digests, cached_digest):
    if (cached_digest is not None and size >= _MIN_CACHED_OUTPUT_BYTES
            and path.suffix.lower() in ('.mp4', '.flac', '.wv')):
        return cached_digest(path)
    return _shared_digest(path, shared_digests)


def _pin_game_audio(root, episode):
    """Use the recorder's checksum for the optional, completed game track."""
    eid = episode['episode_id']
    files = episode['files']
    sidecar = f'game_audio/{eid}.json'
    if sidecar not in files:
        return
    content = _path(root, sidecar).read_bytes()
    try:
        receipt = json.loads(content)
    except ValueError:
        return
    if (not isinstance(receipt, dict) or receipt.get('format') != 'legamer-process-audio-v1'
        or receipt.get('source') != 'process_render_only'):
        return
    codec = receipt.get('codec')
    extension = {'wavpack': 'wv', 'flac': 'flac'}.get(codec) if isinstance(codec, str) else None
    if extension is None or receipt.get('file') != f'{eid}.{extension}':
        return
    media = f'game_audio/{eid}.{extension}'
    checksum = receipt.get('encoded_sha256')
    if media not in files or not isinstance(checksum, str) or len(checksum) != 64:
        return
    if any(char not in '0123456789abcdef' for char in checksum):
        return
    sidecar_digest = sha256(content).hexdigest()
    if (files[media]['sha256'] not in (None, checksum)
        or files[sidecar]['sha256'] not in (None, sidecar_digest)):
        raise ValueError('game audio receipt conflicts with committed assets: '+media)
    files[media]['sha256'] = checksum
    files[sidecar]['sha256'] = sidecar_digest
    episode['game_audio'] = media


def _verify_episode(root, episode, *, unhashed_only=False, shared_digests=None, source_digest=None):
    for relative, record in episode['files'].items():
        if unhashed_only and record['sha256'] is not None:
            continue
        path = _path(root, relative)
        if not path.is_file() or path.stat().st_size != record['size']:
            raise ValueError('source asset size/ownership mismatch: '+relative)
        checksum = _archive_asset_digest(path, record['size'], shared_digests, source_digest)
        if record['sha256'] is not None and checksum != record['sha256']:
            raise ValueError('source asset checksum/ownership mismatch: '+relative)
        record['sha256'] = checksum


def _encode_task_rows(rows, schema):
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), sink, compression='zstd')
    return sink.getvalue().to_pybytes()


def _encode_task_source(source):
    table = pq.read_table(source)
    return _encode_task_rows(table.to_pylist(), table.schema)


def _metadata(source, target=None, *, task_index=None):
    info = _path(source, 'meta/info.json').read_bytes()
    result = {'meta/info.json': info}
    if target is not None and (target/'meta/info.json').exists():
        existing_info = _path(target, 'meta/info.json').read_bytes()
        if json.loads(existing_info.decode('utf8')) != json.loads(info):
            raise ValueError('dataset schema/config mismatch')
        if existing_info == info:
            del result['meta/info.json']
    tasks = source/'meta/tasks.parquet'
    task_rows = None; schema = None
    if tasks.exists():
        tasks = _path(source, 'meta/tasks.parquet')
        if target is None:
            result['meta/tasks.parquet'] = (_encode_task_source(tasks) if task_index is None else
                                            task_index.task_payload(tasks, _encode_task_source))
            return result
        table = pq.read_table(tasks); schema=table.schema
        task_rows = table.to_pylist()
    if target is not None and (target/'meta/tasks.parquet').exists():
        old = pq.read_table(_path(target,'meta/tasks.parquet'))
        if schema is None: schema=old.schema; task_rows=[]
        old_rows = old.to_pylist()
        merged = {r['task_id']:r for r in old_rows}
        for row in task_rows:
            if row['task_id'] in merged and merged[row['task_id']] != row: raise ValueError('task metadata collision')
            merged[row['task_id']] = row
        task_rows = list(merged.values())
        if schema.equals(old.schema, check_metadata=True) and task_rows == old_rows:
            return result
    if task_rows is not None:
        result['meta/tasks.parquet'] = _encode_task_rows(task_rows, schema)
    return result


_MIN_TARGET_REVISION_BYTES = 4 * 1024**2
_MAX_TARGET_REVISIONS = 2048


def _archive_target_digests(cached_digest, revisions):
    local_ntfs = None
    def checked(path, size, shared_digests):
        nonlocal local_ntfs
        if (revisions is None or not _MIN_TARGET_REVISION_BYTES <= size < _MIN_CACHED_OUTPUT_BYTES
                or path.parent.name == 'audio_sessions'
                or (path not in revisions and len(revisions) >= _MAX_TARGET_REVISIONS)):
            return _archive_asset_digest(path, size, shared_digests, cached_digest)
        if local_ntfs is None:
            local_ntfs = _on_local_ntfs(path)
        if not local_ntfs:
            return digest(path)
        stamp = archive_stamp(path)
        saved = revisions.get(path)
        if stamp is not None and saved is not None and stamp == saved[0]:
            return saved[1]
        checksum = digest(path)
        if stamp is not None and archive_stamp(path) == stamp:
            revisions[path] = stamp, checksum
        return checksum
    return checked


def _preflight_target(target, episode, shared_digests=None, *, target_digest=None):
    for relative, expected in episode['files'].items():
        path = _path(target, relative)
        if not path.exists():
            continue
        if not path.is_file() or path.stat().st_size != expected['size']:
            raise ValueError('episode ID/content collision: '+relative)
        checksum = (_shared_digest(path, shared_digests) if target_digest is None
                    else target_digest(path, expected['size'], shared_digests))
        if checksum != expected['sha256']:
            raise ValueError('episode ID/content collision: '+relative)


@contextmanager
def _lock(root):
    root.mkdir(parents=True,exist_ok=True)
    path=root/'.writer.lock'
    fd=open_writer_lease(path)
    try: yield
    finally: close_writer_lease(path,fd)


def _put_bytes(target, relative, payload):
    path=_path(target,relative);path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_name('.'+path.name+'.'+uuid4().hex+'.part')
    try:
        with part.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.replace(part,path)
    finally:
        if part.exists():part.unlink()


def _remote_archive(root):
    if os.name != 'nt':
        return False
    import ctypes
    return ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root.anchor)) == 4


def _copy_episode(source, target, episode, *, verify=True, shared_digests=None, asset_cache=None,
                  target_digest=None, stream_remote=False):
    eid=episode['episode_id'];marker=f'meta/episodes/{eid}.parquet'
    _preflight_target(target,episode,shared_digests,target_digest=target_digest)
    already=(target/marker).is_file()
    eligible = _required_episode_assets(eid) if asset_cache is not None else set()
    if asset_cache is not None:
        if episode['shared_mic'] is not None:
            eligible.add(f"audio_sessions/{episode['shared_mic'][0]}")
        if episode.get('game_audio') is not None:
            eligible.add(episode['game_audio'])
    # Marker is always last; an interrupted copy can only leave uncommitted assets.
    for relative in sorted(episode['files'],key=lambda p:(p==marker,p)):
        path=_path(target,relative);expected=episode['files'][relative]
        if path.exists():continue
        src=_path(source,relative);path.parent.mkdir(parents=True,exist_ok=True)
        part=path.with_name('.'+path.name+'.'+uuid4().hex+'.part')
        try:
            stamp = archive_stamp(src) if relative in eligible and expected['size'] >= MIN_ASSET_BYTES else None
            hit = stamp is not None and asset_cache.restore(src,stamp,expected,part)
            verified = hit
            if verify and not hit and stamp is not None and stream_remote:
                verified = asset_cache.remember(src,stamp,expected,src,part=part)
            if not verified:
                shutil.copyfile(src,part)
            with part.open('r+b') as stream:os.fsync(stream.fileno())
            if part.stat().st_size != expected['size']:
                raise ValueError('copied asset checksum mismatch: '+relative)
            if verify and not verified:
                if not stream_remote and stamp is not None and archive_stamp(src) == stamp:
                    verified = asset_cache.remember(src,stamp,expected,part)
                if not verified and digest(part) != expected['sha256']:
                    raise ValueError('copied asset checksum mismatch: '+relative)
            shutil.copystat(src,part);os.replace(part,path)
        finally:
            if part.exists():part.unlink()
    return already


def _prune_completion_receipts(source, archived, pruned):
    """Remove matching receipts only when every output was verified in the archive."""
    from .video_import import _receipt_checksum

    removed = 0
    for dirname, field in (('.distill-completed', 'record'), ('meta/video-imports-v1', 'body')):
        try:
            folder = source / dirname
            if folder.resolve() != folder or not folder.is_dir():
                continue
            for receipt in folder.glob('*.json'):
                try:
                    key = receipt.stem
                    if (len(key) != 64 or any(c not in '0123456789abcdef' for c in key)
                            or receipt.resolve() != receipt or receipt.is_symlink()):
                        continue
                    envelope = json.loads(receipt.read_bytes())
                    body = envelope[field]
                    if body['key'] != key or envelope['sha256'] != _receipt_checksum(body):
                        continue
                    if field == 'record':
                        eid = validate_episode_id(body['episode'])
                        markers = {eid: body['files'][f'meta/episodes/{eid}.parquet']}
                    else:
                        if body['result']['root'] != str(source):
                            continue
                        markers = body['markers']
                        episodes = body['result']['episodes']
                        if (not isinstance(markers, dict) or not isinstance(episodes, list)
                                or len(episodes) != len(markers) or set(episodes) != set(markers)):
                            continue
                    if pruned.isdisjoint(markers):
                        continue
                    for eid, expected in markers.items():
                        relative = f'meta/episodes/{validate_episode_id(eid)}.parquet'
                        try:
                            _path(source, relative).lstat()
                        except FileNotFoundError:
                            if digest(_path(archived, relative)) == expected:
                                continue
                        break
                    else:
                        receipt.unlink()
                        removed += 1
                except (OSError, RuntimeError, KeyError, TypeError, ValueError):
                    continue
        except (OSError, RuntimeError, ValueError):
            continue
    return removed


def archive_game_episodes(source_root, archive_root, *, games=None, verify_sha256=True, prune_source=False):
    source=Path(source_root).resolve();archive=Path(archive_root).resolve();_separate(source,archive)
    index_session = (staging_index(source.parent, database_name='.legamer-archive-index.sqlite3')
                     if not prune_source and source.parent != source and _on_local_ntfs(source.parent)
                     else nullcontext())
    with ((nullcontext() if prune_source else video_asset_digest_session(batch_writes=True)) as cached_digest,
          index_session as duration_index):
        plan=[]
        target_revisions = {}
        for name,(game,_,markers) in _games(source,games,observe_empty=None if duration_index is None else duration_index.reconcile_empty_game).items():
            target=_path(archive,name)
            target_digest = _archive_target_digests(cached_digest, None if prune_source else target_revisions)
            _metadata(game,target)
            episode_ids = {eid for eid, _ in markers}
            if duration_index is not None:
                duration_index.observe_episode_inventory(game, episode_ids)
            index = (_sidecars(game, episode_ids) if duration_index is None
                     else duration_index.sidecars(game, episode_ids, _sidecars))
            episodes=[_episode(game,eid,marker,index,duration_index=duration_index,
                               verify_duration_source=True) for eid,marker in markers]
            shared_digests={}
            for episode in episodes:
                _verify_episode(game,episode,shared_digests=shared_digests,source_digest=cached_digest)
                _preflight_target(target,episode,shared_digests,target_digest=target_digest)
            plan.append((name,game,target,episodes,target_digest))
        result=dict(copied_episodes=0,skipped_episodes=0,pruned_episodes=0,games={})
        for name,game,target,episodes,target_digest in plan:
            with _lock(target):
                pruned = set()
                # Recheck metadata/identity under the destination writer lock.
                metadata=_metadata(game,target)
                for relative,payload in metadata.items():_put_bytes(target,relative,payload)
                shared_digests={}
                for position, episode in enumerate(episodes, 1):
                    skipped=_copy_episode(game,target,episode,verify=verify_sha256 or prune_source,
                                          shared_digests=shared_digests,target_digest=target_digest)
                    result['skipped_episodes' if skipped else 'copied_episodes']+=1
                    if prune_source:
                        with _lock(game):
                            for relative,expected in episode['files'].items():
                                for base in (game,target):
                                    path=_path(base,relative)
                                    if path.stat().st_size!=expected['size'] or _shared_digest(path,shared_digests)!=expected['sha256']:
                                        raise ValueError('prune verification failed: '+relative)
                            # Hide source episode first, never expose a partially pruned committed episode.
                            marker = f"meta/episodes/{episode['episode_id']}.parquet"
                            _path(game,marker).unlink()
                            for relative in episode['files']:
                                if relative != marker and not relative.startswith('audio_sessions/'):
                                    _path(game,relative).unlink()
                            pruned.add(episode['episode_id'])
                            result['pruned_episodes']+=1
                            if position == len(episodes):
                                removed = _prune_completion_receipts(game, target, pruned)
                                result['pruned_receipts'] = result.get('pruned_receipts', 0) + removed
                result['games'][name]=dict(episodes=len(episodes),seconds=sum(e['seconds'] for e in episodes),bytes=sum({p:v['size'] for e in episodes for p,v in e['files'].items()}.values()))
    return result


def stage_from_archive(archive_root, staging_root, *, seconds_per_game=3600., game_seconds=None,
                       games=None, allowed_profiles=None, seed=0, selection='random', max_bytes=None, include_audio=False, local_cache=None, cache_max_bytes=32*1024**3):
    archive=Path(archive_root).resolve();staging=Path(staging_root).resolve();_separate(archive,staging)
    if staging.exists():raise FileExistsError('staging destination exists; clean it explicitly first')
    if local_cache is not None:
        local_cache = Path(local_cache).absolute()
        if local_cache.resolve() != local_cache or (os.name == 'nt' and local_cache.drive.startswith('\\')):
            raise ValueError('asset cache requires an unlinked local SQLite path')
        _separate(archive,local_cache)
        _separate(staging,local_cache)
        if type(cache_max_bytes) is not int or cache_max_bytes<0:
            raise ValueError('nonnegative cache byte budget required')
    if selection not in ('random','newest','sequential'):raise ValueError('unknown selection')
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes<0):raise ValueError('invalid byte budget')
    limits=dict(game_seconds or {})
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in (seconds_per_game,*limits.values())):
        raise ValueError('nonnegative finite durations required')
    rng=np.random.default_rng(seed);plan=[];manifest=dict(format=FORMAT,created_at=datetime.now(timezone.utc).isoformat(),
        archive_root=str(archive),staging_root=str(staging),seed=seed,selection=selection,games={},files={})
    with staging_index(staging.parent) as duration_index:
        available=_games(archive,games,allowed_profiles,
                         catalog=None if duration_index is None else duration_index.markers,
                         observe_empty=None if duration_index is None else duration_index.reconcile_empty_game)
        if set(limits)-set(available):raise ValueError('game_seconds refers to an unselected game')
        for name,(game,info,markers) in available.items():
            episode_ids = {eid for eid, _ in markers}
            if duration_index is not None:
                duration_index.observe_episode_inventory(game, episode_ids)
            index = (_sidecars(game, episode_ids) if duration_index is None
                     else duration_index.sidecars(game, episode_ids, _sidecars))
            inventory_lookup = _staging_inventory() if os.name == 'nt' else None
            episodes = [_episode(game, eid, marker, index, include_audio=include_audio,
                                 duration_index=duration_index, inventory_lookup=inventory_lookup)
                        for eid, marker in markers]
            if selection=='random':rng.shuffle(episodes)
            elif selection=='newest':episodes.sort(key=lambda e:(-e['mtime_ns'],e['episode_id']))
            else:episodes.sort(key=lambda e:e['episode_id'])
            selected=[];seconds=0.;goal=limits.get(name,seconds_per_game)
            for episode in episodes:
                if seconds>=goal:break
                # Pin optional sidecars now. Files with known digests are verified
                # against the local copy before the private staging tree is published.
                if include_audio:
                    _pin_game_audio(game, episode)
                _verify_episode(game, episode, unhashed_only=True)
                selected.append(episode);seconds+=episode['seconds']
            if not selected:continue
            metadata=_metadata(game, task_index=duration_index)
            manifest['games'][name]=dict(episode_ids=[e['episode_id'] for e in selected],seconds=seconds,
                                         bytes=sum({key:value['size'] for e in selected for key,value in e['files'].items()}.values())+sum(len(p) for p in metadata.values()),
                                         shortfall_seconds=max(0.,goal-seconds),profile=info['profile'])
            for relative,payload in metadata.items():manifest['files'][name+'/'+relative]=len(payload)
            for episode in selected:
                for relative,record in episode['files'].items():manifest['files'][name+'/'+relative]=record['size']
            plan.append((name,game,metadata,selected))
    if not plan:raise ValueError('duration targets select no episodes')
    if include_audio:
        from collections import Counter
        microphone_archives=Counter(e['shared_mic'] for *_, episodes in plan for e in episodes if e['shared_mic'])
        if any(selected!=expected for (_,_,expected),selected in microphone_archives.items()):
            raise ValueError('select every episode in each shared microphone recording, or omit optional audio')
    manifest['total_bytes']=sum(manifest['files'].values())
    payload=json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf8')
    required=manifest['total_bytes']+len(payload)
    if max_bytes is not None and required>max_bytes:raise ValueError(f'staging byte budget exceeded: {required} > {max_bytes}')
    # Build the whole selected cohort privately. No half-cohort is discoverable at the requested path.
    staging.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.'+staging.name+'-staging-',dir=staging.parent) as temp:
        private=Path(temp).resolve()
        if private.parent!=staging.parent or not private.name.startswith('.'+staging.name+'-staging-'):
            raise ValueError('invalid private staging path')
        stream_remote = local_cache is not None and _remote_archive(archive)
        with staging_asset_cache(local_cache,cache_max_bytes) as asset_cache:
            for name,game,metadata,episodes in plan:
                target=_path(private,name)
                for relative,data in metadata.items():_put_bytes(target,relative,data)
                shared_digests={}
                for episode in episodes:
                    _copy_episode(game,target,episode,shared_digests=shared_digests,asset_cache=asset_cache,
                                  stream_remote=stream_remote)
        _put_bytes(private,'staging_manifest.json',payload)
        # Windows can briefly deny the directory rename immediately after writes.
        # Retry the whole-tree publication without rebuilding or exposing partial data.
        for delay in (.05, .1, .2, None):
            if staging.exists():
                raise FileExistsError(staging)
            try:
                os.replace(private, staging)
                break
            except PermissionError as error:
                if delay is None or getattr(error, 'winerror', None) not in (5, 32):
                    raise
                sleep(delay)
    return dict(root=str(staging),total_bytes=manifest['total_bytes'],manifest_bytes=len(payload),games=manifest['games'])


def clean_staging(staging_root):
    """Delete exactly a complete managed tree; refuse extra files, links or source overlap."""
    given=Path(staging_root).absolute();root=given.resolve()
    if given!=root or root==Path(root.anchor):raise ValueError('unsafe staging cleanup root')
    marker=root/'staging_manifest.json'
    if not marker.is_file():raise ValueError('staging manifest required')
    manifest=json.loads(marker.read_text(encoding='utf8'))
    if manifest.get('format')!=FORMAT or manifest.get('staging_root')!=str(root):raise ValueError('invalid staging manifest')
    _separate(root,Path(manifest['archive_root']).resolve())
    files=manifest.get('files')
    if not isinstance(files,dict) or not files:raise ValueError('invalid staging ownership list')
    paths=[_path(root,relative) for relative in files]
    expected={p.relative_to(root).as_posix() for p in paths}|{'staging_manifest.json'}
    actual=set();dirs=[]
    for folder,children,names in os.walk(root,followlinks=False):
        for name in children:
            path=Path(folder)/name
            if path.is_symlink() or path.resolve()!=path:raise ValueError('linked staging directory')
            dirs.append(path)
        for name in names:
            path=Path(folder)/name
            if path.is_symlink() or path.resolve()!=path:raise ValueError('linked staging file')
            actual.add(path.relative_to(root).as_posix())
    if actual!=expected:raise ValueError('staging contains missing/unmanaged files; cleanup refused')
    # All absolute paths were checked under this exact manifest-owned root above.
    for path in paths:path.unlink()
    marker.unlink()
    for path in sorted(dirs,key=lambda p:len(p.parts),reverse=True):path.rmdir()
    root.rmdir()
    return dict(root=str(root),removed_files=len(paths)+1)
