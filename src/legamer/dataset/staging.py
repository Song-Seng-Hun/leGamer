"""Committed episode archive and bounded hot staging. No torch, Qt or network client."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4
import json
import math
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .mixed import _discover_games
from .recorder import digest
from .replay import _read_marker_with_digest, _required_episode_assets
from ..core.profiles import ActionProfile
from ..core.episode_id import validate_episode_id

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


def _read_staging_marker(path):
    root = path.parents[2]
    checked = _path(root, path.relative_to(root).as_posix())
    return _read_marker_with_digest(checked)


def _games(root, games, allowed_profiles=None):
    found = {name: (game, markers) for name, game, markers in
             _discover_games(root, marker_reader=_read_staging_marker)}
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


def _sidecars(root):
    """One tree walk per game; hidden/pending/temporary paths are never candidates."""
    index = {}
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for name in files:
            if name.startswith('.') or name.endswith(('.part','.tmp')): continue
            eid, dot, suffix = name.partition('.')
            if dot:
                relative = (Path(folder)/name).relative_to(root).as_posix()
                index.setdefault(eid, []).append(relative)
    return index


def _episode(root, eid, marker_snapshot, sidecars, *, include_audio=True):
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
                          (p.split('/')[0]=='audio' or Path(p).suffix.lower() in ('.wav','.flac','.mp3','.m4a','.ogg'))}
        files -= optional_audio
    inventory = {}
    for relative in sorted(files):
        path = _path(root, relative)
        if relative in assets and (path.name.split('.',1)[0] != eid or not path.is_file()):
            raise ValueError('source asset checksum/ownership mismatch: '+relative)
        if not path.is_file(): raise ValueError('missing episode file: '+relative)
        if relative in assets and checksums[relative] is None:
            raise ValueError('source asset checksum/ownership mismatch: '+relative)
        inventory[relative] = dict(size=path.stat().st_size, sha256=checksums.get(relative))
    times = pq.read_table(_path(root,f'signals/{eid}.parquet'), columns=['decision_ns']).column(0).to_pylist()
    if (len(times)<2 or any(type(t) is not int or t<0 for t in times)
            or any(b<=a for a,b in zip(times,times[1:]))): raise ValueError('invalid/zero episode duration: '+eid)
    return dict(episode_id=eid, seconds=(times[-1]-times[0])/1e9, files=inventory,
                bytes=sum(v['size'] for v in inventory.values()), mtime_ns=_path(root,marker).stat().st_mtime_ns)


def _verify_episode(root, episode):
    for relative, record in episode['files'].items():
        path = _path(root, relative)
        if not path.is_file() or path.stat().st_size != record['size']:
            raise ValueError('source asset size/ownership mismatch: '+relative)
        checksum = digest(path)
        if record['sha256'] is not None and checksum != record['sha256']:
            raise ValueError('source asset checksum/ownership mismatch: '+relative)
        record['sha256'] = checksum


def _metadata(source, target=None):
    info = _path(source,'meta/info.json').read_bytes()
    if target is not None and (target/'meta/info.json').exists():
        if json.loads((target/'meta/info.json').read_text(encoding='utf8')) != json.loads(info):
            raise ValueError('dataset schema/config mismatch')
    tasks = source/'meta/tasks.parquet'
    task_rows = None; schema = None
    if tasks.exists():
        table = pq.read_table(_path(source,'meta/tasks.parquet')); schema=table.schema
        task_rows = table.to_pylist()
    if target is not None and (target/'meta/tasks.parquet').exists():
        old = pq.read_table(_path(target,'meta/tasks.parquet'))
        if schema is None: schema=old.schema; task_rows=[]
        merged = {r['task_id']:r for r in old.to_pylist()}
        for row in task_rows:
            if row['task_id'] in merged and merged[row['task_id']] != row: raise ValueError('task metadata collision')
            merged[row['task_id']] = row
        task_rows = list(merged.values())
    result = {'meta/info.json':info}
    if task_rows is not None:
        sink = pa.BufferOutputStream(); pq.write_table(pa.Table.from_pylist(task_rows,schema=schema),sink,compression='zstd')
        result['meta/tasks.parquet'] = sink.getvalue().to_pybytes()
    return result


def _preflight_target(target, episode):
    for relative, expected in episode['files'].items():
        path = _path(target, relative)
        if path.exists() and (not path.is_file() or path.stat().st_size!=expected['size'] or digest(path)!=expected['sha256']):
            raise ValueError('episode ID/content collision: '+relative)


@contextmanager
def _lock(root):
    root.mkdir(parents=True,exist_ok=True)
    path=root/'.writer.lock';fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try: yield
    finally: os.close(fd);path.unlink()


def _put_bytes(target, relative, payload):
    path=_path(target,relative);path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_name('.'+path.name+'.'+uuid4().hex+'.part')
    try:
        with part.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.replace(part,path)
    finally:
        if part.exists():part.unlink()


def _copy_episode(source, target, episode, *, verify=True):
    eid=episode['episode_id'];marker=f'meta/episodes/{eid}.parquet'
    _preflight_target(target,episode)
    already=(target/marker).is_file()
    # Marker is always last; an interrupted copy can only leave uncommitted assets.
    for relative in sorted(episode['files'],key=lambda p:(p==marker,p)):
        path=_path(target,relative);expected=episode['files'][relative]
        if path.exists():continue
        src=_path(source,relative);path.parent.mkdir(parents=True,exist_ok=True)
        part=path.with_name('.'+path.name+'.'+uuid4().hex+'.part')
        try:
            shutil.copyfile(src,part)
            with part.open('r+b') as stream:os.fsync(stream.fileno())
            if part.stat().st_size!=expected['size'] or (verify and digest(part)!=expected['sha256']):
                raise ValueError('copied asset checksum mismatch: '+relative)
            shutil.copystat(src,part);os.replace(part,path)
        finally:
            if part.exists():part.unlink()
    return already


def archive_game_episodes(source_root, archive_root, *, games=None, verify_sha256=True, prune_source=False):
    source=Path(source_root).resolve();archive=Path(archive_root).resolve();_separate(source,archive)
    plan=[]
    for name,(game,_,markers) in _games(source,games).items():
        target=_path(archive,name);metadata=_metadata(game,target)
        index=_sidecars(game)
        episodes=[_episode(game,eid,marker,index) for eid,marker in markers]
        for episode in episodes:
            _verify_episode(game,episode)
            _preflight_target(target,episode)
        plan.append((name,game,target,metadata,episodes))
    result=dict(copied_episodes=0,skipped_episodes=0,pruned_episodes=0,games={})
    for name,game,target,metadata,episodes in plan:
        with _lock(target):
            # Recheck metadata/identity under the destination writer lock.
            metadata=_metadata(game,target)
            for relative,payload in metadata.items():_put_bytes(target,relative,payload)
            for episode in episodes:
                skipped=_copy_episode(game,target,episode,verify=verify_sha256 or prune_source)
                result['skipped_episodes' if skipped else 'copied_episodes']+=1
                if prune_source:
                    with _lock(game):
                        for relative,expected in episode['files'].items():
                            for base in (game,target):
                                path=_path(base,relative)
                                if path.stat().st_size!=expected['size'] or digest(path)!=expected['sha256']:
                                    raise ValueError('prune verification failed: '+relative)
                        # Hide source episode first, never expose a partially pruned committed episode.
                        _path(game,f"meta/episodes/{episode['episode_id']}.parquet").unlink()
                        for relative in episode['files']:
                            if relative!=f"meta/episodes/{episode['episode_id']}.parquet":_path(game,relative).unlink()
                        result['pruned_episodes']+=1
            result['games'][name]=dict(episodes=len(episodes),seconds=sum(e['seconds'] for e in episodes),bytes=sum(e['bytes'] for e in episodes))
    return result


def stage_from_archive(archive_root, staging_root, *, seconds_per_game=3600., game_seconds=None,
                       games=None, allowed_profiles=None, seed=0, selection='random', max_bytes=None, include_audio=False):
    archive=Path(archive_root).resolve();staging=Path(staging_root).resolve();_separate(archive,staging)
    if staging.exists():raise FileExistsError('staging destination exists; clean it explicitly first')
    if selection not in ('random','newest','sequential'):raise ValueError('unknown selection')
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes<0):raise ValueError('invalid byte budget')
    limits=dict(game_seconds or {})
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in (seconds_per_game,*limits.values())):
        raise ValueError('nonnegative finite durations required')
    available=_games(archive,games,allowed_profiles)
    if set(limits)-set(available):raise ValueError('game_seconds refers to an unselected game')
    rng=np.random.default_rng(seed);plan=[];manifest=dict(format=FORMAT,created_at=datetime.now(timezone.utc).isoformat(),
        archive_root=str(archive),staging_root=str(staging),seed=seed,selection=selection,games={},files={})
    for name,(game,info,markers) in available.items():
        index=_sidecars(game);episodes=[_episode(game,eid,marker,index,include_audio=include_audio) for eid,marker in markers]
        if selection=='random':rng.shuffle(episodes)
        elif selection=='newest':episodes.sort(key=lambda e:(-e['mtime_ns'],e['episode_id']))
        else:episodes.sort(key=lambda e:e['episode_id'])
        selected=[];seconds=0.;goal=limits.get(name,seconds_per_game)
        for episode in episodes:
            if seconds>=goal:break
            _verify_episode(game,episode)
            selected.append(episode);seconds+=episode['seconds']
        if not selected:continue
        metadata=_metadata(game)
        manifest['games'][name]=dict(episode_ids=[e['episode_id'] for e in selected],seconds=seconds,
                                     bytes=sum(e['bytes'] for e in selected)+sum(len(p) for p in metadata.values()),
                                     shortfall_seconds=max(0.,goal-seconds),profile=info['profile'])
        for relative,payload in metadata.items():manifest['files'][name+'/'+relative]=len(payload)
        for episode in selected:
            for relative,record in episode['files'].items():manifest['files'][name+'/'+relative]=record['size']
        plan.append((name,game,metadata,selected))
    if not plan:raise ValueError('duration targets select no episodes')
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
        for name,game,metadata,episodes in plan:
            target=_path(private,name)
            for relative,data in metadata.items():_put_bytes(target,relative,data)
            for episode in episodes:_copy_episode(game,target,episode)
        _put_bytes(private,'staging_manifest.json',payload)
        # Refuse replacement of any existing user directory, including an empty one.
        if staging.exists():raise FileExistsError(staging)
        os.replace(private,staging)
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
