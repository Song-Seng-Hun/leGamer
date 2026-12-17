"""Report logical bytes and modification times for leGamer caches under supplied paths."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import stat


_CACHE_DIRS = {
    '.aligned-label-cache', '.dialogue-cache', '.dialogue-feedback-cache', '.distill-completed',
    '.dialogue-timeline-cache', '.feedback-range-cache', '.idm-predictions',
    '.idm-triplet-cache', '.raw-training-tick-cache', '.replay-event-cache', '.replay-frame-cache',
    '.grade-embedding-scores', '.grade-embeddings', '.grade-matches',
    '.grade-references', '.grade-roi-scores',
}
_CACHE_TABLES = {
    'context_receipts_v1', 'decode_rows', 'durations_v1', 'event_proofs_v1',
    'idm_frozen_features_v1', 'japanese_scores', 'action_labels', 'markers_v1',
    'responses_v1', 'rgb_blocks', 'rgb_v1', 'rl_episode_advantages_v1',
    'rl_frozen_scores_v1', 'scene_images_v1', 'scene_scores', 'scores_v1', 'sidecar_inventory_v1',
    'spans_v1', 'stage_object_v1', 'streams_v1', 'task_metadata_v1',
    'validated_stt_v1', 'weight_hashes_v1', 'window_receipts_v1',
}


def inventory(paths):
    entries, identities, errors = {}, set(), []
    roots = sorted({Path(os.path.abspath(path)) for path in paths},
                   key=lambda path: (len(path.parts), path))
    covered = set()
    explicit_paths = set(roots)

    def add(path, owner, kind, info):
        identity = (info.st_dev, info.st_ino) if info.st_ino else path
        if identity in identities:
            return
        identities.add(identity)
        row = entries.setdefault(owner, dict(path=str(owner), kind=kind, files=0, bytes=0,
                                             latest_mtime_ns=info.st_mtime_ns))
        row['files'] += 1
        row['bytes'] += info.st_size
        row['latest_mtime_ns'] = max(row['latest_mtime_ns'], info.st_mtime_ns)

    for root in roots:
        if any(parent in covered for parent in root.parents):
            continue
        try:
            if root.resolve() != root:
                errors.append(dict(path=str(root), error='linked root omitted'))
                continue
        except (OSError, RuntimeError) as exc:
            errors.append(dict(path=str(root), error=str(exc)))
            continue
        cache_dir = next((p for p in root.parents if p.name.casefold() in _CACHE_DIRS), None)
        pending = [(root, cache_dir)]
        while pending:
            path, cache_dir = pending.pop()
            try:
                info = path.lstat()
                if (stat.S_ISLNK(info.st_mode)
                        or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    continue
                if stat.S_ISDIR(info.st_mode):
                    cache_dir = cache_dir or (path if path.name.casefold() in _CACHE_DIRS else None)
                    with os.scandir(path) as items:
                        pending.extend((Path(item.path), cache_dir) for item in items)
                    if path == root:
                        covered.add(root)
                elif stat.S_ISREG(info.st_mode):
                    if cache_dir is not None:
                        add(path, cache_dir, 'cache_directory', info)
                    elif path.name == 'ffmpeg-probes-v1.json':
                        add(path, path, 'probe_cache', info)
                    elif path in explicit_paths or path.suffix.casefold() in {'.sqlite3', '.sqlite', '.db'}:
                        sidecars = {}
                        for suffix in ('-wal', '-shm', '-journal'):
                            sidecar = path.with_name(path.name + suffix)
                            try:
                                sidecar_info = sidecar.lstat()
                            except FileNotFoundError:
                                continue
                            if (stat.S_ISREG(sidecar_info.st_mode)
                                    and not getattr(sidecar_info, 'st_file_attributes', 0)
                                    & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                                sidecars[suffix] = sidecar, sidecar_info
                        wal_live = '-wal' in sidecars and sidecars['-wal'][1].st_size > 32
                        # Immutable reads do not create sidecars and only inspect the checkpointed schema.
                        try:
                            with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
                                tables = {name for name, in db.execute(
                                    "SELECT name FROM sqlite_master WHERE type='table'")}
                        except sqlite3.Error:
                            if not wal_live:
                                raise
                            tables = set()
                        if tables & _CACHE_TABLES or wal_live:
                            kind = 'sqlite_cache' if tables & _CACHE_TABLES else 'sqlite_unclassified_wal'
                            add(path, path, kind, info)
                            for sidecar, sidecar_info in sidecars.values():
                                add(sidecar, path, kind, sidecar_info)
            except (OSError, sqlite3.Error) as exc:
                errors.append(dict(path=str(path), error=str(exc)))

    rows = sorted(entries.values(), key=lambda row: (-row['bytes'], row['path']))
    for row in rows:
        row['latest_modified_utc'] = datetime.fromtimestamp(
            row.pop('latest_mtime_ns') / 1_000_000_000, timezone.utc
        ).isoformat()
    unclassified = [row for row in rows if row['kind'] == 'sqlite_unclassified_wal']
    caches = [row for row in rows if row['kind'] != 'sqlite_unclassified_wal']
    return dict(roots=[str(root) for root in roots], total_bytes=sum(row['bytes'] for row in caches),
                unclassified_bytes=sum(row['bytes'] for row in unclassified),
                entries=caches, unclassified=unclassified, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path, help='dataset/cache root or SQLite cache file')
    report = inventory(parser.parse_args().paths)
    print(json.dumps(report, indent=2))
    return 1 if report['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
