# NAS archive → local training staging

`legamer.dataset.staging` operates on the existing committed Parquet episode marker and its asset manifest. It uses ordinary filesystem I/O; there is no SMB client, background sync, torch, Qt, GPU allocation, or automatic NAS discovery.

```powershell
# Explicit operator action: copy committed recordings to the cold archive.
python scripts/stage_dataset.py archive --source E:\recordings --archive \\your-nas\datasets\legamer

# Select a local cohort before training (GiB budget, not decimal GB).
python scripts/stage_dataset.py stage --archive \\your-nas\datasets\legamer --staging E:\datasets\legamer_hot --seconds-per-game 3600 --game-seconds example_game=1800 --seed 42 --selection random --max-gb 100 --profile game_raw_counts

# After consumers close their open files:
python scripts/stage_dataset.py clean --staging E:\datasets\legamer_hot
```

These examples are commands for the operator. Implementation tests use disposable local directories only; no real NAS has been written or deleted by the tests.

## Archive

`archive_game_episodes(source_root, archive_root, games=None, verify_sha256=True, prune_source=False)` discovers game folders (or a single game root) using the existing dataset discovery function. Only finalized `meta/episodes/<eid>.parquet` markers are candidates. Required manifest assets include `videos/screen`, `frames/screen`, `signals`, `annotations/outcomes`, and `raw/events`. Existing checksums are validated. Other non-hidden `<eid>.*` sidecars anywhere below the game root are included: feedback, goals, audio, and custom sidecars. Hidden/pending directories, `.writer.lock`, `.part`, and `.tmp` files are excluded.

Root `meta/info.json` must match semantically on both sides. Task tables are merged by `task_id`; conflicting definitions fail. All selected games' schemas and existing destination file identities are checked before copying starts. Source and destination trees must not overlap; manifest paths and linked paths escaping the root are refused.

Files copy to unique `.part` files beside their destination, flush and optionally SHA256-check, then `os.replace`. Episode markers publish last. Destination writer leases exclude active dataset writers and are released by the OS when a process exits. On POSIX the managed lock file stays in place so every contender uses the same inode. An unmarked legacy POSIX lock requires operator verification before removal. NAS shares must support the client OS file-locking semantics. Upgrade legacy POSIX writers on all clients before using a shared archive, because the retained marker blocks versions that reserve the name with exclusive creation. A failed copy may leave uncommitted assets; a retry accepts identical assets and finishes the missing ones. Existing episode IDs with any different file content fail instead of overwriting. Optional sidecars are additive: an extra archived sidecar is retained, never removed to mirror a source deletion. Mutable annotations should be finalized before archiving; changed annotations with the same episode ID are a collision requiring an explicit operator decision.

Source and destination MP4, FLAC and WavPack files of at least 16 MiB can
reuse their SHA-256 during non-pruning archive retries on local fixed NTFS.
A file change invalidates the cache. Pruning checks both sides directly,
including when a file was previously verified.

**`--prune-source` is OFF.** When explicitly requested, copying and SHA256 verification are mandatory even if the API caller disables ordinary transfer verification. Every source/destination episode file is checked before deleting any source file. A source writer lock is acquired for the prune. The source marker is removed first, then only that episode's inventoried files; root info/tasks and uncommitted data remain. Stop recording and sidecar writers before pruning. A failed delete can leave source orphans, but verified archive data remains complete. Never point this option at an unreviewed source.

## Select the local cohort

`stage_from_archive(archive_root, staging_root, seconds_per_game=3600, game_seconds=None, games=None, allowed_profiles=None, seed=0, selection='random', max_bytes=None, include_audio=False)` selects whole episodes until each game's duration target is met. Episode duration is the strictly increasing `decision_ns` range in its signals. A corrupt/zero-duration episode fails explicitly. Whole segments may overshoot the requested duration; insufficient supply reports `shortfall_seconds`. A target of zero excludes that game. `random` is deterministic for the same archive, seed, and filters; `sequential` uses episode ID order; `newest` uses marker mtime with ID tie-breaking. Archive copying preserves original marker mtime.

Candidates are selected using metadata/file sizes; full media checksums are read only for selected episodes. Audio sidecars are excluded by default; `--include-audio` includes them. A file referenced by a mandatory asset manifest is always kept, even if it is audio, to preserve that manifest. Goals may retain provenance references to omitted audio; enable audio when offline alignment needs the waveform.

The selected episode bytes, root metadata, and staging manifest are budgeted **before any staging writes**. Exceeding `max_bytes` fails; no silent cohort shrinking. `--max-gb` is GiB. `total_bytes` in the result/manifest counts all payload/metadata files; `manifest_bytes` in the result accounts for the manifest itself.

The entire cohort builds in a private sibling folder on the same volume, including the `staging_manifest.json`, then renames to the requested staging root. The root must not already exist. This prevents previous cohorts from leaking into the new dataset; explicitly clean the previous managed cohort first. A synchronous copy error removes the private directory. A killed process may leave a private `.NAME-staging-*` diagnostic directory outside the published root; it is never a published dataset or an automatic cleanup target.

The manifest records format `legamer-staging-v1`, creation time, archive/local roots, seed, selection, selected episodes, seconds/bytes, shortfalls, profiles, and the exact owned file list.

When staging overlapping cohorts from the same archive, opt in with
`--local-cache E:\datasets\legamer-stage-assets.sqlite3`. Committed assets
and shared microphone FLACs or game-audio FLAC/WavPack tracks selected with
`--include-audio` can be reused at sizes of at least 64 KiB, after checking the archive file's current identity
and the SHA-256 of the cached bytes. All episodes referencing a shared
microphone recording still need to be staged together. Windows checks the change timestamp
reported by the file handle. If the filesystem cannot report a usable stamp,
the normal archive transfer path applies. For a Windows remote drive, a cache
miss can copy, hash and populate the cache in one pass. Local drives use their
native copy path. Game audio with a recorder checksum
is verified against its receipt. Legacy game tracks without that receipt use the
ordinary source verification and copy. The cache copies independent local files into the cohort and does not alter archive or cleanup ownership.
`--cache-max-gb` limits cached payloads (default 32 GiB). When admitting a new
verified asset, the cache removes the oldest stored objects and their aliases
until it has enough room. The cache also applies a lowered limit when it
opens, before serving any hits. A zero limit clears cached payload and stages
directly from the archive. Reads leave the eviction order unchanged. An asset
larger than the budget is copied without caching. A failed admission rolls
back its evictions. The main SQLite file has an additional allowance of
1 MiB or 6.25% of the payload budget, whichever is larger. Temporary journals
are separate. SQLite reuses freed pages during ordinary operation and compacts
an owned database above the file ceiling when enough pages can be reclaimed.
An unavailable cache falls back to verified archive reads. Close staging jobs
before deleting an unneeded cache. The disposable database may contain
recording data.

## Train locally

```python
from legamer.dataset.mixed import MixedGameDataset
from legamer.dataset.window import LeGamerWindowDataset
from legamer.adapters.trainer import MixedGameTrainer

mixed = MixedGameDataset('E:/datasets/legamer_hot', allowed_profiles=('game_raw_counts',))
# Construct policy with action_profile='game_raw_counts' for this dataset.
trainer = MixedGameTrainer(policy, 'E:/datasets/legamer_hot',
                           allowed_profiles=('game_raw_counts',), stage='base')
```

Training reads local segment assets; it does not random-seek NAS media. Profile filters must match the policy; raw mouse counts and client pixels are not interchangeable. Staging copies data, not a train/eval split definition; preserve source split metadata and use disjoint held-out episodes when evaluating.

## Clean only managed staging

`clean_staging(root)` requires the format marker, matching recorded absolute staging root, disjoint archive root, and the exact recorded file inventory. It refuses links and any missing or additional file, including user notes or newly generated statistics. Resolve such additions explicitly before cleanup; it does not silently delete them. After validation it unlinks only inventoried files, then removes empty directories and the root. It never recursively deletes an arbitrary directory merely because the folder name looks like a cache.

Actual NAS permissions, SMB interruption behavior, latency, and large-copy throughput are untested. Local synthetic integration tests validate asset bytes, idempotence/collision, prune retention, duration selection, budget failure, optional sidecars, real replay/window/mixed loaders, CLI and cleanup ownership.
