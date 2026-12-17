# Lumine2 local import

Source: [LumineResearch/Lumine2-data](https://huggingface.co/datasets/LumineResearch/Lumine2-data), CC BY 4.0 according to the supplied dataset contract. Retain source attribution/license and check the current upstream card before redistribution. Game UI is commonly Chinese; mix Korean/English real recordings after base motor training.

Download only one or two shards for the intended game, using the upstream Files tab or your existing Hugging Face download tool. The importer never downloads data. Keep source files until conversion and downstream validation are complete.

```powershell
python scripts/import_lumine2.py --source E:\downloads\lumine2\cyberpunk2077\shards\0000.tar --output-dir E:\datasets\legamer_lumine2 --game-name cyberpunk2077
```

Input: one uncompressed TAR, a directory of TARs (searched recursively), or an extracted directory of `*.mp4` + matching `*.macroEvents.jsonl`. If TARs exist in a directory they are the selected sources. Optional `mouseMoveToMacroEvents.jsonl` is ignored. A missing pair is an error. Game name is explicit or inferred from the shard's game directory (`game/shards/file.tar` -> `game`).

Defaults: maximum long side 768 (even aspect-fit, no upscaling), **20Hz**, 60-second segments. Use `--segment-seconds`, `--max-clips`, `--max-seconds`, `--no-skip-existing`; fps other than 20 is rejected because windows/action ticks use 50ms. Last partial interval is omitted; a terminal boundary frame is retained with `loss_mask=False`. Adjacent segments share that context frame and carry held keys/cursor forward. The boundary frame may make a 60s segment contain 1201 frames.

## Labels and causality

Video is sampled by presentation timestamp: each tick sees the latest source frame at or before its time. RGB lives only for a few frames in RAM; segment RGB is spooled on disk, then encoded/verified using the existing H.264 yuv420p CRF20 writer. TAR headers are indexed in memory; only one clip pair is copied into `output/.tmp_lumine2`, then removed. Temporary storage must fit one compressed clip plus one decoded segment (~1.2GB for 60s at 768x432), not a whole 16GB shard.

`time` milliseconds become rounded int64 ns. All event JSON is preflighted before a clip's first commit. Decreasing/negative/nonfinite times, malformed fields and unknown event types fail explicitly; equal-time input order is retained. No sorting across events.

The Windows VK map resolves inputs to the shared Action registry. Unmapped channels stay unobserved. Left/right modifiers use distinct VKs A0..A5. Ambiguous generic Shift/Ctrl/Alt VKs and keys outside the codec are unsupported, counted, and preserved. A missing initial state snapshot requires the **source-start released-key assumption**. Repeated key-down events are raw-preserved but do not invent new transitions. A release without a known hold is masked.

Relative mouse movement is summed per tick **in device counts** and quantized with MOTION; it is never rescaled by image resize. Counts outside ±256, interleaved moves/wheels, unsupported transitions or canonical-order conflicts mask the tick. Wheel sums use `clamp(round(sum/120),-1,1)` (lossy by contract); original 120-unit counts remain in raw logs. Absolute mouse events are metadata, not relative movement; source-resolution normalized cursor becomes visible on the following frame, never the preceding one. Raw absolute records retain the original source event. Rare held VKs mask subsequent ticks until released, including across segments.

Valid ticks have `input_state_known=True`, `loss_mask=True`, `held_before`, 112 observation flags and continuous Action label JSON. Unsupported/terminal ticks remain present and explicitly masked. Idle filtering applies only to valid ticks.

## Consumers

```python
from legamer.dataset.mixed import MixedGameDataset
from legamer.dataset.window import LeGamerWindowDataset
mixed = MixedGameDataset('E:/datasets/legamer_lumine2', allowed_profiles=('game_raw_counts',))
windows = LeGamerWindowDataset('E:/datasets/legamer_lumine2/cyberpunk2077', split='train')
```

`HNetBCPolicy(lm, action_profile='game_raw_counts')` plus `MixedGameTrainer(policy, root, allowed_profiles=('game_raw_counts',), stage='base')` trains this profile explicitly. Default UI policies retain their existing profile and parameter shapes; a mismatched sample is rejected. Do not feed raw counts to a pixel-only policy or silently mix incompatible motion spaces. No changes to H-nets are required. The CPU test performs a real importer -> dataset -> trainer gradient step; actual 150M learning effect is untested.

## Publication, retry and deletion

Existing EpisodeRecorder verifies media/hashes and publishes the episode marker last. A failed segment leaves diagnostic staging files, no committed marker. Finished earlier segments remain valid. A retry reuses matching committed segments and finishes the rest. Per-clip completion receipts in `meta/lumine2/` and per-segment `lumine2_json` record source path/key, source hashes, license, geometry, conversion options and stats. Source/config changes form a different import identity. `meta/info.json` describes the dataset contract; provenance is per clip/segment so multiple clips can coexist.

When reimporting into a separate output, point `--reuse-video-from` at the
previous import's game directory. New imports publish reusable MP4 keys based
on the ordered raw frames, geometry, FPS and encoding recipe. A matching
MP4 is copied and checked against its published checksum. Labels are rebuilt
from the current events. When the previous frame table and verifier match,
the importer verifies the current RGB spool and reuses the decoded-frame
hashes and quality metrics. Missing or changed verification evidence triggers
a fresh decode and quality check. Old markers without a video key and damaged
MP4s encode normally. `video_reuse_hits` counts copied MP4s and
`video_verification_hits` counts reused frame verifications.

Completed non-destructive TAR imports can reuse the full shard SHA-256 on local
NTFS for files at least 16 MiB. A changed file is read again before checking
the existing shard receipt. Extracted folders use the same local cache for
large MP4 files and read the event JSONL for each import.

`--delete-source-tar` is **OFF by default**. Even when requested, deletion occurs only after the entire shard succeeds, without max-clips/max-seconds limits, with no unconsumed trailing events. Skipped receipts retain this condition and their referenced assets are hash-checked before deletion. A failure, truncated run, unsafe member, missing pair or trailing event keeps the TAR. Folder inputs are never deleted. Review emitted JSON counts and committed data before choosing deletion.

Output is schema 0.5 / `game_raw_counts` / `source_kind=lumine2_import`; JSON summary includes clip/segment/tick counts, active/idle/masked counts, rare VK count, active/idle ratios, and game roots. Runs that skip existing clips report skipped count without recounting their metrics. All imported episodes are train split; create disjoint sources for evaluation rather than treating this import as an evaluation split.
