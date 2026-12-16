# Own-HiT video learning (Step 9D)

The video pretrainer, offline inverse-dynamics model (IDM), and policy share the
**same `LearnedHiTPrecisionBridge` state dictionary**. No external pretrained
vision backbone is downloaded. Pretraining and IDM do not instantiate the central
H-nets LM. The existing policy trainer keeps its central LM frozen.

## Preview scene cuts

Compare candidate thresholds for a local video before importing:

```powershell
python scripts/import_video.py --video E:\videos\game.mp4 --fps 20 --preview-cuts --cut-threshold 24 --cut-threshold 44 --scene-cache E:\datasets\scene-scores.sqlite
```

Pass the same `--scene-cache` to the import command with the same sampling settings.
Import reuses the preview's frame differences and still decodes and verifies the output video.
On an absent or invalid cache entry, a successful import saves its calculated scores
if the complete sequence fits. A later preview with matching sampling settings can use
those scores without decoding the video again.

The JSON reports hard-cut indices, kept half-open frame ranges, and dropped
frame counts for each threshold. Set `--min-segment-frames` and
`--max-segment-frames` as you would for import. Preview scans a new video
once for all requested thresholds and saves only float32 difference scores
when a cache path is supplied. Matching source bytes and sampling recipe can
reuse those scores across runs. Run the normal import with the selected
threshold and sampling options to publish episodes.

When changing cuts, pass `--reuse-video-from E:\datasets\prior_import\mygame`
with the prior import's game directory and select a separate output directory.
The importer decodes the source to find the current cuts. Unchanged ranges
with identical ordered RGB and encoding settings reuse checksum-verified MP4
files and get new episode records. If the current verifier matches, the importer
checks the prior frame table and every frame in the current RGB spool before
reusing the recorded decoded hashes and quality metrics. Stale or missing
verification evidence triggers a fresh output decode. `video_reuse_hits` counts
reused MP4s and `video_verification_hits` counts reused output checks.
Prior imports without an encoding key are encoded on the next import.

## Commands

Set `LEGAMER_HNETS_SOURCE` and `LEGAMER_FFMPEG` as in the repository setup. Use
Python from this checkout. `ffprobe` must sit beside the FFmpeg executable.

```powershell
python scripts/import_video.py --video E:\videos\game.mp4 --game MyGame --output-dir E:\datasets\legamer_web --fps 10
# Optional explicit URL download, only if local yt-dlp is installed:
python scripts/import_video.py --url https://www.youtube.com/watch?v=VIDEO_ID --game MyGame --output-dir E:\datasets\legamer_web

# Current 3L_150M_384 is 384 -> 768 -> 1024: its CENTER is 1024, not 768.
# Continue an existing flat leGamer learned-policy checkpoint by loading vision.* only:
python scripts/pretrain_vision_video.py --data-root E:\datasets\legamer_web --output E:\models\vision.pt --dim 1024 --steps 200 --batch-size 4 --resume-policy-vision E:\models\trained-policy.pt
# Or resume an already portable eye with --resume-vision E:\models\vision.pt.

python scripts/train_idm.py --data-root E:\datasets\human --vision-checkpoint E:\models\vision.pt --dim 1024 --freeze-vision --output E:\models\idm.pt --steps 200
python scripts/pseudo_label_video.py --data-root E:\datasets\legamer_web --idm-checkpoint E:\models\idm.pt --output E:\datasets\legamer_pseudo --min-confidence 0.75
python scripts/train_step9c_multigame.py --data-root E:\datasets\legamer_pseudo --checkpoint E:\models\frozen-lm.pt --vision-checkpoint E:\models\vision.pt --output E:\models\learned-policy.pt --stage base --steps 200
```

The standalone default dimension remains the requested 768. For current real
3L policy weights explicitly use **1024**. Loaders reject mismatched dimensions,
keys or shapes before changing target weights. `export_policy_vision_checkpoint`
can also export the eye from an existing flat policy without loading a central LM.
The save functions refuse to overwrite a different checkpoint format, including
the protected original LM checkpoint. Input checkpoints and original datasets
are never updated by pseudo labeling.

For episodes with at least 32 frames, the IDM trainer saves the triplet
eligibility mask in the dataset's disposable `.idm-triplet-cache`. The source
frame and signal checksums still apply. Idle sampling runs with the supplied
seed on every training launch.

`--unfreeze-vision` is available for IDM finetuning when enough labeled footage
supports it; frozen is the default for small datasets. Frozen eye parameters get
no gradients and stay in eval mode. `--dim`, LR, seed and training steps are
explicit CLI arguments, not automatic performance choices.

For repeated pseudo-label runs with new action heads and a frozen eye, pass
`--feature-cache E:\models\idm-features.sqlite`. The IDM trainer accepts the same
cache path. Matching frame triplets, vision weights, and runtime settings reuse
pooled features while the current head computes new predictions. The importer
still verifies the committed video and frame index. If every eligible triplet
hits, the stock IDM can skip video decoding. A miss opens the verified source
decoder once and caches the missing features. A cold cache writes one feature
row per new triplet, so omit the option for one-off runs. Use a local
disk and remove the disposable cache file when it is no longer needed.

For repeated vision pretraining on CFR video imports or VFR recordings, use
`--frame-disk-cache E:\models\frames.sqlite` and optionally
`--frame-disk-cache-mib` (default 512). The existing local RGB block cache
is shared with BC and `train_idm.py`, which accepts the same flags. IDM can use
this RGB cache after a frozen feature miss or when training the vision weights.
Use separate paths for `--frame-disk-cache` and `--feature-cache`.
Pretraining first verifies an entire sequential decode
before using cached blocks on later passes. Source checks and per-frame pixel
hashes still apply. A missing block resumes with one sequential FFmpeg decoder.
Use this when reusing the same small corpus enough to recover the first-pass
write cost.

## Timing, provenance and unknown labels

- Import decodes incrementally, preserves aspect ratio/even geometry, defaults
  to max768 pixels, and limits disk-spooled episodes to1200 sampled frames.
  MAD cuts create separate episodes. Scenes/tails shorter than the minimum16
  frames are counted and dropped, **never merged across a cut**. The returned
  result records dropped frames. This simple detector is not a semantic cut model.
- MP4 PTS follows the requested media fps. Canonical action rows remain20Hz.
  Unlabeled video rows have `loss_mask=False`, `action_json=None`; missing labels
  never become supervised KEEP. Original source hash/start-frame/fps are stored
  in the episode marker. Replay verifies media hashes and decoded frame checksums.
- IDM alone sees adjacent previous/current/next images within one episode.
  Windows also stop at input-epoch/control-source boundaries inside an episode,
  so a takeover's future pixels do not label the preceding controller's action.
  Measured frame deltas are inputs too; train/evaluate at matching frame rates
  for action quality. Frame-rate changes and internet camera motion may make
  actions ambiguous. Valid byte/JSON outputs do not establish correct actions.
- Pseudo labels go to an independent dataset root with version`idm-pseudo-v1`,
  confidence and future witness`label_available_ns`. Interior frames not exactly
  aligned with a canonical action tick remain masked. Endpoints stay masked.
  Policy observations still select only frames available at their decision time.
  Inferred held state is delayed until its previous prediction's witness frame
  is available; it is explicitly not observed human input state.
- IDM trains only human/raw labeled versions, not its own pseudo labels. It masks
  unsupported command channels instead of learning fake KEEP labels. Checkpoints
  retain the supported-channel mask and action profile. UI pixels and raw device
  counts cannot be mixed or silently relabeled into one another.
- Softmax confidence is **uncalibrated**. The conservative minimum across motion,
  wheel and supported command predictions can reject all frames after a tiny
  training run. `--min-confidence 0` is useful only for an integration smoke,
  not an evidence-backed choice for production pseudo labels. `TEXT_COMMIT` and
  special control kinds are not inferred from video. No OS input is executed.

## Mixing and remaining limits

`MixedGameTrainer` accepts a mapping, e.g.
`{'human': human_game_root, 'pseudo': pseudo_game_root}`, as well as a directory
of game roots. Source provenance remains separate. Only its existing causal
window goes to the policy; the IDM's future witness never becomes an observation.

Reconstruction pretraining updates the learned encoder/U-Net path. Goal/packet
readout heads and the multiscale readout fusion are present in the same portable
state but are not all supervised by the RGB loss. Existing policy warm starts
retain those heads; representation changes can still require downstream action
finetuning and retention checks. Reconstruction-loss decline is not evidence
of improved control, OCR, memory or held-out gameplay success.

The test suite covers real FFmpeg import/scene cuts, source immutability, timing,
checkpoint equality into IDM/policy, frozen/unfrozen training, confidence masking,
causal held-state availability, mixed BC and CUDA FP16 execution. Internet URL
downloads, real human input recovery accuracy, and downstream policy gains need
separate data/evaluation; they are not implied by these smoke checks.


### Repeating a completed local video import

An identical source at the same path, conversion recipe, and destination returns
the prior episode IDs after hashing the committed marker and assets. It skips
decoding, scene splitting, and encoding. A completed import with missing or
modified output files reports an error. Choose a new output directory for a
separate import. Completion records are written only after a successful run.
