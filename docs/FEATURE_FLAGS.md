# Policy and runtime options

Apply BACKLOG section 9: use proven benefits on their owning route; retain an override only with a clear purpose.

| Option | Default | Selection and when to override |
| --- | --- | --- |
| `augment_dialogue init/plan/run/export` | Explicit offline | Initializes ignored generic persona/game profiles; plans without inference; runs only on a selected local/API endpoint with bounded attempts; exports explicitly approved language targets. `--images` requires an image-capable main model; text-only models need `--vision-url`/`--vision-model` for screen-grounded fills. No remote fallback or automatic trainer switch. See `LLM_DIALOGUE_AUGMENTATION.md`. |
| `train_joint_dialogue.py --dialogue-targets` | Absent | Select reviewed LLM-derived self/assistant targets with source provenance in the legacy joint trainer. Preserves user instructions and uncovered replies; current split only. These persona texts are not literal source-audio transcripts. |
| `plan_speech_fill` / `speech_fill/plan.json` | Absent | Run explicitly after confirmed STT when preparing sparse broadcast-commentary augmentation. Pending empty windows mask speech losses only; no generated text or runtime scheduler. Defaults: silence >=20s, edges 3–6s, windows 2–5s, rests 8–15s, total <=25%. Seed fixes placement; `--dry-run` previews and `--overwrite` explicitly replaces stale plans. See `SPEECH_FILL.md`. |
| `HNetBCPolicy.realtime_accel` | `"auto"` | Native H-nets CUDA graphs and first-committed-step action decode run automatically on CUDA + policy eval + no_grad. CPU, train, and gradient-enabled calls use plain native execution. Use `"off"` for controlled A/B or capture diagnostics. Capture errors propagate; there is no silent fallback. |
| `BoundedSession.checkpoint_center` | `True` | CUDA gradient-enabled training recomputes the native center append during backward to save activation memory. No effect on CPU/no_grad. Disable only for gradient parity checks or when activation memory is ample. |
| `profile_latency` | `False` | Enable only when collecting synchronized CUDA stage timings; synchronizations affect throughput. |
| `legamer_tray.py --profile-recording` / `LEGAMER_CAPTURE_PROFILE=1` | Off | Enable for a diagnostic recording to measure CPU capture/preprocess/spool/seal stages, queue pressure and process resources. Writes `<dataset>/performance/<session>.json`; no additional media capture. Nested/async timings overlap, profiling adds overhead, CPU excludes FFmpeg children. See `RECORDING_PROFILE.md`. |
| Native vision DLL / `LEGAMER_NO_NATIVE_VISION` | On when installed for WGC/DXGI | Exact Pillow11.3 bilinear preprocessing and packed input/output copies on the owning recording path. No extra capture or hooks. Set `LEGAMER_NO_NATIVE_VISION=1` only for controlled reference A/B/diagnostics. Without the DLL/custom/GDI sources, the existing Python converter remains the required implementation. HDR keeps the existing quantization. See `NATIVE_VISION.md`. |
| `max_center_tokens` | `256` | Native rolling KV budget. S/conv/Lattice memory persists while expired attention keys are evicted and rebased. Raise only after measuring latency/VRAM; not equivalent to unbounded attention. |
| `horizon` | `4` | Learned action trajectory horizon. Auto inference executes one committed step with native prefix decode; text-ready states retain full future payload validation. Training still uses the full horizon. |
| `vision_backend` | `"hit_learned"` | Default own-HiT vision (`LearnedHiTPrecisionBridge`, learned stride-4/8/16 hierarchy + native 16:9 768x432 support + training-only U-Net RGB reconstruction). Legacy `"hit_precision"` (for old B_hit checkpoints), `"conv_precision"` (positive control), and `"hit"` (Step 2–6 regression tests) remain explicit overrides. No external pretrained backbone. |
| `vision_cfg` | `None` | Configure the plain hit research backend; precision backends own their shape contracts. |
| `num_mem_tokens` | `0` | `8` enables experimental recurrent slots; use only for controlled memory trials with goal-retention checks. Current evidence does not justify default MEM8. |
| `mem_placement` / `mem_write_mode` | `"pre_center"` / `"broadcast"` | MEM8 research choices, including `"post_center"` and `"selective"`. Match training weights; do not switch a trained policy silently. |
| `memory_chunk()` | explicit context | Training TBPTT span. Detaches state at exit; ordinary consecutive decisions detach between ticks. |

Reset, discontinuity, train/eval and device conversion invalidate graph/state caches. Inference mode changes reset episode-local state before selecting the new route. Existing FP16 autocast is caller-owned; Lattice parameters and recurrent S stay FP32. CUDA graphs are provided entirely by H-nets (`4384ee0` or a compatible later version).

Native OS execution remains opt-in behind the existing executor/lease/focus gates. Acceleration does not grant execution permission. Core, dataset, capture, execution and environments remain torch/PyQt-free.

## Measured cold-start tradeoff

On the fixed RTX2060 B_hit ABBA run, auto first-tick capture cost was 2.32-2.66 seconds; each explicit reset invalidates captures. Keep auto for persistent real-time sessions. For isolated one-shot decisions or a diagnostic that resets on every decision, use off to avoid repeatedly paying capture cost. Warm wall p50 was 169.38ms (off 435.22ms); after a full rolling window it was 121.08ms. These are measured workload statistics, not latency bounds.


## Step9B learned own-HiT candidate

`vision_backend="hit_learned"` selects LearnedHiTPrecisionBridge: two trained
depthwise+pointwise stride2 reductions, masked ragged native HiT windows, four
VisionPacket tokens and a learned-feature U-Net RGB reconstruction task. It accepts
native non-square RGB such as H432/W768 and square256 without stretching.
ObservationAssembler infers the common CHW frame shape and creates causal PAD
frames at that shape; mixed frame sizes in one window require a new window.

Use this backend only for the explicitly measured own-eye training/research
recipe. It is NOT the default: the Step9B small-target evaluation has not
established reliable precision (4/48 hits vs the old256-letterbox0/48). A lower
reconstruction loss alone is insufficient for promotion. Existing `hit_precision`
and `conv_precision` remain for trained B_hit compatibility and reproducible
positive-control/baseline consumers in the Step7/8 scripts and tests. Removal
condition: an accepted replacement passes precision,14/14 goals,8/8 memory and
runtime gates AND those checkpoints/callers have an explicit migration.

During training, add `eye.reconstruction_loss(rgb, query, weight=.1)['loss']`
to the task objective. RGB is NCHW float in[0,1], query is optional Nx15.
The task uses deep HiT and learned stride4/8 encoder features; no raw-RGB skip. Ordinary
forward/eval/predict NEVER calls its decoder. Explicit reconstruction-loss
calls may also evaluate held-out frames. Weight0 is not a shortcut for
inference: omit this explicit training task entirely during inference.

Shared own-B_hit keys can initialize the candidate; reduction/decoder keys
must be initialized or loaded explicitly. The existing B_hit checkpoint is
not silently reinterpreted as a trained learned-eye checkpoint. No external
pretrained vision weights are used.


## Step9B2 joint-training result

Historical script archived in the Step9B2 run directory; replaced by
scripts/train_step9b3_live_confirm.py in the current working path. The whole own HiT and
ActionHNet are trainable above the frozen native LM; detail-weighted RGB
reconstruction and localization_loss are explicit training-only objectives.
Use forward_details only for supervised training/debug, ordinary forward keeps
the same VisionPacket contract. Labels never enter inference forward.

The fixed600 spatial +600 joint attempt recipe is closed. Default promotion
remains rejected. Original256 goals/memory: 7/14 and
0/8. Native768 heldout small-target hits:
2/48 (required40). See the Step9B2 report for detail,
hardware and all failed gates. Use hit_learned only for controlled research
with matching learned policy weights, never as a presumed production upgrade.
Required legacy checkpoint/baseline consumers and their removal condition from
Step9B remain unchanged. No new inference feature flag was introduced.


## Step9B3 U-Net and live E2E result

The experimental hit_learned eye uses learned stride4/8 U-Net reconstruction
skips and a stride8 multiscale readout. Reconstruction runs only when explicitly
requested for training. No raw-RGB skip or stale teacher-hidden replay exists.
All non-LM bridges are trained from fresh observations above the frozen LM.

The fixed recipe is closed. Promotion rejected: goals 3/14,
memory 0/8, native small targets 48/48.
Use hit_learned only for controlled research with matching policy weights.
Legacy hit/hit_precision checkpoint consumers remain required until replacement
passes the original gates; no new inference flag was added. Details and original
failed results: LEGAMER-STEP9B3-UNET-E2E-CODEX-20261203.md.


## Step9B4 retention recovery

Frozen-eye Stage1 trains vision_adapter/fusion/ActionHNet through the live
current policy, with full cue-to-decision memory BPTT. No teacher-hidden replay.
Conditional Stage2 is bounded low-LR joint polish, only after Stage1 misses
training retention. Both plans are fixed before final heldout access.

The Step9B4 synthetic B_hit recovery trial closed at 5/14 goals and 1/8 memory
(under-trained at 224 updates while initial eye grounding already hit 13/14 and
disjoint 768x432 small targets hit 48/48 at 1.92px median error, 173ms / 5.40Hz,
0.0 parity). By user decision (2026-12-04), `hit_learned` is promoted to the
default `vision_backend` for Step 9C real-game training from scratch; legacy
`hit` / `hit_precision` / `conv_precision` remain explicit overrides for
reproducing old Step 2–8 checkpoints and tests.
See LEGAMER-STEP9B4-RETENTION-COMPLETE-CODEX-20261204.md.


## Step10A dialogue adaptation

Use JointDialogueTrainer with dialogue_ratio>0 for general-chat rehearsal, or
provide assistant/self goal timelines for in-game speech. These paths attach
head-only LoRA and SpeakGate automatically. Ratio0 with no reply timelines or
loaded adapters delegates unchanged to the ordinary game-only trainer. No
base LM is unfrozen or duplicated. max_bytes controls per-sample text history;
max_new_bytes bounds inference replies. This is a labeled-data training route,
not a demonstrated fluency/retention gain. See [DIALOGUE_JOINT_TRAINING.md](DIALOGUE_JOINT_TRAINING.md)
for masks, loading, conditions and unverified 150M GPU limits.


## Step10B tray capture

Normal TrayApp uses capture_input=True; --no-input-capture deliberately records
screen only with no supervised input labels. SessionController's library default
stays False for existing embedders. Monitor mode is selected automatically from
the target kind, not a separate user toggle. Mic non-off / --record-audio opts
into WAV sidecars from the next start; no live STT. See [TRAY_RECORDER.md](TRAY_RECORDER.md).


## Step10C chunk execution

Use predict_chunk + rollout_chunked for cached multi-step execution; prefix4
sets a virtual5Hz brain/20Hz hand schedule. The existing predict/rollout APIs
remain single-step compatibility/debug routes. Goal interrupts are on by default;
scene MAE is off until calibrated for the environment, and stop_predicate is a
future variable-length boundary hook. No OS scheduler or GPU deadline claim.
See [CHUNK_EXECUTION.md](CHUNK_EXECUTION.md) for counters, interrupts and safety.


## Step10D game folders

Manual game names are tray-session only and override explicit saved exe aliases.
Auto exe memory is OFF: the dialog checkbox must be explicitly checked each time
an alias is saved. Prefer the8 recent-name choices for ROM/emulator switching.
--game-name supplies a session-only initial name; --no-auto-game-dir still wins.
Unicode safe folder normalization is the default, with unchanged root containment.
See [GAME_NAMING.md](GAME_NAMING.md) for priority, next-start behavior and limits.


## ALIGN-3 stateful training and unified Platon

Ordered episode-chunk training is the normal temporal-policy path; --stateless
is an explicit independent-window ablation. --chunk-steps4 and --burn-in0 are
bounded defaults; increase burn-in for a measured context need, at added cost.
unified_platon is a separately trained architecture choice (action-v3 model,
action-v2 wire), not a speed toggle for old weights. Native448x768 recipe,
central cadence2 and positive validated updates are required for arming.
with_audio=False for screen datasets; enable the API's with_audio=True only
with synchronized typed audio features. --hud enables the protected inference
presentation on a local desktop with capture-exclusion support. See
[ALIGN3_TRAIN_INFER.md](ALIGN3_TRAIN_INFER.md) for stop policy and migration limits.

## Action device adapters

pen_enabled=False keeps the existing112ch mouse model and graph path. Enable
only for separately trained typed pen8 data; native PT_PEN execution is refused.
System1 device switching is host-disarmed by default; use the explicit host gate
and whitelist for a single-owner pair session. Gamepad/VR are non-live contracts.
See [ACTION_DEVICES.md](ACTION_DEVICES.md) for schemas, masks and limitations.


### Tray video and process tracking
The production tray always records the whole leftmost monitor. The game/audio
tracking menu pins a selected process or follows the foreground automatically;
an absent/closed tracked window never pauses monitor video. Process audio is
disabled while no process is tracked; the microphone remains continuous. A
stable process change seals an episode before changing process-audio ownership.
The recording directory stays fixed; `window_tracking_json` frame metadata and
the session journal record tracking changes. Manual game names remain primary.
`capture_target` preferences and old monitor/active_window commands are retained
as tracking aliases. A selected HWND is intentionally not persisted at restart.
The explicit window-only SessionController injection (no monitor_backend) remains
for existing API/tests; CaptureSession window-client privacy gates are unchanged.
Remove that branch only when its external API consumers migrate to monitor video.
Changed errors are recorded locally in `diagnostics/recorder_errors.jsonl` under
the output root, so pythonw tooltip truncation does not hide the actual cause.


Tray tracking priority: selected live foreign process -> eligible foreground ->
topmost visible non-shell foreign window in Z-order -> ordinary monitor fallback.
All choices keep monitor video; no candidate is not an error or a video gate.
Process audio waits without a candidate; it never falls back to a system mix.
Folder-name fallback uses the same native topmost selector. See RECORDING_PROFILE.md
for preserving the existing recording format/range when enabling profiling.

Automatic foreground/Z-order tracking excludes NOACTIVATE, TRANSPARENT and
DWM-cloaked windows, including candidates whose native style/cloak query failed.
It also requires an unowned non-TOOLWINDOW app, or explicit APPWINDOW style;
owned status cards without APPWINDOW are skipped even when clicked.
TOPMOST or LAYERED alone does not exclude an ordinary app. Explicit manual
selection is unchanged. These filters affect metadata/process-audio selection,
never the full-monitor video field of view.


Recording readiness: normal tray startup prewarms pure CPU dependencies and
codec capability probes; the record toggle is enabled after readiness. No
screen/input/mic source is created before record intent. GUI auto-game delay is
zero by default; explicit library delay remains supported. Start chime/mic order
is preserved. Successful FFmpeg probes are reused only for unchanged executable
identity+size+timestamps+mode; failed checks and explicit-path rejection keep their
normal behavior. All-frame exact integer quality/integrity gates stay enabled.


## Native PCM16 FLAC (automatic recording path)

PCM16 mic and game clips use SoundFile/libsndfile directly, with integer samples,
format/frame-count verification, fsync and atomic rename. No per-clip subprocess
and no codec-failure fallback. Capture/UI extras require soundfile>=0.13,<0.14;
install those extras before recording. Pure codec import is warmed best-effort before UI
readiness; a missing package/DLL cannot disable video-only recording. Missing
native FLAC support prevents microphone activation at its strict preflight.
8/24/32bit game audio keeps the FFmpeg path (full32bit precision required).
FFmpeg preflight remains for the recorder/video contract. No new user flag.
