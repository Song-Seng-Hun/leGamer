# Policy and runtime options

Apply BACKLOG section 9: use proven benefits on their owning route; retain an override only with a clear purpose.

| Option | Default | Selection and when to override |
| --- | --- | --- |
| `HNetBCPolicy.realtime_accel` | `"auto"` | Native H-nets CUDA graphs and first-committed-step action decode run automatically on CUDA + policy eval + no_grad. CPU, train, and gradient-enabled calls use plain native execution. Use `"off"` for controlled A/B or capture diagnostics. Capture errors propagate; there is no silent fallback. |
| `BoundedSession.checkpoint_center` | `True` | CUDA gradient-enabled training recomputes the native center append during backward to save activation memory. No effect on CPU/no_grad. Disable only for gradient parity checks or when activation memory is ample. |
| `profile_latency` | `False` | Enable only when collecting synchronized CUDA stage timings; synchronizations affect throughput. |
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
