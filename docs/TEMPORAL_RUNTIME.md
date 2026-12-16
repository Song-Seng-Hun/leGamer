# Temporal frames and asynchronous runtime

Temporal mode is opt-in: frame_stack=4 with VisionHiT t_patch=4. Existing datasets,
policy checkpoints and tray flows default to frame_stack=1. No old data is
rewritten. Temporal vision/action weights need training before agent use.

## Shared observation contract

legamer.core.frame_stack is torch-free. Source frames are uint8 RGB CHW.
Every clip has four chronological positions spaced50,000,000ns on a grid
anchored to the first available frame of the current target epoch. Each
position selects the latest frame with capture/availability no later than that
position. Startup targets clamp to first availability and replicate the first
frame: 0000,0001,0012,0123. Capture jitter can repeat a source or defer the newest
source until the next grid position. Verified selected-window training,
recorded replay and live inference keep the first three grid positions and
use the newest available frame in the final slot. Its effective sample time
is the publication time, while the requested grid times remain explicit.
Safety checks use the capture time of the newest frame actually in the clip.
Startup sample times, source capture/availability times and padding are explicit.

RecentFrameStack retains four canonical slots and one pending source; it never
accumulates raw history. A target-version transition resets it. Shared resize
uses full-client Pillow bilinear to256x256 before stacking. ObservationAssembler,
temporal replay, video-import windows and live capture share the selector and
resize. Dataset clips are [T,C,H,W]; H-nets receives normalized[B,C,T,H,W].

LeGamerWindowDataset(frame_stack=4,tick_stride_range=(1,3),seed=0) reproducibly
samples model decision intervals50-150ms while clip positions stay50ms apart.
state.dt measures the selected decision interval. Action labels remain
consecutive50ms horizon steps. Existing mixed-game weighting is retained. The
trainer forwards these options to every game dataset and rejects policy/stack
mismatch. For temporal Action V2 live recordings, training reconstructs the
last clip the capture process could have published at the label time. The
50 ms label grid and target actions retain their original timestamps.

scripts/import_video.py --frame-stack 4 extracts at20Hz; conflicting explicit
fps is rejected. The legacy default import stays10Hz.
scripts/train_step9c_multigame.py --frame-stack 4 --tick-stride-range 1 3 ...
selects temporal VisionHiT. The old portable2D vision checkpoint is incompatible.

## Three-process entrypoint

From the checkout, set PowerShell `$env:PYTHONPATH=(Resolve-Path src).Path`
(or use an already installed package). Then
`python -m legamer.runtime.async_pipeline --config host.json --seconds 10`
loads an explicit host-owned configuration. Factories are module:factory plus
kwargs. No default desktop target or armed input driver is selected. Structure:

```json
{
  "capture":{"factory":"legamer.runtime.async_backends:WindowCaptureSource","kwargs":{"hwnd":123,"pid":42}},
  "policy":{"factory":"legamer.runtime.async_backends:HNetPolicyBackend","kwargs":{"architecture":"unified_haru","checkpoint":"E:/models/lm.pt","policy_checkpoint":"E:/models/temporal-policy.pt"}},
  "actuator":{"factory":"legamer.runtime.async_backends:SafeActuatorBackend","kwargs":{"binding":{"hwnd":123,"pid":42,"geometry":[256,256,0,0],"obs_id":"host","lease_until_ms":123456789},"allow_os_input":false}},
  "runtime":{"goal_text":"task","target_version":"host-epoch"}
}
```

The recorder, temporal trainer and async runtime share a 448×768 (H×W) default
canvas. Runtime dimensions follow a declared deployment recipe. To run a legacy
square artifact, supply its original recipe or explicitly configure 256×256.
The actuator binding geometry still describes the actual Windows client area.
The built-in selected-window Platon policy and safe actuator use 160 state
history slots of 8 KiB each. Custom backend pairs retain 16 KiB slots for
longer step IDs or text. Timestamp lookup and transport format are shared.

Supply a future lease using time.monotonic_ns()//1_000_000. Default DryRunDriver
rejects action execution. Armed input additionally requires the verified v2
deployment recipe and learned policy artifact described below; allow_os_input=true
alone is insufficient. Legacy v1 configurations are unarmed smoke only. SafeActuatorBackend supports ui_client_px; raw-count profile
boundaries remain. WindowCaptureSource uses existing Win32 capture and checks
PID/focus/visibility/geometry. Changes stop the runtime; a fresh host epoch,
binding and pipeline are needed to resume.

Capture owns20Hz resize/stacking. The model child alone imports Torch and owns
GPU weights, mandatory serialized fixed-signature prewarm, Vision/Brain/Action,
and free-running inference on the newest advanced frame sequence. Prewarm
restores functional policy/session history while retaining transient graph
caches. In-capture CUDA failure is fatal; discard the model process. Plan SHM
contains core ActionChunk intent, source sequence and produced time. Images and
plans never build a queue behind a slow model.

The actuator polls the latest plan, replaces the unused suffix through existing
ChunkExecutionController, and hands one microstep per50ms. Fresh host dispatch
time plus5ms lead lets controller validation complete before the microstep.
Existing lateness/lease/geometry checks, held/tap compilation and owned-only
release remain. Model intent cannot replace host bindings. Actual actuator
state feeds back through a bounded SHM slot.

The actuator enforces400ms validity from the earlier of plan production and
the newest capture actually included in its clip. A fresh plan from an older
capture is rejected before installation; fresh production cannot refresh stale
observations. Expiry, a failed child, rejected step or explicit stop sets STOP
and releases owned inputs. A late model cannot publish after STOP. There are
three actual spawn children and three double-buffered SharedMemory blocks for
frame/plan/state, with bounded lock waits. Diagnostics/history are bounded.
Each child checks multiprocessing.parent_process().is_alive() on its loop and
after blocking capture/prewarm/inference before publishing. Parent death sets
STOP and invokes existing actuator-owned cleanup. Stop/ready/cleanup are
monotone shared-byte signals with3ms polling, avoiding multiprocessing.Event
notify waits on a dead parent. Orphan children discard diagnostic feeder joins.
Parent joins are bounded, terminate only owned remaining children, and unlink
all blocks. cleanup_confirmed requires an actuator acknowledgment after
successful owned-input cleanup. Forced actuator termination leaves release
unconfirmed. A new pipeline is required to rearm after STOP.

The tray recording/UI path retains its existing I/O process contract because
UI changes are outside this task. The explicit CLI is the new temporal
inference/execution entrypoint.

## Verification scope

Runtime tests use actual spawn/SharedMemory, fake capture/slow or crashing
policy, and existing SafeExecutionController with fake input driver. They check
overwrite, replacement, continuation, deadman, raised/hard model crashes,
foreign-held preservation and SHM/process cleanup. H-nets GPU tests separately
check temporal still/clip/carry/delta/reset parity. Fake-backend evidence does
not establish live desktop capture, OS injection, model-runtime GPU integration,
training quality or checkpoint migration.


A completed four-step chunk does not implicitly release held inputs. The pure
executor retains DOWN across KEEP/empty suffixes for smooth continuation; UP,
ALL_RELEASED, tap deadlines, takeover/lease/STOP/deadman release through the
existing owned ledger. The actuator keeps polling tap cleanup after the suffix
ends. No additional policy steps execute after exhaustion. Parent-death tests
use a real hard-terminated owned host and safe fake input driver; they require
owned-LMB release within400ms, foreign-A preservation, all child exits and all
Windows SHM names removed. A stale-capture/fresh-production test separately
checks the actuator's observation-age gate.

Live direct256 and recording/video768-intermediate paths preserve geometry and
normalized cursor coordinates; resampling/codec softness can differ. No pixel
augmentation or training change is included. The causal grid's possible0-50ms
newest-source delay remains intentional and explicit in source metadata.

The example selects new unified_haru learned weights explicitly. Temporal policy
checkpoints saved before Haru unification require policy kwargs
`"architecture":"legacy"` with their matching vision configuration. Loading
never falls back between architectures after a key/shape mismatch.


### Full-window H-nets center replay

`HNetBCPolicy(realtime_accel="auto")` uses H-nets' shared full-window center
graph once the rolling256-token window reaches a stable shape, for both action
formats and UI/FPS profiles. Existing `realtime_accel="off"` selects native
execution; CPU, training and grad-enabled calls remain native. The temporal4
Conv3D still consumes all four frames, and every tick projects all valid Vision
slots plus its action-state token. This changes graph dispatch rather than model
weights or the action carrier. Capture is lazy and must be prewarmed; episode,
window and input-epoch changes retain the policy/session reset contract. See
H-nets `docs/stream_accel.md` for bounded cache and fatal-capture semantics.

Measured tradeoffs (RTX2060, temporal4/256x256, trained v1/v2 heads, shared
desktop): each of the eight arm medians decreased; the mean of those medians
was 46.04ms before and 39.25ms after. Two p95 arms increased. Seven of eight
arms met p95<=50ms; one FPS v2 arm measured 50.564ms, so the 20 Hz goal
in every arm was not achieved. These are observations from 20 samples per arm,
not an unconditional speed or tail-latency guarantee. Observed median prewarm
cost increased from 2.379s to 2.547s; keep cold/prewarm costs separate.
The existing auto path retains this equivalent warmed full-window replay for
the measured median benefit. `realtime_accel="off"` selects native execution.


### Explicit child CUDA environment

Production timing with `CUDA_LAUNCH_BLOCKING=0` requires the GPU model child to
inherit0 before HNetPolicyBackend imports Torch. The existing global setting may
remain1 for debugging; a child-only diagnostic does not change that setting or
an already running deployment. For an explicit launch from the leGamer Python
environment, supply the environment to the child rather than editing registry
or shell startup settings:

```python
import os, subprocess, sys
subprocess.run(
    [sys.executable, "-m", "legamer.runtime.async_pipeline", "--config", "host.json"],
    env={**os.environ, "CUDA_LAUNCH_BLOCKING": "0"},
    check=True,
)
```

The launched host and all its spawned workers inherit that environment, including
the model, capture and actuator processes. Child-only is relative to the invoking
shell; it does not mean model-only. Capture and actuator workers retain their
existing torch-free boundaries and all safety/ownership gates. This
is a launch example, not a task that executed OS input. No deployment or global
settings were changed. Report timing conditions explicitly, including fresh-frame
workload and cold/prewarm costs; an env0 pass does not make the original failed
debug-mode panel pass. The unneeded CPU-only pinned-state candidate was removed.

Verified v2 artifact/startup and recording configuration: see [DEPLOYMENT_CONTRACT.md](DEPLOYMENT_CONTRACT.md). The unarmed v1 sample above remains a compatibility smoke configuration.
