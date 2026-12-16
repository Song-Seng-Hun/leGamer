# Verified v2 recording and runtime deployment

`legamer.core.deployment.DeploymentContract` is the shared, Torch-free v2 recipe.
It carries the action format/profile/MotionSpec, pinned112-channel registry,
explicit actuator capability ceiling, capture target/view transform, frame size,
spatial recipe, recording encoding/CRF, live RGB encoding and goal-source recipe.
Observed label masks never supply actuator capabilities or ownership.

Record through `scripts/record_window.py --action-format action-v2 --capture-input`
or `scripts/legamer_tray.py --action-format action-v2`. Both default to the
shared 448×768 (H×W) letterbox canvas with H264 yuv420p/CRF20. Explicit legacy
256×256 recipes remain readable.
The record CLI also accepts explicit `--video-profile lossless_rgb`. V1 remains
the default for existing public recording/loader/policy consumers (768 aspect-fit
recordings,63-channel labels, legacy checkpoints); changing them requires explicit
migration and corresponding trained policies. A dataset root cannot mix recipes.
Monitor recordings declare monitor-full-v1; they cannot arm a window-client policy.

The geometry is shared with live RGB capture; H264 decoding is not pixel-identical
to live RGB. The declared codec difference is training/live variance, not a claim
of pixel parity. The existing recording quality gate still applies. Dataset loading
checks the recipe, declared codec/CRF, MotionSpec, spatial dimensions and each
recording marker. Training binds the policy to one matching recipe, preserves
[USER]/[SYS2]/[SELF] goals in instruct mode; thinking explicitly retags to SELF,
while unverified legacy data retains its previous SYS2 default, and refuses mixed verified/unverified datasets. Declared training capabilities
must equal the recipe capability ceiling; save/load and trainer setup
validate this independently from observed label masks. During Platon loss
computation, the declared deployment capabilities drive the speculative action
steps. Recorded label masks still control the loss, and the execution controller
validates authority against its live binding.
`train_step9c_multigame.py` reads the complete recipe from the selected dataset
root before creating the policy. Select a dataset folder with a single recipe
when an archive contains different views or motion ranges. A supplied legacy
capability manifest must agree with the recorded contract. For verified
recordings the manifest is optional because the deployment capabilities are
already declared in the contract. Platon accepts its declared per-axis range;
the legacy Haru v2 head requires its fixed ±256 range.

V2 checkpoints extend the existing legamer-policy-v2 envelope with the complete
recipe and successful optimizer-update count. Loading validates metadata and all
learned keys/shapes/dtypes/finite values before applying weights. The frozen LM is
not duplicated. Old v2 envelopes without the recipe remain explicit unverified
compatibility for offline/dry-run use; they cannot be loaded into a verified
policy or arm a native runtime. Re-exporting them with guessed metadata is not a
verified migration. Train with the declared recipe and save through the trainer.

The actual entrypoint remains `python -m legamer.runtime.async_pipeline --config
host.json`. Copy the recipe from the learned checkpoint's
`metadata.deployment_contract` into `runtime.deployment_contract`. The training
dataset's `meta/info.json` contains the same recipe. Choose policy kwargs `action_format:
action-v2`, `action_profile: ui_client_px`, a matching actuator binding, and the
learned `policy_checkpoint`. The host propagates the same recipe to all factories
and rejects mismatches. The model and actuator inherit motion settings from
the recipe when the host does not repeat them. Runtime width and height default to the recipe's
dimensions, or the shared 448×768 canvas without a recipe. Native UI requires
a selected-window recipe and supported physical inputs. Appended keys/Xbuttons
remain unsupported. Native FPS/raw counts remain refused. Recipe presence does
not expand driver support. Only explicit `allow_os_input: true` requests arming.

Startup order is model artifact construction/validation -> readiness signal ->
actuator construction -> timestamped typed state publication -> model prewarm.
Missing artifacts fail at the host; invalid/untrained/mismatched artifacts fail
in the model before actuator construction. Optional artifacts are for unarmed
smoke/dry-run only. The actuator seeds actual observed client cursor coordinates
and validity/visibility, with no invented owned holds. UI without a valid initial
cursor fails closed. Each state publication refreshes observed cursor validity/visibility and UV;
the executor keeps its owned/held ledger. Geometry changes fail closed.
State SHM requires state + sampled_ns + state_valid; there is
no fabricated v1 default. Samples and plans preserve this timestamp/validity.
Existing400ms observation/plan deadman and owned-only cleanup remain unchanged;
this task does not redesign delayed action phases or replay ordering.

Before Torch startup the model backend logs CUDA_LAUNCH_BLOCKING and warns for1.
It honors the caller environment. Capture/host/actuator imports stay Torch-free.
Real native input and GPU behavior are not exercised by the CPU fake tests.

Native Platon artifact verification covers the declared recipe, learned tensors,
recorded update count and SHA-256 of the frozen LM file used in training. A
byte-identical copy at a different path is valid. A different file is rejected
even if its recorded step and tensor shapes match. The backend checks the digest
before allocating the model. The hash binds identity and does not prove policy
quality. Older Platon artifacts without a training hash can be loaded unarmed.
Resaving them does not retrospectively certify the currently supplied LM.

Runtime UI snapshots become invalid when the cursor is hidden or outside the
client; the pipeline stops fail-closed. Selected-window inference conditions
on the most recent actuator snapshot at or before the frame publication.
Snapshots carry observed cursor and key state plus the latest confirmed
microstep known when sampled. An absent or invalid historical snapshot skips
the observation. The latest state and the actuator's own execution checks still
govern safety. The history is bounded and overwrites old entries.

Verified selected-window keyboard/mouse training excludes UI observations
without a visible client cursor. The next retained observation across such a
gap resets model memory. Both routes derive elapsed observation time from
successive frame publication times, with 50ms at startup or reset.
Thinking curriculum explicitly retags all callers to SELF, including legacy v1
and voice-goal callers. Instruct mode preserves the supplied source identity.
Repeated Win32 status refresh cost is unmeasured; this task makes no performance
claim for that polling change.
