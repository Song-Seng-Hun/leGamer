# Verified v2 recording and runtime deployment

`legamer.core.deployment.DeploymentContract` is the shared, Torch-free v2 recipe.
It carries the action format/profile/MotionSpec, pinned112-channel registry,
explicit actuator capability ceiling, capture target/view transform, frame size,
spatial recipe, recording encoding/CRF, live RGB encoding and goal-source recipe.
Observed label masks never supply actuator capabilities or ownership.

Record through `scripts/record_window.py --action-format action-v2 --capture-input`
or `scripts/legamer_tray.py --action-format action-v2`. Both select direct full
client/monitor bilinear256x256 capture and the existing H264 yuv420p/CRF20 default.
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
validate this independently from observed label masks.

V2 checkpoints extend the existing legamer-policy-v2 envelope with the complete
recipe and successful optimizer-update count. Loading validates metadata and all
learned keys/shapes/dtypes/finite values before applying weights. The frozen LM is
not duplicated. Old v2 envelopes without the recipe remain explicit unverified
compatibility for offline/dry-run use; they cannot be loaded into a verified
policy or arm a native runtime. Re-exporting them with guessed metadata is not a
verified migration. Train with the declared recipe and save through the trainer.

The actual entrypoint remains `python -m legamer.runtime.async_pipeline --config
host.json`. Generate a canonical recipe using `DeploymentContract().to_dict()` and
place it in `runtime.deployment_contract`; choose policy kwargs `action_format:
action-v2`, `action_profile: ui_client_px`, a matching actuator binding, and the
learned `policy_checkpoint`. The host propagates the same recipe to all factories
and rejects mismatches. Native UI requires window-client256, the default physical
pixel MotionSpec and the existing62 supported channels; appended49 keys/Xbuttons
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

Artifact verification covers the declared recipe, learned tensor contract and
recorded update count; it does not authenticate the frozen LM identity or prove
policy quality. LM identity pinning and delayed-state alignment remain followups.

Runtime UI snapshots become invalid when the cursor is hidden or outside the
client; the pipeline stops fail-closed. Offline training may contain invalid UV.
Thinking curriculum explicitly retags all callers to SELF, including legacy v1
and voice-goal callers. Instruct mode preserves the supplied source identity.
Repeated Win32 status refresh cost is unmeasured; this task makes no performance
claim for that polling change.
