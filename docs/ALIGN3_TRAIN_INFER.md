# Ordered training and unified inference

## Entry points

`scripts/train_step9c_multigame.py --architecture unified_platon --action-format action-v2`
uses `hnets.platon_unified.UnifiedPlatonModel`, not the legacy precision bridge.
Its default new eye is 384/768/1024, temporal4, fixed grouping, 32 slots,
448x768 letterbox, central_every_n_ticks=2. The hand is model action-v3;
the stable wire carrier remains action-v2/112 channels. Existing `legacy`
and `unified_haru` backends remain separate current consumers.

The default trainer samples ordered episode chunks (4 supervised observations).
`--burn-in N` replays preceding observations without gradients before the chunk;
`--chunk-steps N` sets the truncation budget. Condition dropout is sampled once per chunk. Each optimizer unit resets memory;
same-episode time order and source/epoch lifecycle resets remain enforced.
No recurrent graph crosses an optimizer update. `--stateless` restores shuffled
independent windows for a controlled comparison; use it for ablations or models
whose state is intentionally reset every decision. No quality improvement is
claimed without a training comparison. Increasing chunk length costs memory.

Training still uses the dataset's availability, terminal, source/epoch and future
label masks. Burn-in sees observations, never future target labels. Canonical
label masks are preserved; retained ordered sub-tick tapes are not a new target
format. Quality weights apply per observed row; a zero-weight future label stays
masked. The existing 50ms temporal4 selector is shared by dataset and live ring.

## State and clocks

`ActuatorSnapshot` retains its sampled_ns and validity through SHM. Optional typed
committed_step is set only after the controller successfully finishes submitting
the complete microstep; it is not a proposed forecast or proof of game effect.
Receipt timestamps expose only the preceding completed50ms interval, then expire;
idle gaps/cancel clear the signal. Unknown pending-tap deadlines stay conservatively
masked through forecast simulation rather than being invented.
Offline state uses a preceding observed input interval only after its end time,
within the same source/epoch; otherwise committed_step is absent. last_executed
comes from that confirmed predecessor in both routes. Recipe
`confirmed-prior-step-v1` versions this conditioning. Historical v2 artifacts
without it load with legacy-zero-v0 conditioning and remain unverified for native
arming; retrain/save a verified new recipe to deploy them.

The current observation decision is model-start time, with the original capture
decision retained. Frame capture/availability and actuator sampled time remain
distinct; none is replaced by production time. State older than deadman is refused.

Every forecast microstep is anchored at observation_capture_ns + k*50ms. Strict mode's 35ms
submission lead allows Windows host scheduling while preserving the original
deadline. The whole accepted future suffix is queued once into the existing
SafeExecutionController; its tick owns20Hz execution. The async loop does not
resubmit each microstep at its deadline. Runtime step counters/events count
scheduled steps; confirmed submissions remain the execution receipt ledger.
Custom async actuator backends must implement submit_plan (phase-bound suffix);
execute_step remains a compatibility API for direct single-step callers. In strict mode, expired motion-only prefixes are discarded. If an expired prefix
contains a button/wheel/text edge, horizon is exhausted, or the deadline is missed,
the runtime stops and performs owned cleanup. It never shifts stale t0 to now.
Strict mode deliberately prefers a stop over a changed drag/button history. It can stop
frequently if a model puts every edge in t0 or is slower than its horizon; train
and benchmark a suitable future horizon before native deployment. No 20Hz timing
guarantee is inferred from fake tests.

Forecasts branch the hand state and simulate command legality on a virtual
executor. They use the current readout memory and do not ingest future vision,
advance the actual central state or commit their own output. The next actual
observation is the only owner of the live state advance. Training supervises
the coarse anchor, teacher-anchor residual, raw observed/capable channels and
wheel at the dataset's valid horizon steps. The hand's default MotionSpec remains
+/-256. A policy explicitly constructed for a wider MotionSpec trains those
recordings using its matching head layout; mismatched ranges reject without
reinterpretation or clipping. See the wide-range contract below.

## Goals, artifacts and audio

`core.deployment.format_goal` owns USER/SYS2/SELF formatting. `InstructionSlot`
adds monotone version and absolute TTL expiry. AsyncPipeline.set_instruction
publishes the typed snapshot to a fourth bounded SHM mailbox; the model resolves
expiry on each observation. The actuator discards old-version plans. Changed instructions/TTL expiry clear
the pending chunk and release only this plan's owned effects, then await the
new instruction or autonomous prediction. An incomplete cleanup becomes a
terminal STOP; no existing STOP latch is cleared by this transition.

Unified input text is queued causally as one byte per real tick, following the
upstream TextARStream API. A new instruction replaces the remaining old queue.
Live generated bytes use a persistent UTF-8 decoder for subtitle fragments.

Policy artifacts pin model variant, action wire format, MotionSpec, registry,
capability limits, full vision/action configuration, geometry recipe/version
and hash, central cadence, goal/state recipe and with_audio. Non-LM tensors
alone are saved. Positive successful_updates and matching deployment contract
are required before native arming. A loader checks exact keys, shapes, dtypes,
finiteness and metadata. The protected LM checkpoint is never rewritten.

with_audio=False is default and allocates no audio towers. The API accepts
with_audio=True only with synchronized typed audio_inputs (mel/acoustic/valid/
noise) on every sample. The screen-only trainer CLI explicitly refuses that
mode because its dataset has no aligned audio features; it does not invent
silent audio or mix raw mic/system streams. Actual audio hardware playback and
full multimodal training are separate work.

## HUD

Run `python -m legamer.runtime.async_pipeline --config runtime.json --seconds 60 --hud`.
Set policy.kwargs.generate_talk=true to stream model subtitles (default false).
The parent GUI receives instruction, text and confirmed actuator-state events;
it renders the active source-tagged goal, streamed subtitle and bottom-right
input overlay and a blue frame around the inference target. The frame stays
visible until stop/error/deadman/exit. Actions can be hidden via
InferenceHUD(show_actions=False); show_border=False disables only the frame.
Direct InferenceHUD(area=(x,y,width,height)) callers can supply an explicit area.
The CLI converts actuator binding geometry (width,height,x,y), or reads the
selected HWND client geometry when no binding is available. Without target
geometry, it uses availableGeometry of the overlay's own Qt screen (taskbar
excluded); WindowCaptureSource does not accept an area keyword.
Telemetry is limited to20Hz; it never enters the model's input tensor.

All four windows reuse ProtectedOverlay, including click-through, layered,
no-activate/topmost and WDA_EXCLUDEFROMCAPTURE readback. Any native protection
failure hides all windows and refuses HUD startup. Headless/offscreen tests
exercise state and failure behavior only; they do not prove desktop exclusion.
No real OS input is injected by the tests. The Qt event loop owns GUI updates;
Capture/Model/Actuator remain the existing three spawn processes.


### Live timing policy

`runtime.timing_policy` in the async JSON config selects `strict` (default,
original fail-closed behavior,35ms lead) or `live_suffix` (use for live scheduling,
15ms lead). `runtime.plan_lead_ms` overrides the selected default; integer1..49.
For example `{"timing_policy":"live_suffix","plan_lead_ms":15}` under `runtime`.
Deadlines remain capture+k*50ms:30ms inference plus15ms lead selects offset1;
no stale t0 is moved to now. AsyncConfig is the runtime timing owner and forwards
its policy through the actuator's `configure_timing(policy)` startup handshake.
SafeActuatorBackend supports it; wrappers must delegate it or live startup
refuses rather than silently running a strict controller. Direct controllers stay strict
unless constructed with `timing_policy='live_suffix'`.

live_suffix drops expired prefix steps (including button/wheel/text edges),
reports `skipped_expired_edges` in phase telemetry, and validates the suffix
against actual held/owned state. It never invents or replays discarded events.
A whole expired horizon emits `expired_horizon_dropped`; late enqueue or
post-skip legality conflicts emit `plan_dropped`. Legality drops require an
actual discarded edge, not only a nonzero phase. The controller owns the
transient classification, exposed by `last_rejection_transient` on the backend.
These drops do not refresh the
400ms deadman or cancel the previously accepted plan. Scheduled executor ticks
that stall beyond their lateness budget still stop. STOP/takeover,lease,geometry,
capability/MotionSpec/binding/observation errors,bounds,driver/receipt/cleanup
errors remain terminal. Missed clicks are possible: quality and real Windows
timer behavior still require live validation. Tests use fake clocks/drivers.

### Motion range and masked observations

UnifiedPlatonPolicy accepts an explicit MotionSpec; profiles must match. Default
(256,256)/uniform9 preserves the81-anchor model and32px residuals. A range above
256 automatically selects multiscale13 (169 anchors); explicit `anchor_layout`
can override it. `(768,448)` preserves per-axis units and is not a frame resize.
Action config and MotionSpec are pinned in learned checkpoint metadata; a range
or layout mismatch rejects load. Old v3 metadata missing both new config fields
loads only into the exact default256/uniform9 model. Larger heads need their own
trained weights; this is not an implicit old-head conversion. The legacy
checkpoint recipe's35ms lead records its original strict producer contract;
live timing selection is a host scheduling override, not learned weights.

Stateful training burns in with no-grad+detach. Masked/zero-weight observations
inside a supervised chunk advance features with autograd and no detach, so the
next supervised row can backpropagate through them. An all-unsupervised chunk
raises `ValueError` before backward.
Trailing masked observations after the last supervised row use no-grad+detach.
Explicit anchor-layout overrides are currently available on the direct policy
constructor; `from_checkpoint` selects the layout automatically from MotionSpec.
