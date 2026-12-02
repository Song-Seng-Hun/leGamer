# Step6A: opt-in physical window inputs and labels

## Entry point
```powershell
python scripts/record_window.py --hwnd 0x123456 --output-dir E:\datasets\demo-labels --capture-input --split train --goal-text "click the target"
```
Without `--capture-input`, recording remains screen-only, `window-unlabeled-v1`,
with unknown input state and all action loss masks false. The tray UI is not
wired to this flag in Step6A (its files belong to concurrent UI work).

Input-enabled roots declare schema0.4, `window-labeled-v1` and the deterministic
compiler config/hash in `meta/info.json`; unlabeled roots keep their original
schema/config. A mismatched root is refused, not migrated or overwritten.
`--split train|eval` sets episode membership; choose distinct recording sessions
for held-out data, rather than putting neighboring clips in different splits.

## Physical observer
`Win32InputObserver(..., enabled=True)` uses dedicated-thread keyboard/mouse
low-level hooks and foreground/destroy/minimize/geometry WinEvent notifications.
Every buffered physical event is checked against the selected HWND/PID, current
foreground and client geometry. Mouse coordinates/deltas are client physical
pixels; title-bar/outside-client events, unsupported keys/buttons/horizontal or
fractional wheel events, and injected events are not expert actions. Raw logs
retain an explicit unsupported record/reason. No text/IME decoding or OS input
synthesis occurs. Queue overflow or hook/message-loop error ends collection.

Initial held/support snapshots use physical key state outside the keyboard
callback (Windows invokes that callback before updating asynchronous state).
The snapshot has its own availability timestamp, so it cannot supply held state
to an earlier decision. Unknown initial state never becomes expert KEEP.

`BufferedInputObserver` accepts an injected `state_reader` plus deterministic
`emit()` events for CPU verification. It installs no OS resources. Live start is
blocked by `LEGAMER_TEST_NO_OS_INPUT=1` or offscreen/minimal Qt. Imports never
install hooks. Session close owns observer teardown; teardown failure leaves
closed pending spool files for reconciliation and raises an error.

QPC timestamps measure **callback observation time**, not hardware occurrence
reconstructed from Windows' millisecond event clock. Foreground/geometry checks
and boundary notifications cover observed discontinuities; delivery delay,
secure desktops, UIPI, silent low-level-hook removal and capture/dispatch races
are not certified. Windows can remove a hook after a long callback timeout.
The callbacks do no disk/video/ML work, but real interactive latency/loss and
hook behavior still require independent supervised validation before collection.
References: https://learn.microsoft.com/en-us/windows/win32/winmsg/lowlevelkeyboardproc
and https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwineventhook .

## Causal compiler and offline reconstruction
`legamer.core.window_labels.compile_window_labels(raw, frames,
start_ns=..., input_enabled=True)` is used by finalization and offline readers.
Pass the committed RawInputEvent rows and frame metadata from ReplayEnv. It
returns identical signal dictionaries, without editing committed assets.

Each 50ms row contains causal `held_before`, declared63-channel `supported`,
`input_state_known`, `input_epoch`, `control_source`, compiler config ID, and an
ActionStep or an explicit unsupported reason. State snapshots/edges are applied
only when available by the decision time. Complete-interval observation coverage
and a causal frame are required. The final partial interval is retained/masked.
Focus/resize/end-drop reasons are saved in the last frame metadata.

Adjacent mouse deltas are summed, then mapped to the existing motion codebook;
this is quantization, not exact pointer-path replay. Saturated individual/net
moves, interleaved motion/edges, unsupported channels/text, non-detent wheel,
multiple/reversed clicks and noncanonical action order are masked. Raw events
are not deleted by compilation. During an unknown-state span the held/support
placeholders are zero and `input_state_known=False`; they are not zero-hold truth.

## Human correction boundaries
`--control-source demo|policy|user_takeover` chooses the initial source. During
an active session call `session.set_control_source('user_takeover')` (or the
observer method). This writes a raw boundary, invalidates old state and requires
a fresh snapshot. Boundary intervals are masked; policy-source rows are excluded
from expert imitation targets. It does not automatically infer user intent or
activate an executor. A future host must call this method at the actual handover.

LeGamerWindowDataset emits STATE only for known labeled window states, keeps
SOURCE_MISSING for old/unknown windows, and does not extend supervised action
horizons across an epoch/source boundary. Existing synthetic episodes retain
old behavior. H-nets and its codec/adapter were not changed.

## Verification scope
CPU tests exercise raw-to-finalize-to-loader reconstruction, focus/resize,
unknown/saturated/unrepresentable actions, source handover, bounded queues,
window-filtered native parsers and headless guards. No real input hooks or OS
input injection are run by these tests. Native hook startup/cleanup in a real
application, expert label coverage and hardware input timing remain unverified.
