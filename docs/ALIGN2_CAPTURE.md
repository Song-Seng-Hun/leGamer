# Recording and native input alignment

Install the existing UI/capture dependencies plus `pip install .[native-capture]`.
The optional native extra pins MIT windows-capture2.0.1. Build the Windows per-process audio helper with `python scripts/build_game_audio.py` when enabling game audio in a source checkout.
No native resources start on import. No network access occurs in tests.

The normal tray at long-side768 uses WGC for the exact selected HWND, cropped
to its physical client bounds, and DXGI for a selected monitor. Both produce a
448x768 letterbox:16:9 content is432x768 with8px top/bottom padding. The library
monitor index is resolved from the selected monitor enumeration; no implicit
primary-monitor substitution is permitted. Target/shape changes rebind capture.
Native source/dependency failures fall back to the existing GDI owner with the
same FOV and geometry; the tray explicitly reports the backend/fallback reason.
Exclusive fullscreen/DRM/driver limitations can still prevent acquisition.

`vision_geometry_json` on frames stores source/resized/canvas dimensions and
padding using continuous pixel-edge coordinates, matching H-nets geometry.
The dataset frame-stack resize and live WindowCaptureSource use this same
letterbox recipe for448x768 contracts. Existing256 square contracts stay valid.
Physical action deltas remain in source-client pixels; never divide them by
letterbox scale before SendInput. The geometry helper provides the explicit
inverse when a canvas point is used. Bilinear resize implementations can differ
slightly between PIL and Torch; coordinates/recipe are shared, not bit-identical pixels.

For112-channel capture use `--action-format action-v2`. With the normal768 path
the stored MotionSpec axis range defaults to8192physical pixels (override using
`--motion-range`); no256px clipping is introduced. Dataset/artifact/runtime
contract equality remains mandatory. Raw-count recording additionally uses
`--motion-profile GAME_RAW_COUNTS` and requires a selected foreground window;
it never derives counts from recentered/hidden cursor coordinates. V1 recording
retains its old discrete range/labels. Changing recipes in an existing dataset
root is rejected; use another dataset root.

V2 observation uses a message-only WM_INPUT owner for mouse and keyboard with
the canonical112channel registry. It includes X1/X2, extended scancodes and
special Pause/Hangul/Hanja virtual keys. Absolute raw devices are rejected as
raw-count sources. Horizontal wheel is recorded exactly as an unsupported
raw event with detents: the current Action carrier only has wheel_y, so the
interval remains masked rather than being mislabeled vertically. The native
driver also exposes horizontal-wheel packing for a future carrier.

**STOP: Ctrl+Alt+Pause**. Esc is now available to the policy. Existing tray
emergency stop/menu Ctrl+Shift+F12 and explicit host stop remain available.
Polling and native hooks recognize both VK_PAUSE and Ctrl+Pause's VK_CANCEL.
An explicitly armed native actuator owns a takeover hook for physical keyboard,
buttons and mouse motion (including raw-count mode); own TAG-injected events
are ignored. Its hooks close before the controller, and incomplete hook teardown
does not acknowledge clean shutdown. The tray signals only its explicitly
attached executor/pipeline; it cannot stop an unrelated external process.
Native injection still requires verified artifact/contract, selected target,
matching profile, lease, allowed channel mask and explicit arming. Tests use
fake SendInput only. Relative movement uses MOUSEEVENTF_MOVE without ABSOLUTE.

Raw hook/WM_INPUT records remain lossless. At the physical-state compiler,
repeated DOWN for an already held key is ignored for canonical transitions.
Each label has `ordered_subtick_version=physical-events-ns-v1` and an ordered
JSON tape of exact ns offsets/availability. Interleaved move/button/move or
other irreducible canonical steps retain that tape and explicit masked reasons.
They are not falsely supervised as averaged drag/shoot actions. Segment marker
capture metadata includes retained-label coverage and reason counts. The
existing trainer consumes representable canonical labels only; ordered-tape
training requires a later explicit action-carrier change.

UI sessions seal on one background writer with a bound of2pending segments.
Each detached spool owns its files/lists and frozen metadata; only the I/O owner
drains completions/callbacks. A full queue drops/logs unobserved capture ticks,
resets input epochs and retries the pending seal without blocking the tick.
Writer failure prevents later queued commits; pending spools remain for recovery.
Stop drains seals before releasing the writer lock. Cancel discards only the
current uncommitted capture spool, never queued/committed segments. Legacy
CaptureSession keeps synchronous sealing unless async_seal=True; the tray path
selects async by default. This is an intentional API/testing compatibility path.

Sustained black frames (max RGB<=8 for6frames) show a red capture border plus
one tray warning/beep per episode of blackness. Recovery clears it. The border
is topmost/layered/transparent/no-activate and requires verified
WDA_EXCLUDEFROMCAPTURE. Failed protection hides it. Exclusive fullscreen may
hide DWM overlays; the tray/audio warning is the fallback. A short fade does
not trigger the sustained warning.

Microphone and game audio are separate sources and files. Mic stores lossless
16kHz PCM16 FLAC in `audio/<episode>.flac`, with device name, RMS meter and sustained
quiet warning while enabled. No online STT/GPU runs. Game audio uses INCLUDE
process-tree WASAPI only, Windows build20348+ and a selected window PID;
otherwise it reports disabled and never substitutes mixed desktop sound.
`game_audio/raw-session-*.parts/` holds numbered, 8 MiB maximum PCM files from one continuous capture stream. Closed parts in the verified video prefix can be reclaimed during recording; the active part and unverified audio remain on disk;
per-segment WavPack (`.wv`, float32) or FLAC (integer PCM) and JSON preserve the native rate, channels, sample precision and clock crop. The
marker exists before a sidecar can attach. A source-format/export failure
leaves the raw session and reports an error. Mic audio is never mixed into it
by leGamer. Preferences apply on next recording start. Action capture OFF
hides the keyboard/mouse HUD; mic OFF hides its meter.
Game-audio alignment anchors sample zero to the first valid WASAPI packet QPC timestamp when available and records the observed clock residual in the sidecar. File boundaries do not reset this sample timeline. Jobs with reported discontinuities retain their raw parts for diagnosis.
Mic startup failure remains visible on the meter and in the tray warning.

Static WGC/DXGI surfaces remain valid when the API reports no changed frame;
their last-update age is recorded. No-frame startup produces an explicit gap,
and a missing selected monitor fails closed instead of choosing the primary.
Real native access/session errors use the visible GDI fallback. For the same monitor, the capture owner retries DXGI after 1 second, doubling subsequent waits up to 16 seconds. GDI supplies frames while a reopened handle waits for its first native frame for up to 1 second. The recording timing trace records native failures, retries and recovery without changing target admission.

Verification scope: fixtures cover the state/packet/geometry/atomic writer/UI
contracts; installed wheel import/API checks do not prove game capture or
audible process/mic isolation. Live game/fullscreen/native injection require
separate user-selected smoke validation and are not inferred from CPU tests.

After recording, use the [local microphone STT batch](STT_BATCH.md) to create
atomic transcripts and optional goal timelines from committed mic FLAC or legacy WAV files.
