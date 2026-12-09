# Rust Raw Input (ABI 1)

`RawInputObserver` now selects the native collector at `start()` when the installed
optional `legamer_rt.dll` exports raw-input ABI1. Importing modules never loads a
DLL or registers input. Build offline with `python scripts/build_rust_rt.py`.
Motor ABI1 and previous spline APIs remain compatible. DLL/PDB/targets are ignored.

`raw_backend='auto'` is the default; use `raw_backend='python'` or
`LEGAMER_NO_RUST_RT=1` for the previous Python WM_INPUT path. `backend` remains the
existing window-status provider argument. `raw_backend='rust'` requires the DLL.
An absent/older motor-only DLL selects Python. Native registration/runtime errors
are explicit, never silently retried using another owner. The native collector
refuses to replace another process-local mouse/keyboard Raw Input registration.

The dedicated PMv2 worker timestamps with QPC, checks foreground HWND/PID/client
geometry (or monitor cursor bounds), and decodes into a preallocated bounded queue.
Normal packets use an aligned 256-byte stack buffer. Oversized/malformed packets
produce a completeness error, rather than silent dropping. Queues default to8192.
Physical records drain once per observer poll. Cursor-pixel movement and genuine
relative device counts retain distinct units; absolute devices are unsupported
in raw-count mode. Horizontal wheel remains explicit unsupported data.

The pure C parser takes screen cursor, client-relative previous cursor, and explicit
origin/size; the Python bridge accepts existing `WindowState.geometry` ordering
`(width,height,origin_x,origin_y)` and reorders at the ABI boundary. Previous cursor
coordinates are explicit ABI parameters `last_x,last_y` after `last_valid` so the
parser is stateless. Output is transactional if capacity is insufficient.

Native focus/geometry loss emits a boundary and stops admission. Unsupported input
also stops admission; the next valid poll records the existing physical input-state
snapshot before opening another epoch. A stable poll never resets the native cursor.
Reset/source changes synchronously gate and clear the native queue; source changes
retain the existing boundary record. Overflow/error flags stay sticky for the
collector lifetime. Observation loss is an error, not a complete label interval.
Invalidation clears pending native packets before the next epoch. Availability is
sampled after batch drain; records arriving during drain retain their QPC times.
Returned C records are detached copies. Initial worker errors preserve their native
codes (including -42 for a foreign registration). Both native and Python teardown
remove only device registrations still targeting their own message window.

`LEGAMER_TEST_NO_OS_INPUT=1` is enforced in Python and inside DLL start; offscreen
Qt also prevents Python start. Tests never install hooks. `legamer_raw_buffer_create`
and `legamer_raw_buffer_feed` are synthetic-only replay APIs: no OS thread/registration,
and feed refuses physical handles. Stop joins the worker, unregisters devices and
destroys its message window before releasing the handle. Close failures are surfaced.

CPU parity tests cover every current keyboard scan, special keys, mouse buttons,
wheel, self-injection filtering, malformed packets, capacity, real native bounded
queue replay, timestamp conversion and injected lifecycle. Run the synthetic ABBA
benchmark with `python scripts/bench_rust_raw_input.py --output <file.json>`.
Synthetic speed is not proof of live1000Hz completeness or UI/frame-clock alignment.
Those require an authorized real-device recording check; no input is injected.
