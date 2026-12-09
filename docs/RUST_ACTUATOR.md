# Opt-in Rust spline actuator

`SafeExecutionController(..., motion_interp="pchip", interp_substeps=10)` adds
bounded within-tick motion for action-v2. Default `off` preserves the single
quantized movement path. Count1..25 is accepted for pchip;50ms/10 targets200Hz,
100ms chunks need20 for200Hz. No uncommitted future observation is consulted:
only the already queued next step is used, so no lookahead latency is added.

## Build and fallback

Run `.venv/Scripts/python.exe scripts/build_rust_rt.py` from this E: checkout.
Cargo builds with `--offline`, zero external crates, target/cache under
`.cargo-target/`, then copies the DLL/PDB into `exec/_native/`. Only source and
Cargo.lock enter Git. Existing installed Rust/MSVC tools are reused; no downloads.
DLL loading and WinMM acquisition never happen at Python module import. Explicit
planner calls load ABI1 lazily. `LEGAMER_NO_RUST_RT=1` uses pure Python;
`backend="rust"` refuses a missing DLL rather than claiming native execution.
`backend="auto"` selects Python when the DLL is absent. No silent retry follows
an attempted native dispatch.

`plan_substeps(dx,dy,prev_d=None,next_d=None,carry=(0,0),substeps=10,mode="pchip")`
returns `(integer_delta_pairs,new_carry,backend_used)`. Its chordal weighted
harmonic (Fritsch-Carlson) Hermite slopes are per axis. A missing neighbor uses
the current secant; an explicit stationary neighbor has zero tangent. Isolated
moves use minimum-jerk10u^3-15u^4+6u^5. Progress clamps0..1 and cumulative integers
are monotone inside the endpoint box. Last cumulative position is forced to the
ties-even rounded total; carry matches action_v2.quantize_motion. Signed32 totals
and representable finite chord geometry are required. Python/Rust use the same
arithmetic order and normalized chord calculation to avoid backend drift.

## Safety and receipts

Native moves require the existing explicitly armed Win32 driver and pchip mode.
`LEGAMER_TEST_NO_OS_INPUT=1` blocks execution in both Python and Rust; tests only
use planner math, ABI guard calls and fake/stub drivers. Real Win32 dispatch has
not been tested. QPC-paced5ms slots use a scoped WinMM1ms request and DPI awareness
RAII; every return releases both. Before each slot: atomic stop flag, Ctrl+Alt+
Pause/Break, valid HWND/PID/visibility/not-minimized/foreground, unchanged client
geometry/origin, UI bounds and cursor-takeover distance<=1px. The host lease
remaining budget is also enforced during pacing. Native Wait checks stop at most
1ms apart; Windows scheduling and system calls prevent a hard real-time guarantee.
UI absolute dispatch uses the existing virtual-desktop midpoint formula and
injection tag0x4C474D52; relative dispatch sends raw counts only.

AbortEvent binds a Rust atomic-store hook while ctypes releases the GIL for the
call; no Python polling thread is involved. The caller-owned aligned stop word
is initialized before native use, then accessed only through Rust atomics.
Completed-prefix outputs advance after each accepted slot, including zero slots;
nonzero SendInput failures never count as completed. UI cursor/expected positions
and receipts retain actual completed progress on abort. GAME_RAW_COUNTS remain
submitted counts with observed=None, never invented observed cursor pixels.
Carry and previous tangent commit only after the entire policy step passes its
final gate. Cancel resets them; explicit pauses and noncontiguous time gaps do
not reuse old tangents. Failed/partial submissions have executed-prefix and
uncertain-submission receipts. Owned releases use the existing controller cleanup.

Fallback fake/dry simulation checks the host gate/bounds/takeover each substep
without wall-time pacing. An armed real Win32 Python fallback is paced over the
same duration using interruptible Event.wait. Button/key event order is retained.
A tap after a paced movement keeps its configured physical pulse duration from
its actual down time (pchip only); the default off cleanup schedule is unchanged.

Native geometry must use physical pixels under PMv2. If a DPI-unaware caller's
logical geometry differs from the physical client rect/origin, execution aborts
with status3. Games that recenter or clip the cursor can trigger status5 in
absolute mode. Use an explicit GAME_RAW_COUNTS contract only with genuinely raw
count data; never reinterpret UI pixel deltas as raw counts to bypass this gate.

## C ABI1

All planner output buffers must be aligned, writable and contain at least
`substeps` elements. Pointer validity beyond null is the C caller's responsibility.
The planner returns0 or-1 on invalid argument/range. Runtime ABI version is1.

```c
int32_t legamer_execute_substeps_win32(
 const int32_t *dx, const int32_t *dy, int32_t n, uint32_t duration_us,
 uintptr_t hwnd, uint32_t pid, int32_t w, int32_t h, int32_t ox, int32_t oy,
 int32_t relative, double start_x, double start_y, int32_t *atomic_stop,
 uint64_t remaining_lease_us, int32_t armed,
 int32_t *completed_slots, double *out_x, double *out_y);
void legamer_rt_request_stop(int32_t *atomic_stop);
```

Status0 complete;1 STOP;2 host kill chord;3 focus/PID/geometry;4 bounds;
5 cursor takeover;6 lease expiry;-1 invalid args;-3 OS/QPC/DPI failure;
-4 SendInput refusal;-10 unavailable platform;-11 test guard or unarmed.
Progress outputs are initialized before a guarded return. Relative outXY values
are cumulative submitted count coordinates, not observed cursor coordinates.
`legamer_client_to_absolute` exports pure scaling/bounds math for parity tests.

## Verification and benchmarking

Run focused `tests/test_rust_spline_actuator.py` and existing action-v2/Step4 tests;
full CPU regression uses UTF8/offscreen and disabled OS input. Rust unit tests use
`cargo test --offline` with CARGO_TARGET_DIR/CARGO_HOME under`.cargo-target`.
`python scripts/bench_rust_actuator.py --out E:/.../benchmark.json` measures full
Rust/Python planner API latency/throughput and a Python fake5ms accumulator.
This benchmark never dispatches native input and cannot prove live motor accuracy
or native scheduling jitter. Actual curve quality requires a separately approved
sandbox live run. No new pretrained assets or GPU training are involved.
