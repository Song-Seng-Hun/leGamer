# Capture copies and child timer lifetime

The native WGC callback owns one contiguous raw BGRA snapshot. It performs no
color conversion. The20Hz consumer retains that immutable-by-convention snapshot
by reference, checks DWM/client bounds, crops and returns owned RGB HWC. Dwmapi
is loaded and its signature bound once per native window source. DXGI owns a BGR
snapshot before the next acquire and keeps the last valid static surface.

ModernCaptureBackend calls NativeFrames.grab_hwc and LetterboxTransform.apply_hwc;
resize/letterbox happen before the only CHW copy, at448x768. Alpha never reaches
BlackFrameDetector. It still examines the unresized clientRGB, so fades, bright
single pixels, client crops, static updates and GDI demotion keep their semantics.
LetterboxTransform.apply remains unchanged. NativeFrames.grab is a thin original
CHW compatibility adapter; external source_factory implementations providing only
grab still use their supported CHW path. These are layout contracts, not optional
performance flags. The native live recording/inference path uses HWC by default.

Tradeoff: a stored1080p WGC BGRA snapshot is8,294,400bytes versus6,220,800bytes
for oldRGB (~1.98MiB extra persistent CPU frame memory). It removes transient
full-size copies and high-rate strided color conversion. No GPU/VRAM claim.

## Timer

Each spawned Capture/Model/Actuator _child requests a1ms WinMM timer period for
its entire lifetime, including backend/SHM cleanup. Successful BeginPeriod(1) is
paired with EndPeriod(1) in an outer finally, including early return and exceptions.
There is no import-time request. Non-Windows, missing WinMM and refused period
requests are no-ops. Force-terminating a process cannot run Python finally; normal
shutdown remains the existing preferred path.

Microsoft documents that requests must be paired and higher resolution can raise
power/scheduler costs; it does not improve QPC accuracy. Windows10v2004+ scopes
requests to calling processes, and Windows11 may reduce resolution for occluded
window-owning processes. The request is not a hard scheduling/latency guarantee.
Sources: [timeBeginPeriod](https://learn.microsoft.com/en-us/windows/win32/api/timeapi/nf-timeapi-timebeginperiod),
[timeEndPeriod](https://learn.microsoft.com/en-us/windows/win32/api/timeapi/nf-timeapi-timeendperiod).

## Reproduce the CPU benchmark

Use a trusted pre-change snapshot containing modern.py and vision_geometry.py:

```powershell
python scripts/bench_capture_perf.py --baseline-dir E:/trusted-baseline --out E:/results/capture-perf.json --rounds 12
```

The benchmark uses seeded1080p syntheticBGRA and ABBA ordering, verifies exact
pixels, isolates DWM metadata with identical fake bounds, and measures callback,
WGC/DXGI consume and letterbox CPU work. It does not start capture, use a GPU or
inject input. A separate3ms-sleep sample temporarily requests the real Windows
period in the benchmark process and always releases it. Results depend on machine
load/Windows scheduling and are not end-to-end game frame rates.

Unit tests use fake APIs/frames and cover pitched callback ownership, channel/alpha
parity, DXGI buffer reuse/static retention, customCHW source compatibility, cached
DWM loading and timer cleanup on normal/error/early/finalizer exits. Live WGC,
DXGI hardware, actual-game scheduling and power impact require separate observation.


## Recorder static-frame and timer follow-up

`NativeFrames` stamps each real WGC/DXGI update with a monotone sequence. The
modern backend retains one owned448x768 canvas per binding/sequence and returns
copies, so callers cannot mutate the cache. WGC hits skip consumer conversion;
DXGI still polls once per tick with timeout0 after its first surface (timeout1
only while no surface exists). Identity/geometry checks, age metadata and
consecutive-black detection still advance on every capture attempt. The raw
surface and its sequence are sampled together before conversion; a later callback
cannot accidentally mark an old image as the newest. Sources without a sequence
stay uncached; custom synchronous monitor sources keep their grab path.

OpenCV, when installed, performs bit-identical BGR/BGRA->RGB conversion before
the unchanged Pillow letterbox. NumPy remains the fallback when cv2 is absent.
No resize recipe changes. Cache cost is one extra RGB canvas (~0.98MiB per bound
backend); a small copy is returned each tick. Cache clears on close/rebind/fallback.

The tray uses Qt.PreciseTimer and the existing runtime `_timer_period` WinMM
helper during recording only. Save/cancel/error/shutdown release that scope,
including failed startup and finalizer exceptions. The spawned runtime retains
its existing helper/child contract. There is no import-time WinMM request.

Synthetic1080p CPU ABBA18-round measurements (36samples per arm) on2026-12-09:
WGC static p50 25.91->0.33ms; DXGI static27.14->0.31ms; WGC fresh27.57->19.82ms;
DXGI fresh37.29->29.64ms. Pixel arrays matched exactly in all pairs. Isolated
BGR conversion10.23->1.32ms; BGRA9.37->1.30ms. Windows50ms sleep p50 was62.32ms
normally and50.16ms inside the1ms scope (paired/released). These are synthetic
CPU processing/timer measurements, excluding native capture syscalls, encoding,
input collection and full recorder throughput. Actual20FPS requires a new live
recording measurement; these figures are not a live-FPS claim.
