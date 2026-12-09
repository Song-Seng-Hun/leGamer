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
