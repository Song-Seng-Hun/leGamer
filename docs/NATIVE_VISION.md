# Native recording image path

The installed Windows WGC/DXGI recording path uses the pure-image ABI1 DLL when
`src/legamer/exec/_native/legamer_vision.dll` is present. It starts no capture,
input hooks, timers or threads. The existing motor/RawInput runtime is separate
and unchanged; a small image-only DLL avoids replacing a motor DLL held by the
running tray. Build offline from the E: checkout:

```powershell
& .\.venv\Scripts\python.exe scripts/build_rust_vision.py
```

Restart the tray after saving any active recording to load updated code. If a
prior image DLL is in use, close that tray before rebuilding it. DLL binaries
remain ignored build outputs. No automatic process shutdown is performed.

## Behavior

- DXGI BGRA8/RGBA8 snapshots copy all packed channels once while the mapped owner
  is alive. This replaces the costly strided3-channel `to_bgr().copy()` path.
- WGC keeps its existing owned snapshot. Both sources share client bounds/FOV
  checks before native filtering; a callback replacement cannot mutate a sampled
  owned array or move its sampled sequence number forward.
- The pure Rust kernel reads positive pitched/cropped HWC input, ignores alpha
  for raw black detection, and applies the Pillow11.3 uint8 separable bilinear
  convention: normalized22-bit weights and intermediate8-bit rounding. Output
  size, padding and geometry still come from `LetterboxTransform`/recipe v1.
- The RGB canvas backs a writable CHW **view**. Cache returns an independent
  `copy(order='K')` preserving packed RGB storage, so saving its HWC byte sequence
  is contiguous. Shape/dtype/pixels are unchanged; callers must not assume C-order
  CHW storage. Call `np.ascontiguousarray` if an external API requires that layout.
- Raw frame hashes and all quality/commit/privacy gates remain enforced. A present
  but unloadable/ABI-incompatible image DLL is attempted once, then the exact
  Python path is selected with its cause exposed as `capture_fallback` in the
  tray state. Restart after rebuilding to retry the DLL. A missing DLL is an
  ordinary Python-only installation. Once a kernel is selected, invalid geometry,
  dtype or allocation/kernel errors remain fatal: switching implementations would
  hide that failed contract. No source/crop/privacy failure is bypassed.

Python/PIL remains the actual implementation for installations without this DLL,
custom sources that do not implement NativeFrames, and the existing GDI path.
HDR/older DXGI APIs still use the existing `to_bgr` quantization then may resize
through Rust. `grab_hwc`/`grab` stay as source compatibility APIs and explicit
reference tests. These consumers prevent deleting the reference converter; remove
it only when those interfaces/unsupported installations are formally retired.

`LEGAMER_NO_NATIVE_VISION=1` selects the reference implementation for controlled
A/B or diagnostics. `LEGAMER_NO_RUST_RT=1` also disables this native path. Normal
recording requires no new switch. The profiling option still works; native
preprocessing is reported as `native_letterbox` instead of separate PIL resize
stages. WGC/DXGI acquisition and source snapshot timings remain separate.

## Verification and notices

Tests compare exact pixels and HWC SHA256 against installed Pillow11.3 over RGB,
BGR, RGBA, BGRA; odd sizes, up/downscaling, positive pitch/crops, alpha/black,
snapshot ownership, cache isolation and callback sequence changes. Run the parity
tests after a Pillow/toolchain change. Benchmarks must include original-buffer
copy, output isolation, spool conversion and hash, not only the Rust function.
Synthetic results do not certify actual game performance or the4ms aspiration.

Resampling convention reference:
https://github.com/python-pillow/Pillow/blob/11.3.0/src/libImaging/Resample.c
Pillow/Secret Labs/Fredrik Lundh/Jeffrey A. Clark notices and the MIT-CMU license
are preserved in `LICENSES/Pillow-MIT-CMU.txt`. The Pillow-derived portion retains
its upstream terms, separate from the project's noncommercial license.


The same pure-image ABI1 DLL optionally exports legamer_quality_u8: exact u64
squared/absolute uint8 differences, no threads or OS work. Every-frame PSNR/MAE,
lossless equality and hashes remain checked. Old/absent DLLs use the exact NumPy
sum fallback; the selected native kernel's contract errors are explicit. The
native_quality timing is the FFI sum call, while quality_verify includes buffer
preparation and the unchanged gate. Build --build-only when the running tray
holds the installed DLL; verify that candidate before replacing the DLL after
the tray exits. No startup auto-replacement or pending-DLL loader is added.
