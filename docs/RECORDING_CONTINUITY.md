# Recording continuity and storage pressure

Live recording has one capture/I/O owner and one bounded video sealer. A segment
contains120 frames (roughly6 seconds at20Hz); at most two seals plus one open spool
are retained. The bound remains enforced. A slow disk/encoder can still require a
real pause; the UI must not claim that missing frames were captured.

The verified recording defect had232 `seal_backpressure` drops and15.61 seconds
between exported microphone crops. Every rejected poll was presented as a focus
pause, making the blue border disappear. This was storage pressure, not evidence
that the user changed focus. Existing lost samples cannot be recreated from crops.

The fix keeps every quality/hash/frame-count gate and the existing CRF20 recipe:
- uint8 quality checks use exact int16 differences/int32 squares/int64 sums instead
  of float64 image temporaries. Float64 PSNR/MAE results are unchanged.
- Verification decodes read-only HWC-backed views internally; public `decode_frames`
  still returns independent mutable CHW arrays by default. Capture spools use an
  the original single-copy HWC byte conversion.
- Microphone clip encoding runs after video commit on the same bounded sealer.
  The capture owner only publishes feedback after that future completes. Custom
  injected session factories retain their existing synchronous callback contract;
  they can adopt the `audio_commit` hook to move media work to their own sealer.
- Physical microphone capture stops before waiting for video saves on Stop.
  Video-aligned microphone crops are published in `audio/`. The session archive
  has the same clock but writes silence wherever a committed crop does not cover
  it, including focus and protection pauses. Cancel discards uncommitted mic audio.
- A failed microphone clip export retains the PCM spool and its origin metadata.

During actual storage backpressure, the capture-area border stays visible as a red
warning, `저장 지연 · 녹화 일시정지`. It returns blue when capture resumes. Protection
errors/missing target geometry still hide overlays. Focus/privacy pauses remain
distinct from storage warnings. Existing stopped recordings are not rewritten.

Evidence scope: synthetic448x768 finalization and a prior real-clock35s
SessionController recording with synthetic pixels/audio, plus CPU/offscreen tests.
That paced run preceded masking uncovered audio and removing the extra frame copy;
its whole-mic preservation result does not describe the final implementation. These do not
certify native desktop capture or microphone devices on the user's next run.
Restart the running tray application to load the corrected implementation.
