# Tray recording: input and microphone

The normal `scripts/legamer_tray.py` entry point enables physical keyboard/mouse
observation by default. `--no-input-capture` explicitly selects screen-only
recording. This does not inject or synthesize desktop input. SessionController's
library default remains `capture_input=False`; embedding callers opt in and can
provide `observer_factory(handle, backend, clock, enabled=True, monitor_mode=...)`.

The I/O worker creates/starts the observer and passes it to the selected window
or monitor session. Controller stop/cancel/start failure always attempt observer
close. Native observer close is idempotent; a failed teardown retains its reference
and blocks a new start until stop can retry. App shutdown finishes I/O on its
worker before quitting that thread. Failed discard preserves the pending spool,
releases resources and reports an error; it never commits the refused segment.

Window mode retains foreground/PID/client-geometry gating. Monitor mode treats
the handle as HMONITOR, ignores different foreground HWNDs and bounds mouse and
keyboard admission by physical cursor position within the selected monitor.
Moving outside invalidates supervised input until a new admitted snapshot;
screen recording itself can continue. Injected/unsupported input and geometry
changes still invalidate supervision. These rules do not certify hook latency
or every exclusive-fullscreen/raw-input game's event stream.

The tooltip shows input capture on/off and microphone audio activity. Supervision
uses schema 0.4 and `window-labeled-v1`; only complete valid ticks have loss_mask
true. Screen-only files retain their existing unlabeled format. Existing roots
with incompatible schema/config are refused: use a fresh output/game directory
for labeled capture, or the explicit screen-only opt-out for old unlabeled roots.
Do not rewrite old metadata to claim labels were captured.

## Microphone preferences

Effective microphone recording is `--record-audio OR mic != off`. Menu changes
are queued to the same I/O worker and apply on the next recording start; an
active sidecar finishes without interruption. The pending change appears in the
tooltip. An explicit --record-audio keeps microphone audio enabled even if the menu says off.

Both existing non-off enum values currently write lossless microphone FLAC files in
`audio/<episode>.flac`. The legacy text_only value is visibly labeled “텍스트용
FLAC”: it retains FLAC audio for later STT, not immediate text-only retention. There is
no automatic STT, diarization, audio deletion or GPU STT during recording.
Run the existing offline voice-goal alignment separately. System-audio and
webcam choices remain stored preferences and do not start capture.

Microphone failures appear in the tooltip rather than pretending audio exists.
An injected `audio_source_factory` supports deterministic fake-device tests.

## Verification

Tests install no global hooks or physical microphone devices. Keep
LEGAMER_TEST_NO_OS_INPUT=1 and QT_QPA_PLATFORM=offscreen/minimal safeguards.
CPU tests exercise native event parsers with API stubs, real capture-session
finalization/FFmpeg, committed supervised labels and both dataset readers,
observer lifecycle failure paths, queued mic changes and actual FLAC sidecars.
Live Win32 hooks, actual microphone hardware and a real game's focus/raw-input
behavior remain an interactive user verification step.

## Pending game-audio saves

Stop closes capture/video/mic and plays the stop cue; game-audio FLAC compression
continues in a single bounded background worker. Re-recording can start while
prior game tracks save. The tray tooltip shows pending job count and errors;
normal app exit waits for exports. The cue means capture has stopped, not that
all game files have been saved. One encoder has at most4 submitted jobs; extra
lightweight descriptors wait FIFO and are not dropped. Failed exports retain raw
WAV+pending clock/episode JSON. The tooltip shows the cause first and file name;
full paths are in the latest8 error records, cleared on successful new recording. See STT_BATCH.md for drain/retention details.
