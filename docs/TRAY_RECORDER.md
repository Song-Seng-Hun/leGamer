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

## Indexed microphone storage

New tray recordings store one continuous microphone FLAC in `audio_sessions/`. Each committed episode gets a small `audio/<episode>.micref` naming its sample range and the archive hash. Offline STT and speech planning use the index directly. The continuous archive preserves the microphone clock and silence outside committed video spans. When one monitor session spans separate game datasets, archive hard links keep each game root readable without duplicating the FLAC on disk. A filesystem without hard links reports a publication failure for multi-root sessions and retains the original PCM.

Training staging defaults to omitting microphone audio. Staging with optional audio requires selecting all episodes in each shared microphone recording. Cold archival copies the shared archive as a file. Explicit pruning keeps shared archive files in place because other episode indexes can reference them.

## Low storage during recording

The tray checks free space at start and about once per second while recording. The safe-save reserve is at least 512 MiB, grows with pending video and active or queued audio, and raises a warning about 1 GiB earlier. At the reserve the tray stops accepting new frames and closes the current segment through the normal save path. Starting below the reserve is blocked. Saved video and audio keep their normal format. If the OS reports a write failure first, the tray attempts the same close; a failed seal leaves the existing recovery spools. A sudden external disk fill can still prevent a complete save, and actual export errors remain visible.

## Interrupted video recording

On Windows the recording writer lease is removed when its owning process exits, including a forced exit. Restarting in the same folder preserves interrupted segments and does not register them as training episodes. A legacy writer marker created before this change still needs explicit owner verification and recovery.

After stopping recording, export an interrupted segment's verified video prefix with `python -m legamer.capture.recovery DATASET_ROOT EPISODE_ID OUTPUT.mp4`. The episode ID is the folder name under `.pending`. The exporter uses the original frame timestamps and writes a lossless diagnostic MP4 without altering the raw source or registering labels. The original input-event journal remains available. Segments created before frame journaling have no verified timestamped video export through this command. An unexpected power loss can leave a shorter recoverable prefix.

## Pending game-audio saves

Game audio uses one per-process WASAPI stream with consecutive 8 MiB float32 PCM files. A bounded background worker exports committed video spans from closed parts when the video and microphone queues are clear. It decodes each clip at below-normal priority and verifies the PCM hash without a decoded scratch file and journals the verified prefix before removing full raw parts. The open part and any unverified audio stay available for the stopped-source finalizer. The storage files roll over without restarting the audio device. The first valid packet timestamp and sample counts determine episode cuts across files. On disk, a `raw-session-*.pending.json` describes a stopped source. To resume it after a failed export, run `python -m legamer.runtime.game_audio PENDING_JSON`. This verifies and skips saved clips and reconciles any finished clip whose JSON was interrupted. It removes the raw parts only once all clips are verified or saved.

Stop closes capture/video/mic and plays the stop cue; lossless game-audio compression
continues in a single bounded background worker. Re-recording can start while
prior game tracks save. The tray tooltip shows pending job count and errors;
normal app exit waits for exports. The cue means capture has stopped, not that
all game files have been saved. One encoder has at most4 submitted jobs; extra
lightweight descriptors wait FIFO up to the queue bound. Failed or deferred exports retain raw
PCM parts and pending clock/episode JSON. The tooltip shows the cause first and file name;
full paths are in the latest8 error records, cleared on successful new recording. See STT_BATCH.md for drain/retention details.


## Follow the active window (opt-in)

Choose **대상 → 현재 활성 창 (자동)** before recording. The preference survives
restart; monitor remains the constructor/default and the default for old preference
files. Choosing a fixed HWND is temporary and restores the monitor preference on
restart. A target mode cannot be changed during a recording or waiting intent.

On a valid foreign foreground client, recording starts immediately. Starting on
leGamer, the taskbar or desktop instead enters **활성 창 대기 중**: Stop still ends
this recording intent. No monitor or Z-order substitution occurs. Own PID, shell
surfaces, invisible/minimized windows and clients smaller than 2×2 are excluded.
When another valid `(HWND, PID)` stays foreground for 350 ms, the old capture seals
and its observer closes; a new session/folder and per-process game-audio capture
open. Brief switches pause the old source and retain its identity. Foreground is
checked again after sealing. An emergency request during sealing prevents opening
the replacement; Resume is explicit. Start/stop cues fire only for user actions.

One QPC epoch and continuous microphone spool belong to the entire follow intent.
Video commit callbacks crop that spool into the corresponding game's audio folder,
so window switches do not reset microphone timestamps. Microphone settings still
apply only on the next user recording. Each old process-audio raw capture stops at
the switch and its immutable episode spans go to the existing background lossless audio
queue. Normal Stop/app exit drain those jobs. Error history survives internal
switches. Audio outside committed video spans is not exported into episode tracks.

Snapshots expose `tracked_window_title`, `tracked_game_name` and
`tracked_target_label` to the tray/phone and future border badge. While temporarily
paused, the last bound window identity remains. Unbound follow mode has no capture
rectangle. Segment/drop counters refer to the current per-window session.

Verification uses synthetic foreground/PID changes, real CPU codecs and offscreen
Qt; native live foreground switching, physical mic and process-audio hardware
remain unverified by these tests.


Follow-mode exclusions also use the existing shell-process policy: Explorer,
StartMenuExperienceHost, SearchHost/SearchApp, TextInputHost, ShellExperienceHost
and LockApp are not automatic capture targets. An unreadable process name also
waits; there is no behind-the-shell window lookup. Fixed-window selection retains
its existing explicit behavior.

After the first successful bind, every new bind must settle again, including a
foreground change during a slow seal or after emergency resume. If sealing ends
without a replacement, tracked identity clears and the phone/border show waiting.
Expected window-open errors close any partial observer/session and retain the
recording intent, microphone spool and QPC clock; a short waiting notice shows the
cause. Real video-seal/teardown failures still report ERROR and are not hidden by
this recovery. GUI target preferences are saved only after the I/O owner confirms
a successful selection, so a refused fixed HWND leaves the prior preference intact.


Open failures are consecutive and bounded: after a failure, the next attempt must
settle for at least350ms even before the first successful bind. A successful bind
resets the failure count. Three consecutive open failures enter ERROR and polling
makes no further attempts; Stop then Start is required to try again. As with the
existing recorder ERROR state, the active intent/mic remain visible until explicit
Stop; no microphone spool is discarded as part of an automatic retry. A terminal
error is not presented as healthy recording or silently retried forever.


### Immediate stop feedback

Tray/menu/record-key/side-button/phone save and the cancel hotkey immediately
publish `saving=True`: the icon leaves red, all HUDs and the capture border hide,
and the menu/tooltip show 저장 중…. Repeated record/save/cancel/target toggles
are ignored until the I/O owner reports terminal idle/error. Phone status includes
`saving`; its button disables while finalization is pending. TrayStatus is unchanged.

A thread-safe stop intent prevents subsequent 50ms capture polls, queued starts
and follow-window rebinding. An already executing capture may finish. The GUI
never seals writers: MP4/mic/native game capture still close on the I/O owner,
then the stop cue plays. Existing background game-audio jobs remain visible through
the pending-save count. Saving clears even when sealing fails; the real error is
reported rather than treated as a successful recording. Queued old recording
snapshots cannot restore overlays while saving is latched.
