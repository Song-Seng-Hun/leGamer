<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img src="assets/banner-light.svg" width="640" alt="픽셀 아트 배너: 왼쪽 모니터에 작은 플랫폼 게임이 떠 있고, 사람 손이 키보드와 마우스 위에 있습니다. 모니터 위 트레이 아이콘이 파란 네모(대기)에서 빨간 원(REC)으로 바뀌면 녹화가 시작됩니다. 노란 주인공이 달리다 적을 뛰어넘고 동전을 먹는 동안 눌린 키와 마우스 버튼이 노랗게 켜지고, 화면은 MP4 필름 띠의 프레임으로, 키와 마우스 입력은 PARQUET 표의 줄(시간, 키, 마우스 좌표)로 하나씩 쌓입니다. 이어서 REPLAY로 필름 프레임과 표의 줄이 차례로 강조되며 다시 재생되고, 녹화본이 EP3 상자로 묶여 오른쪽 DATASET 선반에 꽂힙니다. TRAIN 단계에서는 선반의 데이터가 가운데 로봇에게 흘러가며 학습 막대가 차오르고, 로봇이 눈을 뜹니다. EVAL 단계에서는 사람 손 대신 로봇의 금속 손이 키보드와 마우스를 잡고 같은 게임을 플레이해 CLEAR를 띄웁니다. 아래의 RECORD, REPLAY, TRAIN, EVAL 표시가 차례로 켜진 뒤 처음으로 돌아갑니다.">
  </picture>
</p>

# leGamer

**License: [PolyForm Noncommercial 1.0.0](LICENSE) — noncommercial use; separate permission required for commercial use outside the license's permitted purposes.**

**A LeRobot-inspired data, capture, training, and safe execution pipeline for PC & game agents.**

`leGamer` replaces robot joints and cameras with **computer actions and streams** — screen video, raw keyboard/mouse input, plus **independently optional** system audio, player microphone, player webcam, and timestamped player plan/speech transcripts — using the same core efficiency philosophy as [LeRobot](https://github.com/huggingface/lerobot):

- **Video-Compressed Datasets (MP4 + Parquet + Raw Sidecar)**: Store screen streams as short-GOP **H.264 MP4** video shards instead of gigabytes of loose PNGs or uncompressed arrays, paired with **Parquet** tick tables and **append-only raw input logs** so 20Hz/60Hz training tables can be recompiled without losing sub-tick clicks or double-taps.
- **Unified `record → replay → train → eval` Contract**: One CPU-serializable observation/action/receipt contract shared across offline recording, deterministic replay, dataset windowing (`delta_timestamps`), and live closed-loop evaluation.
- **Profile-Separated Action Space**: Clean separation between UI cursor pixel deltas (`ui_client_px`) and 3D/FPS raw mouse counts (`game_raw_counts`), unified with relative `(dx, dy)` chunks and 4-state (`keep / down / up / click`) channels.
- **Two-Process Low-RAM Runtime**: A lightweight, `torch`-free **CPU I/O Owner** (capture, raw input, recording, safety STOP/takeover, execution) separated from the **GPU Policy Process** — designed from day one for consumer hardware (e.g., 16GB RAM / 6GB VRAM).
- **Model-Agnostic Core**: Core package has zero dependency on any specific neural architecture. Plug in models such as [H-nets](https://github.com/Song-Seng-Hun/H-nets) or your own policy via thin adapters.

Temporal4 inference has an explicit three-process Capture/Model/Actuator
entrypoint with latest-wins shared memory. See [temporal runtime](docs/TEMPORAL_RUNTIME.md)
for dataset flags, shape/timestamp contracts and backend configuration.

---

[Unified Haru training/runtime](docs/UNIFIED_HARU.md) provides a single-center
Vision/State tick with full-context S16 Action and optional conditional AR Talk.

## Architecture at a Glance

```text
┌─────────────────────────────────────────────────────────────┐
│  CPU I/O Owner (torch-free)                                 │
│  • Screen + Raw Input (core)                                │
│  • Optional streams: system audio / player mic / webcam     │
│  • Optional text intent stream: live/offline STT & plans    │
│  • ObservationAssembler (strict causality: avail <= decision)│
│  • Priority STOP / user takeover / intent lease / executor  │
│  • Async segment writer (H.264 MP4 + Parquet + raw JSONL)   │
└──────────────────────────┬──────────────────────────────────┘
                           │ shared-memory uint8 slots + small control msgs
┌──────────────────────────▼──────────────────────────────────┐
│  GPU Policy Process (optional: H-nets, ACT, Diffusion, ...) │
│  • Windowed uint8 frames + proprioception -> ActionProposal │
│  • Owns model weights, hidden state, and training loop      │
└─────────────────────────────────────────────────────────────┘
```

## Dataset Layout (Logical)

```text
dataset_root/
├── meta/
│   ├── info.json              # schema, codec, profiles, enabled optional streams
│   ├── tasks.parquet          # task_id, goal_text
│   ├── episodes/*.parquet     # episode bounds, split, shard/time/row offsets
│   └── stats.json             # train-split-only normalization stats
├── videos/
│   ├── screen/*.mp4           # [core] short-GOP H.264 shards (IDR shard starts)
│   └── webcam/*.mp4           # [optional] player webcam (same timebase, own index)
├── frames/
│   ├── screen/*.parquet       # frame_id, PTS/timebase, capture_ns, available_ns
│   └── webcam/*.parquet       # [optional] webcam frame index & drop/validity flags
├── signals/*.parquet          # compiled tick state/action, validity, loss masks
├── raw/
│   ├── events/*.jsonl         # [core] append-only raw keyboard/mouse stream
│   └── audio/                 # [optional, each independently toggleable]
│       ├── system/*.flac      #   computer/game audio (stereo)
│       ├── mic/*.flac         #   player voice audio (mono)
│       └── index.parquet      #   per-source sample/time anchors & discontinuities
├── intents/
│   ├── text_events/*.parquet  # [optional] append-only STT/typed revisions (as-of causal)
│   └── plan_events/*.parquet  # [optional] plan lifecycle (create / revise / cancel)
├── derived/
│   └── face_rig/*.parquet     # [optional] gaze & VTuber expression/pose (can run without saving raw webcam)
└── annotations/
    ├── outcomes/*.parquet     # evaluator-only oracle/success labels (never fed to policy)
    └── plan_action_links/*.parquet # post-hoc 1:N / N:M plan-to-execution links
```

## Roadmap & Current Implementation Status (2026-12-09)

> **Verified scope**: Core contracts, capture/tray UI, custom HiT vision, multi-game BC/RL/dialogue trainers, 5Hz/20Hz chunk runner, `action-v2` wide motion, lossless FLAC audio, offline microphone STT batching, Lumine 2 import/distillation, and NAS staging are implemented; at `2d0cbe9` (`active-window`), the full CPU suite passed **632 CPU tests** (5 GPU-only skipped), and on `acecc55`/`9fb420b` (`border-badge` + `hover-dodge`), `test_border_badge.py` (17) and the focused UI suite (84) passed with a live Windows smoke confirming `TRANSPARENT|LAYERED` and `WDA_EXCLUDEFROMCAPTURE` (`0x11`) hold after a dodge cycle (full CPU on `acecc55` ran 645 passed / 5 skipped with 1 Windows `cp949` encoding failure in `test_audio_flac`, also reproducible on `2d0cbe9`). **Unverified scope**: live multi-monitor/non-1.0 DPI scaling, real-game active-window switching and inference badge, real iPhone/Android PWA & firewall prompt, zero speaker-to-mic chime bleed, real-speech STT latency, RTX 2060 (6GB) 150M training/5Hz latency benchmarks, and real NAS throughput remain to be measured.

1. **Core Contract, Replay & Causal Windows (Steps 1–2)**: Action codec (`ui_client_px` / `game_raw_counts`), short-GOP H.264 MP4 + Parquet + raw JSONL `schema 0.4`, deterministic replay, causal `LeGamerWindowDataset`, and `HNetBCPolicy` adapter.
2. **Windows Capture, Sandboxed Execution & Tray App (Steps 3–5, 10B, 10D)**: Monitor/window/follow-active-window (`현재 활성 창 (자동)`) capture, opt-in sandbox executor, PySide6 tray app (left-click toggle, slim right-click menu + optional idle QR, dark/blue `SettingsDialog`, persistent top-left target badge + recording-only 12% cursor hover-dodge across cardless overlays, vertical blue mic meter, top-right `ScoreOverlay`, opt-in 1-switch LAN phone remote PWA, toggleable bleed-free start/stop chimes, async lossless game-audio finalizer, console-less `CREATE_NO_WINDOW` capability-checked FFmpeg), default-ON supervised keyboard/mouse capture, `Ctrl+Alt+F9/F10` quality marks, and ROM-safe Unicode/manual game folder naming ([docs/GAME_NAMING.md](docs/GAME_NAMING.md)).
3. **Custom HiT Vision, Multi-Game Blending & Mini VPT (Steps 9B–9D)**: 100% from-scratch 768px aspect-fit `hit_learned` vision bridge, `MixedGameDataset` (`equal`/`sqrt`/`proportional` weighting + ~95% idle filtering), internet video ingestion, standalone HiT vision pretraining, and shared-HiT inverse dynamics pseudo-labeling.
4. **Specialist Teachers, Quality Feedback, Auto-Grader ReST & BC→RL (Steps 9E–9I)**: Per-game discrete teacher distillation, 3-channel quality feedback (loopback mod bridge / hotkeys / post-hoc grader), pure-NumPy ROI state detector + offline `EmbeddingGemma 2` auto-grader, 6GB-safe sequential ReST loop, and BC-initialized RL fine-tuning (`awr` / `ppo_clip`).
5. **Joint Action+Dialogue & 5Hz/20Hz Chunk Execution (Steps 10A, 10C)**: Shared-brain action AR + natural-language dialogue AR (`lm_head` LoRA + `SpeakGateHead`) and `ChunkExecutionController` (5Hz brain chunk prediction, 20Hz virtual execution, goal/scene/conflict interrupts with guaranteed key release).
6. **Lumine 2 Import, NAS Staging & Remote Teacher Distillation (Steps 11–12B)**: Streaming `LumineResearch/Lumine2-data` TAR importer ([docs/LUMINE2_IMPORT.md](docs/LUMINE2_IMPORT.md)), NAS cold archive → bounded local `E:` segment staging ([docs/NAS_STAGING.md](docs/NAS_STAGING.md)), and license-gated remote Lumine 2 (9B) distillation (`relabel` / `dagger` / `bootstrap`, [docs/LUMINE2_DISTILL.md](docs/LUMINE2_DISTILL.md)).
7. **Live Timing, Wide Motion, Lossless FLAC & Offline Mic STT (2026-12-09)**: `action-v2` `±768px` `multiscale13` motion heads, `live_suffix` 20Hz async timing policy, lossless microphone FLAC and game audio (float32 WavPack or integer FLAC) with async FIFO background encoding, and offline microphone STT batch post-processing (`python -m legamer.tools.stt_batch`, [docs/STT_BATCH.md](docs/STT_BATCH.md)).

> See [DESIGN.md](DESIGN.md) for the full technical design and [docs/BACKLOG.md](docs/BACKLOG.md) for v0.2+ backlog ideas.

## License

Project-owned code is available under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**.

- Noncommercial use, modification, and redistribution are permitted under the license, including its personal-use and qualifying-organization provisions.
- Commercial use outside those permitted purposes requires a separate written license from the copyright holder. Contact [Song-Seng-Hun](https://github.com/Song-Seng-Hun) to discuss permission.
- Keep the license and the [Required Notice](NOTICE) with redistributions.
- Third-party software, model weights, datasets, and other assets retain their own licenses and notices; this project license does not replace them or grant rights to them.

**상업용 이용은 별도 서면 허가가 필요합니다. 비상업적 이용 범위와 예외는 LICENSE 원문을 따릅니다.**

## Step 1: CPU synthetic episode record/replay

The core contracts and codec do not import torch. NumPy UI and dataset support
are optional extras; no screen capture, microphone, GPU or OS input is started.

```powershell
python -m pip install -e ".[dataset,dev]"
# Set LEGAMER_FFMPEG to a verified FFmpeg executable with libx264/libx264rgb.
$env:LEGAMER_FFMPEG = '<absolute path to ffmpeg.exe>'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest -q -p no:cacheprovider
```

```python
from tempfile import TemporaryDirectory
from legamer.envs.synthetic_ui import SyntheticUIEnv, OracleRelativePolicy
from legamer.dataset import EpisodeRecorder, ReplayEnv

env = SyntheticUIEnv()
env.reset(seed=7, split='eval', task_type='drag')
with TemporaryDirectory() as root:
    with EpisodeRecorder(root, env) as writer:
        score = OracleRelativePolicy(overshoot_recovery=True).run(
            env, on_events=writer.record_events)
        episode_id = writer.finalize()
    check = ReplayEnv(root, episode_id).validate()
    assert score['success'] and check['effects_equal']
```

Step 1 defaults to CPU compressed H.264 (`video_profile='h264_yuv420p'`,
libx264, CRF20, fast, GOP10, B0). `EpisodeRecorder(..., crf=...)` changes the
compressed CRF. Use `video_profile='lossless_rgb'` for exact pixel regression
(libx264rgb, CRF0). Dataset metadata pins profile, pixel format, effective CRF
and GOP; one dataset root uses one configuration. Old pre-profile Step1 datasets
are rejected explicitly, not silently reinterpreted.

Both profiles verify frame count/shape and MP4/decoded-frame checksums. Lossless
requires exact raw-pixel parity; compressed frames require per-frame PSNR >=30dB
against the raw reference. `ReplayEnv.validate()` returns `frames_valid` for
profile validation and `frames_equal` for actual pixel equality; lossy validity
must not be described as exact equality. State, effects and observation metadata
remain exact. This gate is an RGB quality check, not an OCR/click accuracy test.
MP4 PTS is a storage-frame index; capture/availability ns in the Parquet index is
the physical timeline. Synthetic post-effect frames use a +1ns phase to avoid
feeding a consequence into its own decision tick.

Only `meta/episodes/<id>.parquet` publishes a completed episode. Assets and
checksums are written before that commit marker. `.pending/` and orphan assets
are not replayable episodes. A killed writer leaves `.writer.lock`; reconcile
its process and staged data before manually removing that lock. Never remove a
live writer's lock. This is process-crash visibility, not a power-loss guarantee.
Successful finalization removes the raw RGB spool and its empty episode staging
directory; failed episodes preserve
staging for diagnosis. Optional streams default OFF; no empty media/text files
are generated. Recording is bounded to 2400 frames by default.

Codec/virtual-executor code was ported from H-nets as the leGamer implementation.
H-nets consumers have **not** switched in this task (that repository is read-only).
The remaining migration is a separate atomic consumer switch to thin imports;
until then, H-nets' legacy codec must not be treated as a synchronized second
implementation. This Step 1 provides virtual replay, not the live handover daemon.

### Windows Raw Input replay acceleration

Wheel installations use the Python Raw Input parser. To speed up cold replay
index builds in a Windows source checkout, run
`python scripts/build_rust_events.py` with the Rust toolchain and locked
dependencies already cached locally. Replay uses the optional DLL automatically
when available and verifies the full input checksum before caching. The DLL is
built locally and is not bundled with the wheel. The focused native tests require
this build; the Python tests also run without it.

## Step 2: causal windows and explicit H-nets BC

`legamer.dataset.window` stays torch-free. `LeGamerWindowDataset(root,
split='train', horizon=4)` uses the same `ObservationAssembler` as live inference.
It returns uint8 `[4,3,256,256]` frames, frame IDs, `frame_pad_mask`, and
`frame_age_ns` (capture staleness relative to each requested slot). Missing
pre-episode slots are zero/PAD with age -1 and ID None; repeated older frames
carry padding flags. No future frame fills an earlier slot. Action targets use
future 20Hz ticks, with terminal and raw compiler ambiguity masks.

Statistics can only be computed on a train reader. Decode caching is a bounded,
per-reader uint8 LRU; this first version sequentially decodes an episode on a
miss. Short synthetic episodes fit the cache. Long-video random seek throughput
and multi-worker total RAM are not validated. The first pilot uses no DataLoader
worker pool and keeps CPU storage separate from GPU tensors.

The optional adapter loads torch/H-nets **only** on explicit import. Install
H-nets separately or set `LEGAMER_HNETS_SOURCE` to its source root. Missing model
dependencies raise an error; no replacement model is selected. Tests that import
all core modules exclude this one opt-in module and separately verify the model
boundary in a fresh subprocess.

```powershell
$env:LEGAMER_HNETS_SOURCE = '<H-nets source root>'
$env:LEGAMER_FFMPEG = '<FFmpeg executable>'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest -q -p no:cacheprovider
# GPU pilot: use a fresh output directory and a read-only official checkpoint.
python scripts/run_bc_pilot.py --out '<new pilot output>' --checkpoint '<base.pt>' --hnets '<H-nets root>'
```

`HNetBCPolicy` freezes the FP32 LM, trains the small VisionHiT/action/bridge/fusion
modules, and uses caller-controlled CUDA FP16 autocast. Each decision replays a
bounded four-frame tape through MultimodalSession in both training and live
inference; it does not retain unbounded cross-decision KV. UI-only action profile
conversion at the H-nets boundary is explicit. The pilot records 80 optimizer
attempts, including AMP skips, and reports held-out loss separately from virtual
closed-loop success/false clicks/holds, inference latency and peak VRAM. Virtual
20Hz time is not a claim that wall-clock inference meets a 50ms deadline.

## Windows selected-window capture (Step 3)

Install the optional `capture` dependencies and provide a working CPU FFmpeg executable through `LEGAMER_FFMPEG`.

```powershell
python scripts/record_window.py --list-windows
python scripts/record_window.py --hwnd 0x123456 --output-dir E:\datasets\sandbox-session --duration 30 --segment-frames 120
```

Pick your local sandbox HWND explicitly, or use `--title-contains` (exactly one match required). The target must remain visible, non-minimized and foreground. Focus loss or client geometry changes discard the current observation and split continuity. Capture failures stop that observation; there is no desktop/screen fallback. `PrintWindow` can block or return black content in unsupported GPU-rendered applications.

Default recording is **screen only**: no keyboard/mouse hooks, audio, microphone or webcam. The optional `InputObserver` interface accepts explicitly supplied, HWND/PID/epoch-bound physical observations; it has no native global-hook implementation in v0.1. Capture segments have `source_kind=window_capture`, physical client geometry and cursor validity. All action loss masks are false (`SOURCE_MISSING` state), so screen-only frames never become expert KEEP labels.

**Whole-monitor capture** (`capture/monitor.py`, the Step 5 tray default): `MonitorBackend` copies one monitor with GDI BitBlt from the screen DC (per-monitor-v2 DPI, physical pixels, negative virtual-screen coordinates allowed) and reuses the same segment/FFmpeg/commit path. There is no focus gating: the whole monitor is recorded whatever is in front, including the tray menu and the record-key prompt when they are open there. Windows marked `WDA_EXCLUDEFROMCAPTURE` (the leGamer overlays and capture border) are left out by Windows. Monitor segments keep `source_kind=window_capture` (the kind ReplayEnv and the window reader accept for captured screens); `capture_json` has `capture_target="monitor"` and the `monitor` rect instead of `hwnd`/`pid`. A monitor rect change drops the observation and splits continuity, as a window geometry change does. Measured on a 1920x1080 monitor: about 18 fps inside the 20 fps loop. Exclusive-fullscreen and some flip-model games bypass the GDI copy and come out black: a frame whose every pixel is at or below 8/255 is dropped (`capture_failed_black`) and the tray tooltip shows 검은 화면만 잡힘 until the next recording; switch such games to windowed or borderless mode. A genuinely all-black scene (a black loading screen filling the monitor) is dropped the same way.

Segments reuse the Step1 H.264 yuv420p CRF20/GOP10/bf0 and fixed 30dB PSNR gate. Session QPC nanoseconds are authoritative; MP4 PTS indexes stored frames, not real-time cadence. `sessions/*.jsonl` records drops and continuity. Completed `meta/episodes` markers expose only fully verified assets; `.pending` and a stale `.writer.lock` after a killed process require explicit operator reconciliation. Do not automatically delete pending media or steal a writer lock. `ReplayEnv.validate()` checks capture media integrity, without claiming synthetic dynamics replay.

## Opt-in own-sandbox execution (Step 4, independent review pending)

Default mode performs no OS input and does not create a native target:

```powershell
python scripts/eval_sandbox_exec.py --ledger E:\datasets\legamer-dry-run.jsonl
```

The following **live** command is for explicit, user-supervised evaluation only after independent review. It opens its own Tk sandbox; it cannot target an arbitrary external HWND. BOTH flags and a click on the sandbox's **Arm** button are required:

```powershell
python scripts/eval_sandbox_exec.py --allow-os-input --confirm-sandbox --ledger E:\datasets\legamer-live.jsonl
```

Esc, Ctrl+C or closing the sandbox requests STOP. Physical input yields control. The native monitor installs keyboard/mouse low-level hooks only while explicitly armed; own injected events are tagged, physical events only signal takeover, and keystroke text is not recorded. The demo uses one immutable 3-second host lease and permits LMB only. `game_raw_counts`, TEXT_COMMIT and policy Escape injection are unsupported. Native driver calls recheck HWND/PID, foreground, geometry, channel support and client bounds. Mouse clicks/wheel require observed acknowledgement of a commanded move.

`VirtualExecutor` is the sole step compiler. Receipts distinguish proposed/accepted/actual dispatched calls/observed effect; absent observations remain null. Rejected and dry-run proposals have no executed records. `driver_kind=fake` means simulation, not OS success. Cancellation records dropped suffixes; release calls remain attributed to the proposal which owned that channel. Disk flush and effect callbacks run outside the execution safety lock. Host receipt errors stop further dispatch.

**Native limits:** SendInput is global. Strict foreground gating also applies to cleanup; if focus/UIPI/driver failure prevents an owned key-up, `pending_cleanup` remains nonempty and the CLI exits 2. Refocus the own sandbox before closing/retrying host cleanup. Never declare those holds released. Process hard-kill, OS/API failure, a focus switch racing the OS dispatch, or a failed native hook are not covered by a same-process guarantee. No native input or live hook installation was exercised in pytest; that separate supervised validation and independent review remain pending. Do not use this version on important applications.

Tests set `LEGAMER_TEST_NO_OS_INPUT=1`, prohibiting real native input/hook startup even in child processes. Structural tests use explicit API stubs. `capture/` stays read-only and unchanged.

## Step 5: Windows tray and input HUD

```powershell
python scripts/legamer_tray.py --demo-hud
python scripts/legamer_tray.py --output-dir E:\datasets\legamer_ui
```

The first command is an animated preview: it creates no recording or native input
resources. The normal command stays in the tray; nothing opens at startup. Only one
tray can run: a second launch prints "already running" and exits with code 3
(`--demo-hud` is exempt).

The icon is a red circle while recording and a blue square while idle or paused
(amber square on error). Left-click toggles recording directly (녹화 when idle,
정지 to save while recording or paused; also wired to trigger emergency stop once
an executor runs in `executing` status), while right-click opens the slim system
menu: status header, `녹화`/`정지` toggle, `재개` (after emergency stop only),
`대상`, `설정…`, `출력 폴더 열기`, `종료`, and—when Phone Remote is enabled and idle—
a pairing QR code at the bottom for instant one-scan phone access. The `대상`
submenu selects the left-most monitor (`왼쪽 모니터 전체`), `현재 활성 창 (자동)`
(opt-in persisted foreground tracking: skips `leGamer`/shell windows, waits cleanly
when none are valid, debounces 350 ms window switches while keeping a shared QPC/mic
spool and async game-audio rollover without re-playing switch chimes), or a specific
window (focus-gated, as in Step 3). A 3 px blue border (no fill, red on black-frame
warnings) with a persistent top-left target badge (`<game> · 창` / `모니터 전체` /
`활성 창 대기 중`, or `<title> · 추론` in `InferenceHUD`) stays visible around the
capture area throughout active recording (`recording`), during `InferenceHUD`
execution, and for 0.5 s after tray hover or menu close.
Hover is read from the icon geometry, so when the icon sits in the taskbar overflow
flyout (`^`) hover does not apply. The border is protected like the overlays below;
if protection fails it is hidden and the tooltip says so. Border coordinates
assume Qt runs unscaled (no `QT_SCALE_FACTOR` / Qt high-DPI scaling), so Qt pixels
equal physical pixels.

Global shortcuts remain active in the background even where omitted from the menu:
`Ctrl+Shift+F9` records/resumes, `Ctrl+Shift+F10` saves/stops, `Ctrl+Shift+F11`
discards only the current uncommitted segment, and `Ctrl+Shift+F12` triggers
emergency stop (`Ctrl+Alt+F9`/`F10` mark quality feedback). Unavailable global
shortcuts are reported in the tray tooltip and the Settings dialog.
One keyboard key also toggles recording (`Pause` by default, configurable in
`설정… → 단축키·입력` via `KeyCaptureDialog`). A press records when idle and saves
while recording or paused; it is registered with `RegisterHotKey` without modifiers
so Windows delivers it only to `leGamer`. Keys that cannot work alone (Shift/Ctrl/Alt,
letters, digits, Enter, Space, Tab, Esc, Windows key, F9–F12) are refused with a
reason; conflicts are shown in the Settings status bar and tray tooltip, and the
key is saved as a virtual-key code in `recording_prefs.json` (`record_key`).
The mouse side button can toggle recording the same way (`설정… → 단축키·입력`:
`위` = X2, `아래` = X1, `끔` = default), polled with a 400 ms lockout so clicks
also reach the foreground app.
Previously committed segments survive `Ctrl+Shift+F11` discard. With a window target,
clicking the tray pauses the focus-gated recorder; returning to the target starts
a new segment. Closing from `종료` saves the remaining segment before exiting.

Four cardless overlays appear while recording (hidden at idle, after save/discard,
on emergency stop, and on error; `--demo-hud` starts recording so it shows them):
a bottom-center subtitle strip (`SubtitleOverlay`, nothing drawn without live text),
a top-right mod feedback HUD (`ScoreOverlay`, hidden unless `LoopbackFeedbackBridge`
receives live `mod_bridge` signals; shows connection dot, score, reward delta, and
sanitized tag in outlined subtitle typography), a bottom-right input cluster
(`InputOverlay`, left-hand block `Esc–5 / Tab–T / Caps–G / Shift–V / Ctrl Alt Space`,
mouse `L/R/wheel/X1/X2`, fading motion arrow, recording dot; fades after 2 s idle;
variant A default), and beside it a compact vertical blue mic meter (`MicOverlay`,
7 segments with peak-hold, dimmed amber on too-quiet, red slashed mic on error).
During recording (`recording` / `paused_focus`), moving the cursor within ~30 px of
any overlay or the border target badge fades that item to a ~12% trace so underlying
game UI remains readable; hover-dodge stays OFF in `InferenceHUD`. The input
cluster is a **read-only polling preview**, not recorded expert input
labels. Wheel notches cannot be polled, so the wheel flash has no live source yet.
`TrayApp.feed_subtitle(TextEvent, now_ns)` provides a live-STT display slot with
revision/retraction handling; no ASR engine is started live.

Clicking `설정…` in the tray menu opens the non-blocking capture-excluded dark/blue
`SettingsDialog` with top health indicators (background-probed `ffmpeg`, record key
registration, prefs save state), media and alert options (`시스템 소리` off/on,
`마이크` off/text-only/audio+text, `웹캠` off/face-rig/video+face-rig,
`녹화 시작/끝 알림음` on/off — pre-mic start chime and post-stop chime kept out of
recordings), opt-in **폰 리모컨** (`OFF` by default; stdlib LAN HTTP PWA with a
single big start/stop switch, pure-Python QR pairing, and token+CSRF protection),
hotkey and side-button controls, game-folder naming and `exe` alias cleanup, and
read-only runtime/env diagnostics. Preferences are saved immediately to
`%LOCALAPPDATA%\legamer\recording_prefs.json`, while repository defaults remain
screen+input only (`OFF`, aside from `sound_cues=True`). Non-off mic modes record
lossless `.flac` sidecars on the next recording start for offline post-processing
([docs/STT_BATCH.md](docs/STT_BATCH.md), backwards-compatible with `.wav`), and
`system_audio=on` records separate per-process WASAPI game audio (`.wv` for float32, `.flac` for integer PCM) when
targeting a window (encoded asynchronously in a bounded background queue so `stop()`
returns immediately while draining cleanly at exit); webcam remains a preference only.
FFmpeg invocations on Windows use `CREATE_NO_WINDOW` with `stdin=DEVNULL` so no
console window flashes. Normal tray recording captures supervised physical
keyboard/mouse input by default; `--no-input-capture` selects screen-only.
See [docs/TRAY_RECORDER.md](docs/TRAY_RECORDER.md) for boundaries and verification. The demo never writes recording preferences.
Qt dependencies are optional (`ui` extra) and isolated under `ui/`. The UI uses
**PySide6 Essentials** (QtCore/QtGui/QtWidgets), not PyQt5. Install with
`python -m pip install ".[ui]"` in your activated virtual environment. See
[licensing and Qt distribution requirements](docs/LICENSING.md).

On Windows, each overlay verifies `WDA_EXCLUDEFROMCAPTURE` and click-through/no-focus
styles before display. If protection fails, it stays hidden and reports the
failure in the tray tooltip; restart to retry. Windows display affinity is not
an absolute guarantee for every third-party capture implementation. Native
protection and global-shortcut behavior still need an interactive Windows smoke
check. Automated UI tests use offscreen widgets and stub Win32 APIs.

For a safe exported preview:
```powershell
$env:QT_QPA_PLATFORM='offscreen'
$env:LEGAMER_TEST_NO_OS_INPUT='1'
python scripts/legamer_tray.py --demo-hud --export-preview E:\preview.png --quit-after 1
```
The export paints a mock game scene under the real overlay widgets; add
`--preview-empty-subtitle` to check that the subtitle strip vanishes.
