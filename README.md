# leGamer

**A LeRobot-inspired data, capture, training, and safe execution pipeline for PC & game agents.**

`leGamer` replaces robot joints and cameras with **computer actions and streams** — screen video, raw keyboard/mouse input, plus **independently optional** system audio, player microphone, player webcam, and timestamped player plan/speech transcripts — using the same core efficiency philosophy as [LeRobot](https://github.com/huggingface/lerobot):

- **Video-Compressed Datasets (MP4 + Parquet + Raw Sidecar)**: Store screen streams as short-GOP **H.264 MP4** video shards instead of gigabytes of loose PNGs or uncompressed arrays, paired with **Parquet** tick tables and **append-only raw input logs** so 20Hz/60Hz training tables can be recompiled without losing sub-tick clicks or double-taps.
- **Unified `record → replay → train → eval` Contract**: One CPU-serializable observation/action/receipt contract shared across offline recording, deterministic replay, dataset windowing (`delta_timestamps`), and live closed-loop evaluation.
- **Profile-Separated Action Space**: Clean separation between UI cursor pixel deltas (`ui_client_px`) and 3D/FPS raw mouse counts (`game_raw_counts`), unified with relative `(dx, dy)` chunks and 4-state (`keep / down / up / click`) channels.
- **Two-Process Low-RAM Runtime**: A lightweight, `torch`-free **CPU I/O Owner** (capture, raw input, recording, safety STOP/takeover, execution) separated from the **GPU Policy Process** — designed from day one for consumer hardware (e.g., 16GB RAM / 6GB VRAM).
- **Model-Agnostic Core**: Core package has zero dependency on any specific neural architecture. Plug in models such as [H-nets](https://github.com/Song-Seng-Hun/H-nets) or your own policy via thin adapters.

---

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

## Roadmap (v0.1 Minimal Usable Path)

1. **Pure Contract & Synthetic UI `record → replay`**: Action codec, profiles, raw events, execution receipts, and deterministic synthetic UI replay with zero oracle leakage.
2. **Dataset Windowing + `H-nets` Adapter + First BC Pilot**: Causal 4-frame + future-`H` action windows, train-only stats, and closed-loop evaluation on 6GB VRAM.
3. **Windows Window-Scoped Capture (Read-Only)**: Focus-gated recording of a user-selected local sandbox window with crash-safe segment finalization (no input injection).
4. **Opt-In Sandboxed Execution**: Live closed-loop evaluation with verified STOP, user takeover, lease expiry, and owned-key release.

> See [DESIGN.md](DESIGN.md) for the full technical design and [docs/BACKLOG.md](docs/BACKLOG.md) for v0.2+ backlog ideas.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
