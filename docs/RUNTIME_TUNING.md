# Runtime tuning

leGamer reads one machine-local JSON profile at startup. On Windows, put overrides in
`%LOCALAPPDATA%\legamer\runtime_tuning.json` or set `LEGAMER_RUNTIME_TUNING` to a specific JSON file before launching.
Restart the tray or the runtime after editing it. A missing default profile uses the bundled settings.
A missing explicitly named file, unknown key, or out-of-range value raises an error.

The [bundled defaults](../src/legamer/core/runtime_tuning.json) show every key. A local profile can include only
the values you want to change.

```json
{
  "capture_prewarm_interval_ms": 1500,
  "model_frame_poll_ms": 3,
  "runtime_shutdown_wait_ms": 5000
}
```

| Key | Default | Allowed | Effect |
| --- | ---: | ---: | --- |
| `preview_poll_ms` | 20 ms | 5–200 | Poll the tray's preview and shortcut state. |
| `capture_prewarm_interval_ms` | 1000 ms | 100–60000 | Check the idle window or monitor for capture-session preparation. |
| `window_settle_ms` | 350 ms | 50–5000 | Require a new window to stay stable before switching video or game audio. |
| `auto_game_delay_ms` | 0 ms | 0–5000 | Give the active game time to regain focus before automatic naming. |
| `audio_finalize_slots` | 4 | 1–16 | Bound submitted saves for the single audio encoder. |
| `audio_backlog` | 8 | 2–64 | Bound submitted and waiting audio saves before deferring work to recovery. Must be at least the submitted-save limit. |
| `model_frame_poll_ms` | 2 ms | 1–20 | Wait before polling again for an available inference frame. |
| `model_state_poll_ms` | 3 ms | 1–20 | Wait before retrying unavailable actuator state. |
| `runtime_wait_poll_ms` | 10 ms | 1–100 | Wait between the runtime parent's event drains. |
| `runtime_shutdown_wait_ms` | 3000 ms | 1–30000 | Set the default grace period before escalating child shutdown. |

An explicit `auto_game_delay_s` API argument or `runtime.join_timeout_s` in the async launch JSON takes precedence.
Use the async launch JSON for `plan_lead_ms` so latency replay can use the same value.
The 20 Hz recording/inference period, learning frame stack, focus masks, and action safety deadlines
keep their deployment definitions. Increasing polling intervals can reduce wakeups and delay observable updates.
