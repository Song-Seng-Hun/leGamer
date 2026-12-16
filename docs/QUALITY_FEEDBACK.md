# Optional quality feedback

> **Anti-Cheat Guardrail**
> Do NOT use the mod bridge on commercial or online games with anti-cheat systems. For anti-cheat protected games, use live hotkey tagging or post-hoc grading instead. Agents must follow this restriction. This bridge receives user/mod-provided events only; it never reads game memory, injects game code, or synthesizes OS input.

## Three channels, one optional sidecar
`feedback/<episode_id>.parquet` contains `episode_id`, `occurred_ns` (capture-session clock nanoseconds), `source` (`mod_bridge`, `hotkey`, `posthoc`, `auto_grade`), finite `reward`, optional cumulative `score`, `event_tag`, optional `outcome` (`win/loss/neutral`), and retroactive `window_ms`.

The sidecar is evaluator metadata, never a policy observation. Original frames, signals, media, episode markers and hashes are not rewritten. Missing sidecar means neutral weight 1. Sidecars are single-writer, atomic replacements; the grader appends existing rows. Do not grade the same episode concurrently. Training snapshots weights at trainer construction; restart the trainer to pick up new grades.

### Live hotkeys
Tray defaults: **Ctrl+Alt+F9** good (+1), **Ctrl+Alt+F10** mistake (-1), covering the preceding 4000 ms. Bare F9/F10 are not reserved. Change or disable them:
```powershell
python -I -B scripts/legamer_tray.py --good-hotkey Ctrl+Alt+G --mistake-hotkey Ctrl+Alt+M
python -I -B scripts/legamer_tray.py --good-hotkey "" --mistake-hotkey ""
```
`TrayApp(good_hotkey=None, mistake_hotkey=None)` also disables them. Supported syntax: Ctrl/Alt/Shift/Win plus A-Z/0-9/F1-F24. Windows registration conflicts are reported through the existing tray shortcut warning. Recording/stop shortcuts stay intact. Marks are no-ops when idle, emergency stopped, or focus-paused; recording can also be tagged through the Qt-free `SessionController.mark_feedback` helper. The I/O thread serializes marks, capture and sidecar writes. On segment commit, marks flush; cancelling the current segment discards its marks. A retroactive hotkey window can cover the preceding committed segment too.

### Opt-in local mod bridge
**The Anti-Cheat Guardrail above applies.** Start with `scripts/legamer_tray.py --feedback-bridge-port 17845`. Nothing listens by default. Binding is strictly IPv4 `127.0.0.1`, never a public host. API: `LoopbackFeedbackBridge(episode_id, port=0)` provides its actual `.port` and nonblocking `.drain()`; session integration supplies the current episode and receipt timestamp. No background thread is started. It processes at most 256 datagrams per poll; oversize/invalid packets increment `.rejected` and are dropped. Close it or use a context manager.

One UDP JSON object per packet (max 8 KiB):
```json
{"episode_id":"current-id","reward":1.0,"score":120.0,"event_tag":"boss_clear","window_ms":4000}
```
Use current episode IDs to reject stale packets. If `occurred_ns` is omitted, receipt time in the recorder clock is used. A mod's wall clock or arbitrary monotonic epoch is NOT interchangeable with this clock. Explicit timestamps must use the recorder's clock metadata; no automatic synchronization is claimed. `read_feedback_jsonl(path, episode_id=..., default_ns=...)` offers passive file ingestion with the same parser. Unknown/duplicate fields, NaN/Infinity, invalid timestamps/tags/sources and cross-episode IDs are rejected. JSON fields are data, never commands/approval. Local UDP has no authentication or delivery guarantee: enable only for a trusted local producer; a marker is not proof of game success.

### Post-hoc grading
```powershell
python -I -B scripts/grade_episodes.py --dataset-root E:\datasets\game --episode-id ep-1 --outcome win --reward 1
python -I -B scripts/grade_episodes.py --dataset-root E:\datasets\game --episode-id ep-1 --from-jsonl E:\grades.jsonl
```
Scalar grades use `event_tag=episode_summary`, `window_ms=0` and episode end time, applying to the entire episode. JSONL may specify local windows; its source is `posthoc`. Safe episode ID and committed marker required. A window0 non-summary event applies only at its exact timestamp; specify a positive window to cover nearby ticks. Cumulative `score` is stored for analysis; it is not automatically converted into rewards. Do not mix repeated grading imports unless the duplicate reward is intentional.

## Reward-weighted BC fine-tuning
`scripts/train_step9c_multigame.py --use-quality-weights ...`, or `MixedGameTrainer(..., use_quality_weights=True, exclude_negative=True, max_quality_weight=3)`.

Feedback sidecars of at least 8 KiB reuse a disposable Arrow range map from
`.feedback-range-cache` when the feedback bytes and training tick times match.
Quality settings such as the maximum weight and negative-event exclusion are
applied on each run. The original sidecars remain the source of the reward data.


Default OFF leaves the original sampling RNG/loss path unchanged. ON sums applicable rewards per tick. Negative net reward gives weight0; positive net reward gives `min(3, 1+reward)`. Neutral is1. Whole-episode win multiplies by1.5 (capped); loss defaults0. A neutral outcome alone does not erase a negative reward. The winning outcome never rescues a negative tick. Excluded anchors are removed before sampling and excluded future horizon targets are masked, so mistakes do not re-enter through an earlier anchor. If all eligible ticks are removed, training raises a clear error. Per-game balancing is recalculated on remaining ticks.

`total_loss = sampled_quality_weight * action_loss + reconstruction_loss`; reconstruction is not weighted. Step logs include `quality_weight` only when ON. Positive weights apply to the sampled action chunk, with nonpositive future targets masked; this is not per-future-step positive weighting. Quality filtering is a selection heuristic, not online RL or a demonstrated policy-quality improvement. Bad labels or uncalibrated reward scales can bias fine-tuning; freeze the grade definition and evaluate against unweighted BC before claiming a gain.
