# Chunk execution: brain every 4 ticks, hand every 50ms

`HNetBCPolicy.predict_chunk(sample, commit_prefix=None)` evaluates vision/center
once and returns the requested ActionChunk prefix. None means the configured
action horizon (normally 4). Prefix must be an integer1..horizon. The adapter
restores the public leGamer action profile after native internal conversion and
trims native full-horizon proposals to the requested length. Action timings are
included in `last_timings`. `predict(sample)` still returns the same native
single ActionStep through this shared path with prefix1; existing single-step
callers and the native GPU first-step optimization remain supported.

## Use the chunk route

```python
from legamer.runtime.chunk_runner import rollout_chunked
from legamer.envs.synthetic_ui import SyntheticUIEnv

policy.eval()
policy.reset_memory('discontinuity')
result = rollout_chunked(SyntheticUIEnv(), policy.predict_chunk,
                         max_steps=12, commit_prefix=4)
```

Steady 12 hand ticks use 3 brain calls, 4 delivered/executed steps per call.
The virtual tick times are0,50,...,550ms. Prefix4 corresponds to a 200ms brain
cadence (5Hz), while hand ticks are20Hz. This is a virtual/synthetic schedule;
it does not establish wall-clock deadlines or real-game model quality.

The old `synthetic_rollout.rollout` and `predict` are deliberate single-step
compatibility/debug paths. Select `rollout_chunked`/`predict_chunk` for chunked
experiments; this patch does not silently change historical single-step results
or connect unattended OS execution.

## Controller contract

`ChunkExecutionController(predict_chunk, commit_prefix=4, ...)` calls a predictor
that accepts `predict_chunk(sample, *, commit_prefix=...)`. It caches only the
committed steps, validates50ms offsets and action-unit profile, and reuses them
between brain calls. Returned native step objects are validated/converted to
leGamer core ActionStep at the runtime boundary. Host execution bindings and
observation IDs are supplied by the runner, never granted by model metadata.

`next_step(sample, current_frame=None, goal_text=None)` returns `(step, meta)`.
The caller obtains a fresh causal sample every tick, including cursor/held state.
Explicit goal_text overrides the predictor's goal too. current_frame is for
scene detection; sample images/IDs/timestamps must still describe that observation.
Indices in `chunk_step_index` and boundary callbacks are zero-based. Counters
assume a returned step executes; call `reject_last_step()` on rejected execution
to roll its count back and invalidate the tail. The supplied rollout does this.

- `interrupt_on_goal_change=True`: a changed goal discards the old tail before
  the next hand step and queries the brain from the new sample.
- `scene_change_threshold=None`: off by default. Set a normalized MAE threshold
  in(0,1] when abrupt global scene transitions make queued actions stale. Calibrate
  it for the environment; animation/camera motion can cause false interrupts.
  Frames must be nonempty uint8 CHW or HWC with matching shape/layout. The start
  frame is copied, so reuse/mutation of a capture buffer cannot hide a change.
- `stop_predicate(step,index)`: evaluated on the prior executed step at the next
  hand tick. True discards its remaining tail, records boundary_stop and queries
  the brain early. It is a side-effect-free hook for future variable-length
  boundaries. Naturally exhausted chunks need no extra boundary interrupt.
- `invalidate('manual_reset')`: drops queued steps; focus-loss/emergency hosts
  use this to reject stale plans. It does not release physical keys by itself:
  the execution owner must also apply its STOP/release contract. It grants no
  OS-control authority. Invalidate alone is not a physical emergency stop.

Meta includes reuse/index/interrupt reason, brain-call latency and running
counters. Stats return brain_calls, executed_steps, steps_per_brain_call and
interrupt_counts. Latencies cover brain calls only, not capture/executor timing.

## Virtual execution and safety

The rollout acquires an observation at each tick, executes one cached step through
one persistent VirtualExecutor, advances by50ms and applies resulting events once.
That executor retains held-key/tap-cleanup ownership across chunk boundaries.
ActionConflict rolls back the rejected-step counter and invalidates the tail;
the next tick replans from actual state. Task completion drops the remaining
tail. A finally block hard-cancels the executor and applies owned release events,
including when prediction or boundary code raises. No OS input is synthesized.
Synthetic UI supports LMB; other channels are rejected by the host allowlist.

## Evidence limits

CPU tests cover the native tiny HNet policy, prefix/type compatibility,12 ticks
with3 calls, goal/scene/boundary/manual interrupts, conflicts and exception cleanup,
task-completion tail discard and real model->SyntheticUI rollout. No live game,
150M/768px GPU multi-step latency,5Hz deadline guarantee or skill gain was measured.
Native H-nets and the protected checkpoint remain unchanged. This implementation
has one synchronous owner; integrating a real-time process requires the existing
lease, receipt, takeover and STOP boundaries rather than replacing them here.
