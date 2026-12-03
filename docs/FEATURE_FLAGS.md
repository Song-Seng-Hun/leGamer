# Policy and runtime options

Apply BACKLOG section 9: use proven benefits on their owning route; retain an override only with a clear purpose.

| Option | Default | Selection and when to override |
| --- | --- | --- |
| `HNetBCPolicy.realtime_accel` | `"auto"` | Native H-nets CUDA graphs and first-committed-step action decode run automatically on CUDA + policy eval + no_grad. CPU, train, and gradient-enabled calls use plain native execution. Use `"off"` for controlled A/B or capture diagnostics. Capture errors propagate; there is no silent fallback. |
| `BoundedSession.checkpoint_center` | `True` | CUDA gradient-enabled training recomputes the native center append during backward to save activation memory. No effect on CPU/no_grad. Disable only for gradient parity checks or when activation memory is ample. |
| `profile_latency` | `False` | Enable only when collecting synchronized CUDA stage timings; synchronizations affect throughput. |
| `max_center_tokens` | `256` | Native rolling KV budget. S/conv/Lattice memory persists while expired attention keys are evicted and rebased. Raise only after measuring latency/VRAM; not equivalent to unbounded attention. |
| `horizon` | `4` | Learned action trajectory horizon. Auto inference executes one committed step with native prefix decode; text-ready states retain full future payload validation. Training still uses the full horizon. |
| `vision_backend` | `"hit"` | Explicit architecture choice. Current trained B_hit uses `"hit_precision"`; `"conv_precision"` is a positive control. Match learned weights. No external pretrained backbone. |
| `vision_cfg` | `None` | Configure the plain hit research backend; precision backends own their shape contracts. |
| `num_mem_tokens` | `0` | `8` enables experimental recurrent slots; use only for controlled memory trials with goal-retention checks. Current evidence does not justify default MEM8. |
| `mem_placement` / `mem_write_mode` | `"pre_center"` / `"broadcast"` | MEM8 research choices, including `"post_center"` and `"selective"`. Match training weights; do not switch a trained policy silently. |
| `memory_chunk()` | explicit context | Training TBPTT span. Detaches state at exit; ordinary consecutive decisions detach between ticks. |

Reset, discontinuity, train/eval and device conversion invalidate graph/state caches. Inference mode changes reset episode-local state before selecting the new route. Existing FP16 autocast is caller-owned; Lattice parameters and recurrent S stay FP32. CUDA graphs are provided entirely by H-nets (`4384ee0` or a compatible later version).

Native OS execution remains opt-in behind the existing executor/lease/focus gates. Acceleration does not grant execution permission. Core, dataset, capture, execution and environments remain torch/PyQt-free.

## Measured cold-start tradeoff

On the fixed RTX2060 B_hit ABBA run, auto first-tick capture cost was 2.32-2.66 seconds; each explicit reset invalidates captures. Keep auto for persistent real-time sessions. For isolated one-shot decisions or a diagnostic that resets on every decision, use off to avoid repeatedly paying capture cost. Warm wall p50 was 169.38ms (off 435.22ms); after a full rolling window it was 121.08ms. These are measured workload statistics, not latency bounds.
