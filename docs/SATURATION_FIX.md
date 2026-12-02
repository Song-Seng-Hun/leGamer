# Step6C: bounded condition projection and training-feature calibration

The actual `HNetBCPolicy.action.decoder.condition` is now an adapter-owned
`NormalizedCondition(nn.Linear)`. H-nets source and the protected LM checkpoint
are unchanged. Weight/bias names remain; the module also stores gain_logit and
training-only feature_mean/feature_scale buffers.

## Numeric boundary

1. Subtract the frozen training feature mean and divide by its per-feature std
   (floor .01). Defaults are mean0/scale1 before calibration.
2. Apply per-row input LayerNorm, the Linear projection, output LayerNorm, and
   a scalar gain `.5 + sigmoid(gain_logit)` (initial1, always below1.5).
3. The native decoder applies its existing tanh. No activation clipping, altered
   saturation threshold, logit masking trick or H-nets edit is used.

For finite inputs, output mean square is below2.25, hence fewer than9% of units
can exceed absolute5; for64 units, at most5/64 can. Logged training probes were0%.
This bound does not prove useful actions. Goal/state logits and tiny gradients
are checked separately, and closed-loop training gates are required.

```python
# Offline TRAINING features only, collected with fixed encoders:
condition = policy.action.decoder.condition
condition.calibrate(torch.cat([central[:, 0], state_token[:, 0]], dim=-1))
```

Do not fit from evaluation or live traffic. Save/load the learned adapter state
to preserve its statistics. Loading just the LM checkpoint creates an untrained
adapter. Old adapter weight/bias tensors remain loadable with explicit missing-key
handling, but their old predictions/quality are not preserved. Encoder changes
need a new recorded training calibration; no silent online updates are performed.

## Observed cause and bounded Pilot

On eight saved Step6B training inputs, inputRMS~.99 while the legacy learned
projectionRMS~10.23..10.53 and abs>5 rate92.2..98.4%. A new Xavier projection on
the same inputs had RMS~.36. Legacy row alignment|cos|~.48..50 explains the large
projection despite only modest row-norm growth. The normalized projection gave0%.

On current training scenes,99.88% of input energy was in the common mean. Per-row
LN left goal cosine~.99968; training-feature centering/scaling changed it to~.56.
These are training-only diagnostics, not heldout performance results.

- Output normalization alone: clean goals1/14,1/14,2/14 at500/1000/1500 updates.
- Training-feature calibration:4/14,6/14,6/14; saturation0%.
- Cached H0 joint accuracy162/168=96.4% exposed a separate coverage error: cached
  default cursor128,224 differed from actual seeded starting states.
- `goal_demonstrations` now yields actual initial states and causal oracle
  trajectories with labels separate from observations. The fixture test checks
  real starts, identical swapped-goal pixels and causal frame availability.
- Fifty actual trajectory states +500 bounded corrective updates reached12/14.
  The original14/14 gate failed and remains recorded.
- Planned independent B(memory0) sanity with goal rehearsal reached1/8,2/8,2/8
  memory and11/14,10/14,12/14 goals at500/1000/1500. Saturation remained0%.

Overall Gate1 FAILED (requires14/14 clean goals and6/8 clean memory together).
No heldout A/B/C was run. MEM8 effectiveness was not measured. A frozen-feature
decoder probe does not establish general memory architecture quality or full
end-to-end encoder training. Native first-choice readouts differ across cues;
the failure does not prove that the internal cache contains no cue information.

## Execution paths and evidence

`scripts/eval_saturation_gate.py` is the current training-only memory-sanity
continuation, using recorded parent caches/weights. Its original calibration and
coverage stages are retained as exact source snapshots in the run artifacts.
It does not start the heldout runner. Example used for the final sanity:

```
python -I -B scripts/eval_saturation_gate.py --out <new-output> --source-gate E:/dev/ml_proj/runs/legamer_step6c_saturation_fix/gate-coverage
```

`scripts/eval_memory_ablation.py` now requires `--gate-file` and refuses a failed
or incomplete gate BEFORE output creation, model allocation or heldout access.
Its fresh-cohort positive path is prepared but NOT runtime-tested, because Gate1
failed. Do not describe its prospective metrics as results. The retained warm_data
fixture is used by historical diagnostic scripts; the obsolete warm-training
fallback is removed. Old execution sources remain in Git/experiment snapshots.

Artifacts: `E:/dev/ml_proj/runs/legamer_step6c_saturation_fix/`.
Raw failures, setup corrections, cache/failed weights, recipes and source snapshots
are preserved. `gate1_sanity.json` is the latest result; stage-specific files keep
earlier failures. No thresholds, success rules or heldout labels were changed.

The optional H1 training compute shortcut was rejected by native HNetConfig's
H4..8 check and never adopted. Native H4 remains. Only H0 was supervised; future
micro-step quality is unverified. No live OS input or GPU jobs remain from this task.

CPU regression:154PASS/1FAIL, new3PASS. The sole full-suite failure is the existing
BitBlt prohibition against another owner's monitor_capture.py; neither file is
changed here. Final runner refusal checks pass without CUDA initialization.
Independent review and deployment are pending; learned controllers are not approved
for real input execution.
