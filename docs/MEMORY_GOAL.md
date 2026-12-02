# Step6B: episode memory and goal-conditioned adapter

`HNetBCPolicy` remains the existing opt-in import. `HNetPolicyAdapter` is its
public descriptive alias, not another implementation. All torch code remains
in `legamer.adapters.hnets`; importing core/data/capture/exec/envs needs neither
torch nor H-nets. The H-nets source checkout and pretrained checkpoint are not
changed.

## Lifecycle

```python
policy = HNetBCPolicy.from_checkpoint(checkpoint, num_mem_tokens=8)
policy.reset_memory('episode_start')
step = policy.predict(sample)
```

Supply `episode_id`, monotonic `decision_ns`, window identity (`target_hwnd` or
`target_version`), `control_source`, `input_epoch`, and explicit `discontinuity`
when appropriate. New episodes/windows/source boundaries/epochs and repeated or
backwards decisions reset state. Explicit reset records its reason. Samples
without host identity use an anonymous scope for old single-call integrations;
they cannot provide automatic cross-episode isolation. Reset explicitly there.

ObservationAssembler now includes per-frame availability and target versions.
On a source/window/discontinuity reset, old frames are excluded rather than
re-ingested from the four-frame window. Repeated frame IDs are not re-encoded.
Caller metadata is a host contract; arbitrary externally supplied IDs do not
establish trustworthy observation provenance.

A memory reset does not stop an executor, release a held key or grant input
permission. Coordinate it with the I/O owner's takeover/STOP acknowledgement.
Reset again after loading different adapter weights into a live instance.

## Bounded state

The adapter-owned BoundedSession keeps native recurrent GDN S/conv/key-shift and
Lattice state. At the attention budget, it evicts oldest KV rows and rebases
retained RoPE keys by the same constant position shift. V-blend finalized values
and the pending value stay aligned; clearing all KV also clears its pending V.
The absolute central event clock stays monotonic for Lattice; retained count,
attention buffers, audit tape and frame-ID cache stay bounded. This is a declared
sliding-attention policy. After eviction it is not equivalent to unbounded full
attention, including learned sink interaction. CPU tests check native parity
before eviction and finite bounded operation after it.

Inference `predict()` uses no-grad. Default separate training calls detach
carried tensors while preserving their values. For short sequence TBPTT:

```python
with policy.memory_chunk():
    losses = [policy.loss(s)['loss'] for s in consecutive_samples]
    sum(losses).backward()
    optimizer.step()
```

The host chooses a finite chunk; the context detaches state on exit. Frozen LM
weights stay FP32/eval and receive no gradients. CUDA-only non-reentrant center
checkpointing recomputes activations to fit the6GB budget. CPU uses the direct
path; the installed CPU Triton loader emitted access-violation diagnostics when
checkpoint lazily imported Dynamo, so no package/settings were altered.

## Optional8-token memory

`num_mem_tokens=0` disables MEM. `8` carries eight learned initial Dcenter-width
slots. A small low-rank attention read conditions current central inputs; a gated
write uses the current center action readout to update slots for the next tick.
It is an adapter-side recurrent read/write block allowed by the brief, not a
claim of reproducing a particular RMT paper or adding vocabulary tokens. Reset
restores the learned initial slots. The gradient/reset unit tests cover ON/OFF.

## Goal conditioning

Trainable UTF-8 byte-goal embeddings condition central inputs/readout. A small
learned goal/context query attends over pooled RGB+XY cells to form an additional
central spatial summary alongside HiT. It reads pixels and goal only, never a
target bbox/identity. H0 training supervises motion, supported LMB, wheel-zero and
text-zero fields. Future H1-H3 decoder quality is not claimed by this pilot.

## Synthetic evidence and limits

MemoryCueEnv is torch-free: two cue ticks, grayscale delay distractors, four
random-position colored buttons, and termination on the first choice click.
Pre-choice actions cannot encode the answer in cursor/held state. Goal text is
constant across hidden answers. Oracle access is confined to demonstration labels
and evaluator success; no phase/hidden cue/target metadata enters the policy.

Frozen GPU Pilot:120 goal updates x4 examples; A/B/C24 episode updates each,
train delay8, TBPTT16; six training layouts xfour cues each; three held-out layouts xfour cues per delay8/12/20; A resets every tick,
B keeps the session with MEM0, C keeps it with MEM8. A ingests the causal four-frame
window each decision; B/C ingest only new frame IDs. Therefore A-vs-B is a complete
ingestion-policy comparison, not an isolated claim about one recurrence parameter.
One seed and this budget support exploratory results, not a convergence/general
architecture claim. Per-delay seeds differ, so within-arm delay differences also
include layout variation. All arms use the same predefined cases.

Same-screen swapped-goal evaluation asserts identical initial images before
changing only the requested target. Separate fresh SyntheticUI click/toggle/drag
holdout is not the historical Step2 set; its score cannot be called a paired
improvement over1/12. False clicks, attempted clicks, stage latency and allocated/
reserved VRAM are reported with denominators. Zero clicks are not successful
control. Read the exact frozen recipe and failure records in the artifact folder.

The original seed-modulo cue selection was invalidated before held-out evaluation:
its seed also determined distractor position and could create a shortcut. The
corrected actual case generator crosses every visual layout/distractor tape with
all four hidden answers. A dedicated CPU test compares the complete last-four-frame
choice inputs across variants and requires four different correct targets. With
deterministic inference, stateless A can solve at most one variant per layout.
Only experiment-3 supports final performance numbers. The independent goal warmup
is reused byte-for-byte from experiment-2, not its invalid memory training.

Training samples must be chronological episode chunks. For shuffled independent
windows, explicitly reset_memory('episode_start') for every sample; a random-window
sampler does not train episodic memory. No live environment or real native-input
data is used by this synthetic pilot.

## Closed Pilot outcome

Experiment-3 completed normally: all three arms scored0/36 memory,0/12
same-screen swapped goals, and0/12 fresh SyntheticUI. Memory and goal tests
had0 click attempts, so0 false clicks is not useful control. Mean memory
predict latency was769.44ms A,485.47ms B and462.07ms C. These are single
sequential measurements, not an isolated MEM speedup claim. Training skips0.
A/B/C training peaks were935.6/932.0/943.7MiB; common warmup peak1069.5MiB.

A training-input CPU diagnostic found decoder.condition tanh saturation in
92.2..93.8% of units after warmup and96.9..98.4% after A memory training
(four training examples, not heldout). Goal discrimination improvement is NOT
verified. Close the memory-benefit question as inconclusive under this recipe;
MEM8 stays opt-in and these learned adapters are not deployment candidates.
Correct the common action-head/goal overfit sanity before another memory study.

Final delivery CPU suite:151 passed,1 failed; all8 Step6B cases passed.
The failure is the existing Step3 BitBlt prohibition against another owner's
new capture/monitor_capture.py, outside this task's write scope. Do not report
full regression passing. An adapter rejection-branch missing exception import
was reproduced, fixed, and covered by the owned bounded-session rollback test.
Frozen experiment sources remain preserved; no result, split or budget changed.
