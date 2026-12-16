# Offline auto-grading and bounded ReST

External embeddings are **offline judges only**. `HNetBCPolicy` and `LearnedHiTPrecisionBridge` keep our own HiT vision. No model/network resources load when importing the ROI/grader/ReST modules.

## Fixed ROI states (no GPU)
Use a `RoiBox(x0,y0,x1,y1)` in normalized screen coordinates and a `RoiTemplate` containing a gray reference patch (normally32x32). `extract_roi_patch(frame_chw_uint8, box)` samples only that region. Similarity blends grayscale L1 and normalized correlation; flat patches use a finite L1 fallback.

`RoiStateDetector(templates,min_consecutive=2).update(frame,timestamp_ns)` debounces matching frames, emits the highest eligible match and latches it. Release requires repeated misses below threshold minus0.03; call `reset()` on a new episode. Save/load JSON packs with `save_roi_templates` / `load_roi_templates`. Packs are data, not code. Example creation:
```python
box = RoiBox(.35,.15,.65,.30)
template = RoiTemplate('victory', box, extract_roi_patch(reference_frame,box),
                       threshold=.95,reward=1,outcome='win')
save_roi_templates('game-roi.json',[template])
```
Boxes and gray template statistics are cached; geometry changes refresh sampling coordinates. Background outside the ROI does not affect a match. Dynamic/transparent content **inside** a ROI, UI/theme changes and letterboxing can still affect scores. Calibrate template/threshold on representative win/loss/loading/menu screens and check false positives. This fixed detector is independent of learned policy representation drift, but it is not a universal semantic detector.

Measured here (Windows CPU,768x432 input,3 ROIs,32x32 each,100 warmups+1000 calls): initial p50=0.683ms/p95=1.293ms; cached implementation p50=0.305ms/p95=0.585ms/max=4.145ms. Same fixed `p95<1ms` criterion: initial failed, optimized passed. **0.2ms was not achieved or claimed.** This is not a worst-case scheduling bound or a guarantee for arbitrary template counts/resolutions/hardware. Both raw results are in the task evidence directory.

## Offline feedback scoring
```powershell
python -I -B scripts/auto_grade_episodes.py --dataset-root E:\datasets\game --rules-json E:\game-roi.json --backend roi --sample-stride 5
```
ROI packs carry each template's reward/outcome/window; the CLI derives matching GradeRules. Python API accepts `GradeRule(name,prompts=(),reference_patches=(),threshold=.30,reward=0,outcome=None,window_ms=0,cooldown_ms=2000)` and `grade_episode_offline`/`grade_dataset_offline` with exactly one backend. Embedding references are full CHW uint8 reference **images**, not the ROI backend's 2D gray patches. The embedding CLI pack has `rules:[...]` with prompt arrays and optional reference image filenames relative to the pack.

Sampling stride counts decoded frames, not seconds. On regular20fps data, stride20 is1Hz; irregular capture timestamps remain authoritative. Replay decodes/checks frame hashes once sequentially; stride skips judging, not video integrity checks. ROI hysteresis counts sampled frames. Repeated ROI scoring of the same verified
episode and template pixels can reuse full-precision frame scores from the
disposable `.grade-roi-scores/` cache, including frames shared by different
sampling strides. A full hit skips video decoding. A partial hit decodes the
video once and computes ROI scores only for the missing frames. Thresholds,
minimum consecutive frames, reward and cooldown are reapplied each time. Remove this cache to force
pixel scoring again. Managed staging trees do not store these files. Replay
continues to check the committed video and frame index even on a cache hit. Embedding scores are normalized cosine similarities and must be calibrated; they are not win probabilities or a proven judge. Independent rules may match simultaneously.

Matches respect per-rule cooldown and use the `auto_grade` source. The latest run replaces earlier `auto_grade` rows. If rows would be removed, the grader first saves the previous automatic rows to `feedback-auto-previous/<episode_id>.parquet`. This backup retains one previous generation per episode. The result reports additions, removals, and any backup path. Identical reruns leave both files untouched. A zero-match run clears the active automatic rows after saving its backup.

Manual feedback and legacy `posthoc` rows remain in the active sidecar. A manual episode summary takes precedence over automatic feedback in BC and RL. Other `posthoc` rows tagged `auto:*` have ambiguous ownership. The grader reports their count and BC and RL use the retained human or legacy rows without also counting the new automatic rows. Use a separate dataset or resolve the old annotations when comparing grading protocols. `write_sidecar=False` previews changes. Use a single writer per episode sidecar.

A rule with an outcome and zero window emits an `episode_summary`. Other matches use `auto:<rule-name>` and their local retroactive window. Persistent embedding matches may emit again after cooldown. ROI latching is edge-triggered.

## Optional cached EmbeddingGemma 2
Google documents EmbeddingGemma 2 as a multimodal embedder ([official overview](https://ai.google.dev/gemma/docs/embeddinggemma)). The adapter follows Transformers' chat-template input, masked mean pooling and FP32 L2 normalization ([official implementation guide](https://huggingface.co/docs/transformers/main/model_doc/embedding_gemma2)). A fingerprinted local model loads AutoProcessor/AutoModel on the first embedding miss, with `local_files_only=True`, `trust_remote_code=False` by default. Downloads are disabled in this adapter; prepare the compatible Transformers version and weights separately before offline scoring. No install, upgrade, model download or real-weight inference was performed in the tests.
```powershell
python -I -B scripts/auto_grade_episodes.py --dataset-root E:\datasets\game --rules-json E:\judge-rules.json --backend embedding_gemma2 --model-path E:\models\embeddinggemma-2 --device cuda
```

Local model runs also cache each rule's ordered prompt batch and reference
image batch in `.grade-references/`. When both reference and screen caches
hit, the processor and model stay unloaded. Reward, threshold and cooldown
changes reuse vectors while the current rules still produce the feedback.
A changed prompt or image batch refreshes its own entry. The committed
episode and local model fingerprint are checked before reuse. Remove the
derived cache directories to force recalculation.

Use `--image-batch-size 8` to group sampled frames when model inference
dominates scoring time and device memory can fit the larger batch. The default
of 1 uses less input memory and preserves singleton model calls for threshold
comparisons. Measure the effect with your model and device before increasing
the batch size. Rule cooldowns are evaluated in sampled frame order, and the
ROI backend scores each sampled frame directly.
Close the game and release the policy's GPU resources first. Process one frame at a time here; actual model+activation6GB fit and latency remain **unmeasured**. A compatible local/cached model is required; failures propagate rather than choosing another model. `close()` drops model/processor references and clears an initialized CUDA cache. Stub tests check the adapter API, local-only flags and masked pooling, not real-model semantics or quality.

## Collect → Score → Update
```powershell
python -I -B scripts/rest_loop.py --demo-synthetic --round-dir E:\runs\rest-demo --train-steps 2
```
The CLI provides a small CPU synthetic smoke route. Its scripted teacher produces two episodes; a deliberately visible white=pending/black=done test indicator supplies negative/positive grade fixtures. It exercises the real recorder, ROI grader and `MixedGameTrainer`. It does not demonstrate that a learned policy improved or that all unfinished gameplay is bad.

For a real game use `run_rest_round(policy,round_dir=...,rollout_fn=...,grade_fn=...,train_steps=8,trainer_kwargs=...)`:
1. `rollout_fn(policy,root/'episodes')` synchronously collects committed data. The policy is eval/no_grad. The callback must close its game/executor and any extra models before returning.
2. Policy gradients and streaming state reset; `.to('cpu')` clears the existing policy's accelerator caches. Score then constructs its judge **inside** the score phase. `OfflineGradePhase(rules,embedder_factory=...)` owns and closes that judge in `finally`; ROI uses a CPU detector instead.
3. After score closes, policy returns to its original device; `MixedGameTrainer(use_quality_weights=True)` runs the requested finite update count. Zero-weight anchors/future labels stay excluded by the existing quality path. Save `updated_policy.pt` (learned policy weights, not the frozen LM) and `round_summary.json` with counts, losses and quality weights.

Fresh/empty round directory required; this prevents overwriting a previous round/checkpoint. Failures record their phase and propagate. Nonfinite losses do not produce an accepted updated checkpoint. Optional base datasets: `trainer_kwargs={'base_roots':{'base':base_path},...}`. `'round'` is reserved. A caller can run further rounds explicitly with fresh directories; there is no unattended infinite loop.

The built-in phase owner enforces sequential construction and cleanup. Arbitrary user callbacks must obey the ownership contract: hidden preloaded judge/game GPU references cannot be inspected or freed by this function. Do not capture an already-loaded GPU judge in `grade_fn`. CPU tests prove callback order/close-before-update and negative filtering; actual6GB three-phase GPU peak is untested. With optional base roots, a round whose new ticks are all excluded may update only on base data; check counts before interpreting that as accepted new evidence.

This is reward-weighted behavioral cloning/self-training plumbing, not online RL or a demonstrated scientific improvement. Freeze grader rules, dataset/split, budgets and the primary metric before a Confirm comparison; keep raw failures, and close the experiment if the evidence is inconclusive. Learned-judge errors can reinforce themselves, so retain an independent held-out evaluation and manual inspection when judging actual quality gains.
