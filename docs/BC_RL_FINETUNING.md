# BC-initialized policy fine-tuning

This offline fine-tuner starts from a BC-trained keyboard/mouse policy, uses signed reward advantages and anchors updates to the BC reference. It retains the own HiT encoder recorded in the checkpoint.

## Default offline route: AWR
```powershell
python -I -B scripts/rl_finetune_bc.py --mode awr --data-root E:\datasets\game --lm-checkpoint E:\frozen-lm.pt --bc-checkpoint E:\bc-policy.pt --out-dir E:\runs\rl-01 --steps 8 --kl-coef .1 --max-kl .1
```
The frozen LM is loaded read-only. The BC input and RL output use the same legamer-policy-v2 envelope, which stores learned weights, architecture, motion profile and training capabilities. Use a fresh output directory.

`finetune_bc_policy_rl(policy,data_root,out_dir=...,mode='awr',steps=8,...)` reads supervised train-split PC ticks and optional feedback sidecars. Quality filtering is deliberately **OFF** here: negative-advantage actions must remain available to AWR downweighting/PPO's signed objective. `--use-voice-goals` resolves the existing goal timeline before condition formatting. Condition dropout is fixed0 for consistent old/reference/current scores. Each sampled window resets recurrent memory, following the existing stateless BC training convention; this is not persistent-memory trajectory optimization.

Feedback windows are inclusive like Step9F. `episode_summary` with window0 applies its reward to the whole episode; win/loss supplies +1/-1 only when explicit reward is0, avoiding double counting a supplied reward. Cumulative score is not auto-converted. Returns use reverse discounted sums (gamma default.95), subtract the episode's mean return as baseline, optionally divide by std>=1e-6, then clip advantages to±5. Empty feedback gives exact finite zeros. A single-tick centered advantage is0. Terminal padding cannot contribute future returns. Freeze reward definitions and discount settings for a comparison; whole-episode reward repeated per tick is a chosen credit-assignment convention, not a learned value estimate.

AWR uses `clip(exp(advantage/beta),min_weight=.05,max_weight=3) * weighted_BC_action_loss`. Negative advantage downweights rather than removes the action. `beta` controls contrast. Reconstruction (default.05) preserves the existing ownHiT training-only U-Net loss and is added separately. No critic/value model is constructed. Without reward differences AWR reduces to BC plus proximity/reconstruction; it is not evidence of RL improvement.

## Actor score and ppo_clip limits
The Action actor scores the first executable slot using the target motion anchor, a fixed unit Gaussian over the cell-normalized continuous residual, the wheel category and the observed, deployment-supported keyboard/mouse categories. Foreign releases are excluded. Haru includes the no-text gate when available. Text injection and pen labels are outside the offline RL actor contract.

The score is evaluated before action projection. It defines an offline PPO-style surrogate and a sample proximity measure to the BC reference.

`--mode ppo_clip` freezes `old_logp` for the selected finite iteration's unique windows **before any update**. The clipped surrogate uses `ratio=exp(clamp(new_logp-old_logp,-10,10))` and `-min(ratio*A,clip(ratio,1-eps,1+eps)*A)`. Old scores are not recomputed after each optimizer step. Offline demonstrations/teacher rollouts are not necessarily on-policy samples; this mode is an **experimental offline clipped actor-score surrogate**, not a claim of on-policy PPO guarantees. AWR is the default for offline data. Actual on-policy exploration and matching sampled executable action probabilities remain future work.

## CPU reference, one LM

Use `--score-cache PATH` for repeated offline sweeps with a stock CPU policy.
It reuses pre-update actor scores and scores from an explicit
`reference_snapshot=` when the policy weights, score implementation, CPU
settings, and sample match. A warm hit can skip RGB decoding when verified
video and frame-index hashes, decoder settings, and the sample's non-pixel
fields match. That entry is created from a verified RGB sample. If the source
cannot be identified, scores can still be reused by hashing the decoded input.
The cache holds finite scores only. Every update still reads RGB and computes
the current actor, gradients, rewards, and KL stop checks. Use a disposable local SQLite file outside the run directories. A
first run hashes inputs and writes scores, so leave it off for one-off jobs.
The same database also keeps per-episode discounted, normalized advantages.
Runs with the same verified decision timestamps through the terminal tick,
feedback, and `gamma` can reuse the array across sampling seeds. Each update
uses its own sampled ticks. The summary reports `score_cache_hits` for frozen
actor and reference scores.
`BCReferenceSnapshot` copies only `policy.learned_state_dict()` excluding `lm.*`, with **CPU clones** (not aliasing `.cpu()` tensors). It does not deepcopy the model, create a second LM, or keep a reference policy on GPU. At reference evaluation it saves the current learned tensors on CPU, swaps in the BC tensors under no_grad, and unconditionally restores current tensors/training mode in `finally`; memory resets at each boundary. Use it only with exclusive policy ownership and no live autograd graph. Frozen scores are precomputed before update graphs exist. Pass `reference_snapshot=` to retain an original BC anchor across fine-tuning calls. By default the trainer reuses pre-update policy scores as the BC anchor and reports `reference_cpu_bytes=0`.

Both objectives add `kl_coef * .5*(new_logp-reference_logp)^2`. This is **squared sample log-score proximity**, not analytical full-support KL. `max_kl` is in that proxy's units and depends on active head support. A pre-step sample proxy over the bound stops before its update; after an update the running mean of post-update proxies can stop all remaining steps. The triggering update is **not rolled back**, so this is an early-stop guard rather than a strict trust-region guarantee. Summary records the original overshoot, `kl_early_stopped`, attempted completed steps and `updates_applied` (CUDA overflow skips distinguished).

LM is frozen/eval throughout; trainable gradients are clipped, nonfinite losses/gradients/learned parameters are rejected, and failed runs have a failed summary without an accepted `rl_policy.pt`. Output checkpoint contains learned weights only. Inference acceleration is temporarily OFF while pairing gradient/reference scores and its prior selection is restored afterward. GPU autocast uses the existing FP16/scaler path without casting the frozen LM wholesale. **No real6GB GPU peak was measured here.** Avoiding LM duplication is verified structurally/with tiny CPU models, not a memory-fit guarantee for every resolution/configuration.

## Sequential round / CPU smoke
```powershell
python -I -B scripts/rl_finetune_bc.py --demo-synthetic --mode ppo_clip --out-dir E:\runs\rl-demo --steps 2
```
The demo creates a small own-HiT policy, warms it up with one BC update, then reuses it for collect, score and RL update. Scripted inputs and a visible indicator exercise the pipeline.

`run_rl_finetune_round(policy,round_dir=...,rollout_fn=...,grade_fn=...,mode=...,steps=...)` reuses Step9H's ownership discipline: synchronous eval/no_grad collection; gradients/state reset and policy CPU offload; score constructs/closes its judge; policy returns to original device; RL update writes learned `rl_policy.pt` and atomic `rl_summary.json` under `update/`, with the root summary including collection/scoring counts. `OfflineGradePhase` owns built-in judge lifecycle. Opaque callbacks must close their game/executor and not capture preloaded GPU judges; hidden external references cannot be audited by this function. No unattended game/OS control loop is added.

CPU tests cover reference alias/exception restoration, advantage math, both real-policy updates, frozen bit-exact LM, early stopping, nonfinite failure, phase ownership and the actual demo CLI. They do not validate real-game reward quality, preservation of human-like control, true on-policy improvement or large-model VRAM. Anchor proximity alone cannot guarantee no forgetting. Use a fixed held-out control/goal evaluation and Pilot→Confirm→Close before claiming a gain.
