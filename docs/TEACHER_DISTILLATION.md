# Specialist RL to PC demonstrations

The specialist has its own discrete actor/critic and our `hit_learned` vision encoder. It constructs no central language model. The universal `HNetBCPolicy` retains its ordinary PC action heads.

## Add a game
1. Define a `TeacherActionSpace` with contiguous IDs, unique names and serializable metadata. Set `metadata['profile']` to the existing PC coordinate profile used by the environment.
2. Implement one `TeacherAdapter.translate(action_id, observation, start_ms, rng)`. Return canonical `RawEvent` sequences. Use `smooth_move_events`, `click_at_events` and `key_tap_events`; do not teleport the cursor. Relative movement requires a visible, valid cursor position.
3. Supply a rendered environment with `reset(seed=...)`, `observe()` and `apply_events(Event tuple)`. Wrap it in `TeacherGameEnv` for specialist RL. The observation is uint8 CHW RGB plus public cursor/goal metadata. Optional effect `reward`/`task_done` fields serve evaluation, never actor inputs. Initial inputs must be released. Keep goal and frame geometry stable for the episode.
4. Train/load the specialist, then call `rollout_teacher_to_dataset`. RL and recording execute the same translated micro-events. The recorder commits only after the actual return meets `min_return`. Rejected/error rollouts discard their own staging. Accepted episodes use source `teacher_adapter`, labeler `teacher-adapter-v1`, and the existing video/raw/signals/replay format.
5. Pass the dataset root to the existing `LeGamerWindowDataset` / `MixedGameTrainer` flow (`scripts/train_step9c_multigame.py`). This is PC-label distillation, not a specialist head attached to the universal policy.

## Commands (from the repository)
```powershell
python -I -B scripts/teacher_distill.py train-specialist --episodes 20 --max-actions 8 --dim 1024 --vision-checkpoint E:\path\vision.pt --output E:\runs\specialist.pt --device cuda
python -I -B scripts/teacher_distill.py rollout --teacher specialist --specialist-checkpoint E:\runs\specialist.pt --episodes 4 --min-return 1 --output E:\runs\teacher-data
python -I -B scripts/teacher_distill.py rollout --teacher scripted --episodes 2 --min-return 1 --output E:\runs\scripted-data
```
The checkpoint dimension must match the portable vision checkpoint (our current 3L eye uses 1024). Without a vision checkpoint, the CLI initializes our own encoder; frozen random features are only a plumbing smoke test. Use `--unfreeze-vision` to train that encoder. Specialist saves reject unrelated checkpoint formats, and loads validate the full action semantics.

For repeated CPU specialist exports, add `--decision-cache E:\runs\specialist-actions.sqlite`
to the rollout command. The local database has a 16 MiB page limit and holds action
IDs keyed by exact RGB, model state, and CPU runtime. Cache misses run the specialist.
The virtual game, current return gate, and output validation run on every export.
The JSON summary includes `decision_cache_hits` and `teacher_forwards` when enabled.

## Limits and interpretation
- Screen-observable decisions only: the reference adapter detects visible colored regions; the scripted teacher reads public goal text. Neither reads oracle target IDs to choose an action. The built-in RGB-only specialist task fixes a goal color per model (`--goal-color red` by default); it does not demonstrate variable text-goal understanding.
- PPO discounts per high-level decision, not per elapsed PC tick; macros can take different real times. Terminal states stop bootstrapping; time-budget truncation uses the next value. Training is bounded by episodes, actions, epochs and minibatches.
- `min_return=None` in the API accepts all valid bounded rollouts, including unsuccessful ones. The CLI defaults to 1 for the reference success reward. Choose the gate from the game's reward definition before collection. A finite update or valid dataset proves wiring, not learned skill or universal-policy improvement.
- This route executes virtual environment events. Native OS input is a separate opt-in runtime. No OS input injection occurs here.
