# Lumine2 teacher distillation

This prepares separate training data using an explicitly configured OpenAI-compatible teacher endpoint. No 9B weights, cloud allocation, model downloads or live OS executor are included. Tests use only Fake teachers and loopback HTTP servers; actual LumineResearch/Lumine2 inference quality is untested.

## Before using a real teacher

Check the **weight license and distillation/data-generation permissions** of the exact teacher version yourself. `--ack-teacher-license` is mandatory and records your acknowledgement; it does not verify or grant rights. `teacher_license='check-before-run'` is a reminder, not a license claim; set `--teacher-license` to your checked identifier/decision for provenance.

Serve the model on a separately provisioned sufficiently large GPU/runtime with a backend/adapter verified to support that model. vLLM/SGLang deployment support and capacity depend on the exact version, model architecture, precision, image context and KV budget: this task has not verified native backend compatibility or a VRAM minimum. Expose a tested `/v1/chat/completions` API that accepts image data URLs and emits the JSON contract below. This package does not install or launch a server.

The client accepts an HTTP(S) **base URL** (root or ending `/v1`), sends a PNG capped at 768px, the current goal and prior held channels, and requests 200ms of actions. Server responses may use `message.content` and optional `reasoning_content`. Timeouts and a 4MiB response limit apply. Redirects are refused, preventing Authorization forwarding to a different endpoint. URL credentials/query strings are refused. Prefer HTTPS for remote data. Images and goals are sent to the selected endpoint; choose it deliberately and check data permission before use.

Use `--api-key-env VARIABLE_NAME` for an already configured environment variable. The key is sent as an Authorization header and is not written to traces or summaries. Do not paste secrets into commands, URLs, dataset goals or model output.

## Commands

```powershell
# Offline recorded images -> teacher action labels, separate from originals.
python scripts/distill_lumine2.py relabel --source E:\recordings\game --output-dir E:\datasets\teacher_relabel --game-name game --teacher-url http://127.0.0.1:8000 --ack-teacher-license --teacher-license YOUR_CHECKED_LICENSE --max-episodes 2

# Correct only merged failure windows (1 second before/after by default).
python scripts/distill_lumine2.py dagger --source E:\recordings\game --output-dir E:\datasets\teacher_dagger --game-name game --teacher-url http://127.0.0.1:8000 --ack-teacher-license --pre-s 1 --post-s 1 --max-windows 10

# Explicit trusted abstract environment plugin; no built-in OS input injection.
python scripts/distill_lumine2.py bootstrap --env-factory your_package.env:make_env --output-dir E:\datasets\teacher_bootstrap --game-name game --teacher-url http://127.0.0.1:8000 --ack-teacher-license --episodes 2 --max-chunks 25 --min-return 1
```

Bootstrap plugin contract: `reset() -> uint8 RGB`, `step(ActionStep) -> (RGB, finite reward, bool done, info)`. Only import a trusted plugin: importing it is Python execution. `ActionStep.offset_ms` increases across chunks at 50ms per step. The teacher is queried every four actions (5Hz brain, 20Hz hands). No wall-clock/OS scheduling is supplied. Return threshold controls commit; meeting it does not prove terminal success. Provenance records return, threshold and termination. Query failure rejects the entire bootstrap episode. Below-threshold rollouts are not published.

For repeated `relabel` or `dagger` runs, pass `--reuse-video-from PATH` with the
prior distillation **game directory** (the directory containing `meta/episodes`).
Use a separate output. A matching RGB frame sequence and encoding recipe can
reuse that episode's checksum-verified MP4. When its verifier version, verified
frame table and ordered RGB hashes also match, distillation reuses the prior
decoded-frame hashes and quality metrics. It rebuilds metadata and labels from
this run's teacher results. Missing or invalid frame evidence triggers a
full verification decode. An unavailable or damaged MP4 is encoded again.
`video_reuse_hits` and `video_verification_hits` count published reuses.

For repeated `relabel` or `dagger` runs, pass `--frame-disk-cache PATH` and optionally
`--frame-disk-cache-mib` (default 512). Use a disposable local SQLite file
outside the source and output trees. Indexed VFR sources seek only for
consecutive missing blocks. Unindexed sources verify the source with a full
sequential decode on first use and save blocks covering the selected windows
or the full relabel range. The same database can serve both modes.
Cached blocks are checked against committed pixel hashes, including when
sourced from the training RGB cache. Teacher requests and output video
encoding use their normal paths.

To resume an offline `relabel` or `dagger` run, keep the same output directory,
response cache and pinned teacher revision. Fully successful windows with a matching
source, goals and recipe count as `completed_window_hits` after their committed files
are verified. An interrupted copy or a partially labeled window is processed again.
The existing episode or window limit still selects the same prefix of the run.

For repeated offline runs against the same teacher, pass `--response-cache PATH`
and `--teacher-revision REVISION` with the exact deployed model revision. The
local SQLite lookup uses the resized RGB pixels, prompt, and request settings
before PNG encoding. A hit revalidates the cached answer. Older full-request
entries can be reused and their new keys are written in groups of up to 16.
New teacher replies are written immediately. The cache
stores responses and request hashes. Keep it local and protect it like the
teacher inference traces.


The CLI includes response DB `bytes`, `growth_bytes`, `limit_bytes` and write
status in its JSON output. The size counts the SQLite file, excluding journals.
If the teacher server exposes a deployment ID, add `--teacher-revision-path /your-path`.
The same-origin endpoint must return `{"revision": "deployment-id"}`. The ID
joins the manual revision in both response and completed-window cache keys.
The default ceiling is 512 MiB per response database. Use `--response-cache-max-mib` to set a different limit. Starting
an uncached run needs about 9 MiB of headroom. Existing hits
remain readable at the ceiling. The run pauses before sending an uncached
request if the cache cannot reserve space for its reply. Existing responses
are not evicted. Increase the budget and resume with the same run/output and
cache paths to reuse prior replies. The preflight checks current SQLite usage;
concurrent writes or disk errors can still prevent a later cache write.

## Response contract and conversion

Return optional `<think>...</think>` plus one JSON object with `steps`, or a JSON array. A single JSON code fence is accepted; extra prose, malformed tags/JSON, nonfinite numbers and unknown step fields are rejected. `reasoning_content` takes precedence over tag text when nonempty. Thinking can be empty.

```json
{"steps":[{"dx":1,"dy":0,"keys_down":["W"]},{},{},{"keys_up":["W"]}]}
```

Exactly four 20Hz or six 30Hz source steps represent **200ms**. Each step supports integer raw-count `dx`, `dy`, integer wheel detents `wheel_y`, `keys_down`, `keys_up`, optional full keyboard snapshot `keys_held`, and optional full mouse snapshot `mouse_buttons` (`Left`, `Right`, `Middle`). Snapshots apply first, then downs, then ups. Absent snapshot fields preserve state. Channel names are the existing 63-channel codec; unambiguous Windows VK integers are accepted, including mouse button VKs in edge lists. Generic ambiguous modifier VKs are rejected; use L/R variants.

Six-step edges are assigned to four temporal bins; down/up taps within a bin become codec tap commands and are not dropped. Multiple/reversed transitions or modifier tap combinations the codec cannot represent fail explicitly. Motion/wheel totals are preserved exactly: a small discrete optimization finds nearest per-tick representatives under exact chunk-total constraints. Compensation can move part of a count/detent into a neighboring tick. This preserves totals, **not exact sub-tick timing**. Counts must be integers; motion totals outside the four-step codebook and wheel totals outside ±4, or other unrepresentable actions, fail rather than silently saturating or zeroing.

## Dataset semantics

All output is separate schema 0.4 / `game_raw_counts`, with source kinds `lumine2_distill_relabel`, `lumine2_distill_dagger`, or `lumine2_distill_bootstrap`. Different mode/config-incompatible root schemas refuse accidental mixing. Source and output roots cannot overlap. The original recordings are read-only.

Relabel queries at stride four, using only a frame available at the query time and the current user goal (live frame metadata/causal goal timeline, or explicit `--goal`). Known source held snapshots are used when available; otherwise source-start released state is an explicit assumption. Teacher state is propagated within a chunk. Offline corrections are counterfactual labels over the recorded trajectory: they do **not** prove that executing those actions would reproduce the next recorded frame. Per-query epochs prevent action targets crossing a correction boundary. Bootstrap uses actual `env.step` observations and continuous state instead.

DAgger selects negative-reward events below the threshold, `outcome='loss'`, or explicit `failure`/`failed` tags; positive-only episodes are skipped. Pre/post windows are clamped to available complete 50ms intervals and overlapping/adjacent windows merge. The future failure outcome selects training examples but its reward/coordinates are not supplied to the teacher as observation content. API `max_windows` and relabel `max_episodes` bound work. Final incomplete source intervals are omitted; the terminal context frame has a masked target.

Successful chunks are labeled; query/parse failures increment `failed_queries` (and `parse_failures` for parse errors), with failed chunk targets explicitly masked. An all-failed output window is rejected. No invalid response is converted into a supervised zero action. Default goal length remains 512 characters: longer teacher text is counted in `thinking_truncated`, its first 512 characters are stored in the goal timeline, and full text is preserved in the teacher JSONL trace. Thinking is `speaker='self'`, `source='lumine2_teacher'`; it is not a user instruction or approval.

Existing `write_episode_goals` / `read_episode_goals` retain their format; `write_goal_events` / `read_goal_events` are thin aliases of those same implementations. Existing dialogue training can read self-speaker text. `MixedGameDataset` consumes action labels; consuming thinking in a text loss requires the dialogue training path, not merely setting `use_voice_goals` (which selects user goals).

Each episode is built privately using the existing EpisodeRecorder video/finalization implementation. Thinking sidecars and `teacher/<eid>.jsonl` traces are created before the existing staging publisher copies the whole episode and publishes the marker last. A sidecar failure does not leave a partially published teacher episode. Source episode/hash, query range, teacher model/license/ack and bootstrap returns are retained in provenance. HTTP request model and configured provenance model must agree.

Live-capture ticks before the first completed frame is available are omitted, never filled with a future frame. The adjusted source start tick is recorded in provenance.

Offline outputs preserve each source episode's train/eval split. The mixed trainer filters references to its requested split before sampling; evaluation episodes are not converted into train episodes or sampled through the train lookup. Bootstrap outputs are new train trajectories.

## Training and limits

Keep teacher datasets separate from human recordings; blend explicit roots with `MixedGameDataset` and match the policy's `action_profile='game_raw_counts'`. Retain independent held-out real gameplay evaluation. Teacher imitation can reproduce teacher errors; distillation alone does not establish improved gameplay skill. Continue independently evaluated ReST/RL/real-play work where appropriate rather than labeling these synthetic pipelines a learning-quality win.

JSON summaries report committed/rejected/skipped episodes, teacher queries, failed queries/parse failures, thinking counts/truncation, and output root. Real 9B quality, hosting/backend support, network latency, 150M skill gains and actual cloud credentials are untested. No real external endpoint or model download was used for verification.
