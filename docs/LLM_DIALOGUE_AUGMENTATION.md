# Private offline dialogue augmentation

This path prepares **proposed language targets**, not new audio ground truth:
raw STT → glossary correction (code, no model) → persona rewrite of recorded broadcaster speech;
pending silence windows → grounded persona commentary. Original STT/audio/goals
remain intact. The recorded speaker defaults to `self` (one broadcaster mic).
Select `--recorded-speaker user` for instruction recordings: correction is kept
for inspection but user speech is not turned into persona reply targets. This is
not automatic diarization or improved ASR acoustic recognition.

## Private profiles

```powershell
python -m legamer.tools.augment_dialogue init
```

Creates generic editable defaults without overwriting existing files:

* `private/dialogue_profiles/personas/default.json`: `name`, `style`, `traits`, `avoid`.
* `private/dialogue_profiles/games/default.json`: `game_id`, `summary`,
  `terms` entries with `canonical`, `aliases` and optional `context_dependent`.

### Glossary correction

Correction is deterministic code, not a model call. A local CPU Gemma pilot changed
3 of 15 held-out key nouns, so the model correction stage was removed. Each whole
space-separated word (or word run, for a multi-word alias) that equals an alias
becomes its `canonical` term. Nothing else changes: a word with an attached particle
(`포션을`) or an unknown term is kept as spoken. The raw `text` is never modified;
`corrected_text` and `correction` (`reason`, `edits`) are separate row fields.
No hit keeps the raw text (`no_glossary` / `no_glossary_hit`). The row stays
pending (`glossary_ambiguous`, no persona call) when a hit alias maps to two
canonicals, is itself a canonical term, contains a built-in common, direction or
negation word, or belongs to a term marked `"context_dependent": true`. A profile
whose alias and canonical differ in digits fails to load. This is not an ASR accuracy claim.

Only generic defaults in Python/documentation belong in Git. The entire private/
directory and any dialogue_augmentation/ run directory are ignored. New individual
games/personas are explicit `--game-hints`/`--persona` paths, not inferred from an
executable name. API keys live in environment variables, never profile files.
Git ignore is separate from remote transmission consent and cannot undo an
already tracked/forced-add file. Check actual paths with `git check-ignore`.

## Preview and run

First finalize STT and [speech-fill planning](SPEECH_FILL.md), even if that plan
has zero candidates. This supplies validated source/cache/clock provenance.

```powershell
python -m legamer.tools.augment_dialogue plan --dataset-root E:\datasets\game
```

Preview reads evidence and prints counts/payload categories. It performs no model
inference, downloads, API calls or audio/video rewrite. Actual `run` requires an
explicit endpoint/model, request cap and terms reference. Example **local image-
capable model server already running**, not a server/model installation command:

```powershell
python -m legamer.tools.augment_dialogue run --dataset-root E:\datasets\game --run-dir E:\runs\dialogue_augmentation\run1 --provider local --base-url http://127.0.0.1:1234/v1 --model YOUR_LOCAL_VISION_MODEL --images --max-requests 50 --max-tokens 512 --terms-ref YOUR_EXACT_MODEL_LICENSE
```

Plain text-only DeepSeek with a separately selected local vision model:

```powershell
python -m legamer.tools.augment_dialogue run --dataset-root E:\datasets\game --run-dir E:\runs\dialogue_augmentation\run2 --provider deepseek --base-url https://api.deepseek.com --model YOUR_API_MODEL --allow-remote --vision-url http://127.0.0.1:1234/v1 --vision-model YOUR_LOCAL_VISION_MODEL --max-requests 50 --max-tokens 512 --terms-ref https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html
```

`DEEPSEEK_API_KEY` is read automatically only for the verified DeepSeek provider
host. Other endpoints get no implicit key; explicit environment names use
`--api-key-env`/`--vision-api-key-env`. `--provider compatible` selects
another explicit OpenAI-compatible server. HTTPS plus `--allow-remote` is required
for non-loopback endpoints. It sends selected transcript/context, hints and persona
to that provider; image-capable remote mode also sends recorded screen pixels.
With a local scene teacher and remote text model, pixels stay local but its scene
summary and recent inputs/dialogue are sent. Nothing silently falls back to cloud.

The attempt cap counts successful/uncertain requests across the whole run, including
scene summaries. `max-tokens` bounds each completion; input/image tokens and fees
depend on the chosen service. It is not an exact currency cap. Prompt/response
evidence is private run storage; console logs contain counts/status only.

## Causal screen/action/dialogue context

At the start of each silence candidate, retrieve up to two recorded frames from
the preceding2s, latest at most1s old, and up to128 raw input events from those2s.
Both capture and availability clocks must be<=decision time. Frames are packed
chronologically into a bounded PNG. Raw text-key contents are omitted. Event
truncation is explicit. At most8 previously completed utterances from the same
session and split supply dialogue context. A game glossary never proves an event
is happening now; evaluation outcomes/oracle states are never prompt fields.

An image-capable main model can use the PNG directly. A text-only main model needs
a separate image-capable scene teacher first. Without suitable frames/teacher,
the fill remains pending. No future frame/action/dialogue is used. Source assets
are checked by existing replay provenance. Current decode is sequential per needed
episode window; offline throughput has not been optimized or benchmarked here.

## Review, export and train

Private `run.json` preserves raw/corrected/persona text, source/profile/prompt
hashes, exact request records and pending/proposed decisions. Parse errors,
abstention, changed numeric literals and dropped canonical game terms block
automatic proposal acceptance. Meaning/action intent checks beyond these simple
guards need human review: valid JSON is not proof of faithful or natural language.
The6 characters/s limit is a rough text-fit estimate, not measured TTS duration.

Select approved proposal IDs in a private JSON list, or explicitly approve all
after reviewing the private run:

```powershell
python -m legamer.tools.augment_dialogue export --dataset-root E:\datasets\game --run-dir E:\runs\dialogue_augmentation\run1 --approved-ids E:\private\approved.json
```

`--approve-all` is an explicit alternative. Exports are separate `targets.json`,
with source/run provenance; conflicting existing exports are not overwritten.
Use `scripts/train_joint_dialogue.py --dialogue-targets PATH_TO_targets.json`
alongside its ordinary dataset/checkpoint flags. JointDialogueTrainer loads only
reviewed reply targets for its selected split and preserves user instructions
and uncovered original reply spans. Pending candidates without accepted dialogue
keep their existing speech-loss masks. This consumer is the existing legacy joint
dialogue trainer; it does not create unified-Haru/Platon text training or audio/TTS.

Each attempt is journaled **before** sending. Timeout/crash/network uncertainty
does not auto-retry, including after restart. Inspect the private evidence and
provider history before manual recovery; never delete an unresolved entry merely
to force another paid call. Successful requests are cached; raising the explicit
request cap can resume a budget-limited run without recharging completed requests.
This does not claim exactly-once execution at a remote service.

## Model terms and evidence limits

DeepSeek Open Platform [4.2(3)](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html)
expressly permits training other models/distillation subject to its other terms.
For Gemma, select the exact checkpoint/host: [older Gemma Terms](https://gemma.ai/resources/terms/)
include some synthetic-output distillation in Model Derivatives, while current
official docs direct Gemma4 to [Apache2](https://gemma.ai/resources/apache-2/).
Third-party API hosting terms may differ from checkpoint terms. Record reviewed
terms with each run; no blanket family-level license approval is inferred.

This implementation is tested with fake responses and synthetic CPU media, not
real Gemma/DeepSeek quality, cost, Korean fluency or2060 VRAM. No paid requests,
private remote payloads, model downloads, GPU allocation or training are part of
its acceptance checks. A later small fixed real-sample pilot should measure
faithfulness, persona fit, grounding and estimated duration before mass export.
