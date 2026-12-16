# Joint gameplay and dialogue

Step 10A trains action trajectories and assistant byte responses on one frozen
native H-nets LM. It does not run desktop input or load an external vision model.
The existing `hit_learned` vision remains the gameplay encoder.

## Data

`goals/<episode>.parquet` accepts `speaker=user|assistant|self`; old files without
the column read as `user`. Spans are half-open and must not overlap within one
speaker. Different speakers may overlap. User spans condition gameplay; assistant
and self spans are reply targets, never user instructions. Assistant takes priority
over self if both are active. A span supplies a target for each sampled tick in it;
keep utterance spans short when training event-like speech. Self text currently
uses the assistant output channel; there is no separate private-thought output.
This format does not automatically diarize Whisper transcripts.

General chat is UTF-8 JSONL, one conversation per line:

```json
{"id":"greeting","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"}]}
```

Role prefixes are context only; only assistant content and its `\n[END]\n`
delimiter receive shifted next-byte CE targets. IDs 256/257 retain the native
BOS/MASK meanings and are never invented EOS targets. `max_bytes` takes a valid
UTF-8 source prefix of at most L+1 bytes for L input/target positions. If no
assistant byte fits, loading fails explicitly: shorten context or raise the budget.
Delimiter-looking text is not escaped; avoid literal `\n[END]\n` in targets.

## Adaptation and losses

`attach_dialogue_lora(policy)` wraps only native `lm_head` by default (rank 4,
alpha 8). This is a deliberate small target, not center-wide LoRA. Frozen base
Linear weight/bias stay bitwise unchanged; zero B preserves step-0 output. The
wrapper retains native `.weight`, `.bias`, `.in_features`, `.out_features` APIs.
`freeze_lm_base_keep_lora` must follow a trainer's blanket LM freeze.

`JointDialogueTrainer` reuses the ordinary game sampler and action/reconstruction
losses. With ratio 0 and no assistant/self timeline or loaded LoRA, it delegates
directly to `MixedGameTrainer` without creating a gate or drawing extra RNG.
An active dialogue trainer enables user timelines before normal condition dropout.
Game updates add BCE SpeakGate loss and, for a reply span, assistant-only text CE.
Chat updates reset the native session, use no vision/action forward, and optimize
only text loss. `dialogue_ratio` samples the update type; it is not a token-count
ratio. `text_weight` and `speak_weight` weight the objectives. Conversation replay
provides a rehearsal mechanism; retention still needs a separate held-out chat test.

Text loss and replies use `session.consume_text`, so gameplay can precede text in
the same center context. Text is split at the native single-event budget; no hidden
second LM is created. The session resets between independent training samples.
Thus v0.1 jointly learns tick-conditioned speech and actions, not full multi-turn
conversation memory across training samples.

`predict_with_dialogue` returns `(action_step, reply_text, speak_prob)`. It consumes
one gameplay forward, then speaks only above threshold or when explicitly forced.
Use eval mode for inference and reset memory at episode/discontinuity boundaries.
Replies stop at the text delimiter or byte budget; temperature 0 is greedy. Invalid
UTF-8 uses replacement decoding and the returned UTF-8 is also budget-bounded.
This is not a dialogue scheduler: callers decide cadence, cooldown and UI display.

## Checkpoints and CLI

`--dialogue-targets` optionally selects a reviewed `targets.json` from
[offline LLM augmentation](LLM_DIALOGUE_AUGMENTATION.md). It replaces only covered
self/assistant reply spans, keeps original user instructions, and validates source
provenance before training. Omit it for the existing original-label path.

Joint checkpoints contain `learned`, `speak_gate`, `lora` and adapter config only;
the 150M `lm.*` base is excluded. `load_joint_checkpoint` loads onto the same native
LM and compatible policy architecture. It restores learned parameters, not optimizer
or dataset position; continuation starts a new AdamW state. Failed/nonfinite active
updates cannot write a new checkpoint. Game-only mode keeps the existing BC format.

CPU wiring demo (synthetic pixels and a tiny random LM, not a language benchmark):

```powershell
$env:LEGAMER_HNETS_SOURCE='E:\dev\H-nets'
$env:CUDA_VISIBLE_DEVICES=''
python -I -B scripts/train_joint_dialogue.py --demo-synthetic --steps 4 --out-dir E:\dev\ml_proj\runs\dialogue_demo
```

Chat JSONL files of at least 256 KiB reuse compiled UTF-8 samples and packed
assistant masks from `.dialogue-cache` beside the corpus. The cache is keyed by
the original file contents, encoder and byte budget, and is replaced when the
budget changes. It contains private training text. Keep it with the corpus
and remove it independently if space is needed.

Explicit real-data route (set H-nets source and FFmpeg as for ordinary BC):

```powershell
python -I -B scripts/train_joint_dialogue.py --data-root E:\datasets\games --checkpoint E:\models\base.pt --policy-checkpoint E:\models\bc.pt --dialogue-jsonl E:\datasets\chat.jsonl --dialogue-ratio 0.25 --lora-rank 4 --text-weight 1 --steps 200 --out-dir E:\runs\joint
```

`--joint-checkpoint` replaces `--policy-checkpoint` to load previous adapters.
Choose the same rank when continuing. Importing dataset/dialogue, voice_goals,
dialogue_lora or dialogue_trainer does not import torch/PyQt. Neural construction
and execution import torch explicitly. Dialogue options are for labeled speech/chat
training; ordinary BC users should keep ratio 0 and omit reply timelines.

## Evidence limits

Optional [speech-fill candidates](SPEECH_FILL.md) annotate long confirmed silence.
Pending empty candidates omit SpeakGate/text supervision while retaining action
loss; actual replies retain their labels. They do not generate dialogue or alter
inference cadence.

CPU tests check actual native streaming, gradient updates, byte masks, checkpoint
reload, default-game parity and bounded generation. They do not establish Korean
fluency, game/chat retention gains, or 150M GPU peak VRAM. No GPU run, checkpoint
rewrite or H-nets source change is part of this task. Long streaming autograd keeps
history within a sample; profile the intended sequence budget before 6GB training.
