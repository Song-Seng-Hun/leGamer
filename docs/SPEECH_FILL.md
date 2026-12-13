# Sparse speech-fill candidates

Training with a speech-fill plan revalidates its episode and microphone evidence
at startup. After adding or replacing recordings, rerun offline STT on those
episodes and rebuild the plan before training against it.

Offline planning marks opportunities for later broadcast commentary inside long,
confirmed microphone silence. It adds no text, audio, TTS or inference scheduler.
A pending opportunity is not a real utterance or a requirement to speak.

## Run after STT

Use a finalized recording dataset with current confirmed Silero STT caches and
microphone clock sidecars. Context-connected STT cohorts must be complete.

```powershell
python -m legamer.tools.plan_speech_fill --dataset-root E:\datasets\games\example --seed 7 --dry-run
python -m legamer.tools.plan_speech_fill --dataset-root E:\datasets\games\example --seed 7
```

Defaults: at least 20 seconds of observed silence; random 3–6 second slack at
both ends; 2–5 second candidate windows separated by 8–15 second rests; total
candidate time at most 25% of observed silence. The planner selects the smallest
feasible number of windows. If these bounds cannot fit, it emits no candidates.
The same inputs, policy and seed reproduce identical windows without touching
the training RNG. These are dataset-augmentation settings, not measured optimal
broadcast pacing.

VAD speech, uncertain VAD spans, all actual STT input windows (even empty or
rejected transcripts), and existing assistant/self reply labels are excluded.
Text absence alone never establishes silence. Missing recording time is excluded.
Adjacent files in one session may join across at most 100ms of missing coverage;
only recorded pieces receive flags. A speech/review interval always splits a gap.
Windows may cross file boundaries but never session epochs.

## Sidecar and reproducibility

One atomic `speech_fill/plan.json` stores `speech-fill-v1`, policy, seed, session
epochs, source inventory and SHA256 pins, plus candidate rows. Each row contains:

* `candidate_id`, `session_epoch`, `kind="speech_fill_candidate"`,
  `status="pending"`, `speaker="self"`;
* logical half-open nanosecond `start_ns`/`end_ns` and parent silence bounds;
* `pieces`: episode ID and half-open bounds intersected with recorded coverage.

Use pieces for lookup; the logical envelope may contain a tiny unrecorded hole.
No empty rows are inserted into `goals/*.parquet`, whose text must be nonempty.
Original recording, STT and goals files are read-only. Dry-run writes nothing.
An identical rerun reuses the existing bytes. Changed sources/policy/seed require
an explicit `--overwrite`; planning fails if cached STT evidence is stale or
incomplete. Rebuild STT first if necessary. Do not repeatedly replan each epoch
to accumulate candidates or increase the approved time budget.

## Training consumption

`MixedGameTrainer` validates an optional plan once at startup and annotates sampled
ticks with `speech_fill_pending`. This is loss metadata only: future silence
boundaries and candidate flags are not fed into policy observations. A stale plan
raises an error until it is rebuilt; no sidecar preserves the prior path.

For pending ticks without genuine reply targets, `JointDialogueTrainer` omits the
SpeakGate BCE and text supervision. The unified Haru loss also omits talk loss
when targets contain only ignored/BOS/MASK IDs. Genuine byte/control targets still
train normally; action supervision continues. These masks cover the existing
legacy-dialogue and unified-Haru text-loss routes. Platon currently has action
loss only; this feature does not create a Platon text-training route.

Later accepted commentary should be written as real assistant/self goal labels,
then the plan rebuilt so those labels replace pending opportunities. Automatic
filling and selecting a useful utterance from gameplay remain separate work.
At runtime, speaking cadence/cooldown still belongs to the caller. The flags alone
do not train natural commentary or guarantee that the deployed model avoids long
silence.
