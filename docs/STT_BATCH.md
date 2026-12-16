# Local microphone STT batch

If an episode has both WAV and FLAC microphone copies at their canonical paths,
batch planning stops. Choose the authoritative file and move the other copy to
a separate backup filename before retrying. Keep its original bytes if needed.

After finalized confirmed-STT caches, optional [speech-fill planning](SPEECH_FILL.md)
marks sparse pending commentary windows in long silence. It preserves source
audio/STT and excludes uncertain speech; empty candidates never become speech or
silence training targets.

For later factual correction, rewriting recorded broadcaster speech to a persona,
and screen/action/dialogue-grounded silence commentary, see the explicit offline
[LLM dialogue augmentation](LLM_DIALOGUE_AUGMENTATION.md) pipeline. Its proposals
are separate from audio-ground-truth STT.

Run after recording has finalized. Inputs are committed episode metadata and
`audio/<episode>.flac` (preferred) or legacy `audio/<episode>.wav`. New microphone clips are lossless mono16kHz PCM16 FLAC. `game_audio/` is never enumerated or
mixed. Context is assembled in bounded windows, with one VAD and one transcriber per batch; resources
are released. VAD runs on CPU; STT `--device` selects auto/cuda/cpu.

```powershell
pip install -e ".[stt]"
python -m legamer.tools.stt_batch --dataset-root E:\recordings\game --dry-run
python -m legamer.tools.stt_batch --dataset-root E:\recordings\game --episode e1 --device cpu
python -m legamer.tools.stt_batch --dataset-root E:\recordings\game --write-goals
```

Import and dry-run load no audio/ML models, download nothing and allocate no
GPU. This CLI has no remote STT/API endpoint. It requires pre-provisioned local
weights; missing weights/dependencies produce an error, with no silent backend
fallback. The old `scripts/align_voice_goals.py` remains the separate importer
for already-timed JSON or explicitly selected LAN transcripts; it is not called
by this local pipeline.

## Models and caches

Default cache is `E:\AI-Assets\stt_models`; override with `--cache-dir`.
The batch temporarily routes HF/Torch/ModelScope/XDG caches under this directory
and restores environment variables on exit. Do not run concurrent batches or
other environment-mutating model loaders in the same Python process. Silero's
packaged JIT weight is a dependency asset, not a downloaded runtime cache.

Default backend/model: `faster-whisper` / `large-v3-turbo`, language `ko`.
Provision a complete CTranslate2 model snapshot separately into an E: folder,
then use `--model E:\AI-Assets\stt_models\my-whisper`. Required files include
model.bin,config.json,tokenizer.json. A cached model alias resolves only inside
`<cache-dir>/faster-whisper`, with `local_files_only=True`; a missing tokenizer
fails before Whisper's tokenizer fallback can fetch files. This tool itself
never provisions/downloads model weights.

On Windows without symlink privileges, provision an explicit local directory
instead of the Hugging Face cache-snapshot layout (which can fail with WinError1314):

```powershell
python -c "from faster_whisper.utils import download_model; download_model('large-v3-turbo', output_dir=r'E:\AI-Assets\stt_models\large-v3-turbo')"
python -m legamer.tools.stt_batch --dataset-root E:\recordings\game --model E:\AI-Assets\stt_models\large-v3-turbo --device cpu
```

Provisioning is a separate online operation; batch inference remains offline.
For the built-in faster-whisper backend, execution preloads `ctranslate2` before
the first Arrow metadata/goal read. In this Windows environment, Arrow-first DLL
loading crashed Whisper construction with STATUS_ACCESS_VIOLATION(0xC0000005).
Run this CLI in a fresh process; preloading cannot repair Arrow already loaded
by an embedding application. Custom `stt_factory` callers own their native load
order. SenseVoice, module import and dry-run do not preload CTranslate2.
Dry-run checks episode-ID/path safety and marker existence, but does not read
Parquet contents or validate finalized metadata/goal provenance; execution does.
Existing manifest reuse may preload the CTranslate2 native library, but does not
instantiate a speech model.

SenseVoice is optional:

```powershell
pip install -e ".[stt-sensevoice]"
python -m legamer.tools.stt_batch --dataset-root E:\recordings\game --stt-backend sensevoice --model E:\AI-Assets\stt_models\sensevoice\iic--SenseVoiceSmall --device cpu
```

Default SenseVoice model identifier is `iic/SenseVoiceSmall`, resolved to the
folder shown above. A complete official snapshot includes config.yaml,configuration.json,
model.pt,am.mvn and chn_jpn_yue_eng_ko_spectok.bpe.model; it has no tokens.json.
FunASR uses its installed built-in
implementation (`trust_remote_code=False`), no remote code, update checks,
secondary VAD or punctuation model. Optional model code/assets require their
own licenses; this change bundles none. Real model/version interoperability and
speech accuracy require a separately provisioned smoke test; CPU tests use fakes.

`--language auto` or a lowercase2/3-letter code selects language. SenseVoice's
supported languages are model-specific (zh,yue,en,ja,ko); selecting a valid ISO
code does not make a backend support that language.

With faster-whisper, --language ko-en-ja enables the offline Japanese switch
pass. When the cache contains whisper-tiny-live, multilingual Whisper tiny
runs the short language probes on CPU. The selected --model still performs
all decoding, including Japanese re-decodes. The default decoder is
large-v3-turbo. A cache without the tiny folder uses the decoder model for its
probes. The mode never downloads the detector. Existing mixed-language caches
from a different detector recipe require --overwrite to reprocess.

## Speech and timestamps

Default Silero settings: threshold0.38,min_speech180ms,min_silence700ms,pad275ms.
CLI bounds: threshold in(0,1), integer speech/silence1..30000ms,pad0..5000ms.
`--vad-backend energy` is an explicit lightweight fallback. Its20ms-frame RMS
score maps[-60,0]dBFS to[0,1];0.38 means about-37.2dBFS, not a learned speech
probability. Noise and quiet speech need operator validation. Sub-frame boundaries
are quantized to20ms. VAD spans clamp to audio bounds and overlapping pads merge.
Only those samples reach STT. Long spans split into sequential windows of at most
30s. No transcription is attempted on zero-valued/empty audio clips or an empty VAD result.

`audio/<episode>.stt.json` is a temp+fsync+replace atomic sidecar:
schema_version,episode_id,audio_relpath,audio_sha256,duration_ms,sample_rate,
vad_backend,vad_config,stt_backend,model_name,language,status,speech_spans,segments.
Speech spans use integer milliseconds; segments use full-clip-relative seconds
after adding the actual sample offset. Out-of-clip model timestamps clamp to the
clip; nonfinite/invalid outputs reject. SenseVoice reports the whole input window
as a coarse span and retains its language/emotion/event tokens in tags, not word
timings. Whisper confidence is exp(avg_logprob), an uncalibrated score; SenseVoice
confidence is null. Silent output has status=silent with both lists empty.

## Existing files and goals

Default `--skip-existing` verifies the requested model, backend, language and VAD
settings against the existing manifest without loading the inference model.
For built-in backends, voiced results also require matching local model files.
Use `--overwrite` to regenerate an older voiced manifest without a model
digest or to use a different model or recipe. Audio hash or manifest errors
also require explicit regeneration. Standalone WAV/FLAC reruns can reuse the initial SHA-256 from the
local audio hash database. Before publishing a new manifest, STT still hashes the
source directly. Dry-run lists selected paths without validating audio contents or writing.

When using `--overwrite` with another Silero threshold, silence duration,
or speech padding, offline STT can reuse the verified microphone's 512-sample
frame scores. This also works for indexed PCM16 FLAC microphone clips. The
current VAD settings still produce the spans and review intervals. Reuse
requires a Silero installation with a probability-to-timestamp reducer.
The local model cache keeps the scores in `vad-frame-scores-v1.sqlite3`
at about 0.9 MB per audio hour, independent of the transcript. Verified speech
and review spans at unchanged VAD settings share that database. Older span
JSON entries are reused on demand and left in place.

For repeated local faster-whisper postprocessing, add `--raw-whisper-cache PATH`
to `--overwrite`. PATH holds private raw speech text and word timestamps. Keep
it outside the repository and shared folders. Matching PCM, model content, decoder
options and runtime reuse the raw rows. Japanese patching, timestamp checks and
screening still run. Use `--overwrite` without this option to force fresh model
inference. With explicit `--device cpu`, a matching cache can also skip Whisper
model loading. The first run records the effective CPU runtime after loading
the actual weights. A missing runtime record or transcript triggers loading
only the model needed for that part. The cache can be deleted independently
of transcripts and goals.

For SenseVoice, use `--stt-backend sensevoice --device cpu --overwrite
--raw-sensevoice-cache PATH`. Repeated runs reuse rows when the PCM, local
model files, language, decoder options, and CPU runtime match. A full hit
skips the FunASR model import and load. VAD and transcript screening still run.
Keep the cache outside the repository and shared folders because it contains
private speech text. Omit the cache option to force fresh inference.

With explicit CPU mode, cached Silero spans and a prior verified source-range
receipt can also avoid decoding native PCM16 microphone recordings when
reprocessing a single file. Original source hashes and transcript screening
still run. A missing receipt or raw transcript falls back to PCM lookup with
the current decoder. The private `raw-decoding-v1.sqlite3` cache reads the
source range and its transcript in one lookup and checks both checksums.
Existing JSON entries are reused on demand and left in place.
For ordinary Whisper session-context windows, the same cache can also skip
assembling PCM when every input source is native WAV, FLAC or an indexed
microphone range and its decoded span and placement match a verified window.
The current word timings are routed into each episode again. Mixed Japanese
patching and sources that require FFmpeg still use the assembled PCM path.

Repeated `--episode` selects episodes; omission selects committed episodes with
mic FLAC/WAV files. Each episode is processed once, preferring FLAC when both exist. Legacy WAV keeps its strict16kHz mono PCM16 validation; FLAC decodes through headless FFmpeg to16kHz mono float32. Invalid commit markers and decoder errors fail closed.

`--write-goals --hold-ms 15000 --merge-gap-ms 1500` writes a goal sidecar
with `available_ns` based on complete speech. `--recognition-delay-ms` adds an
estimated live STT delay. A pre-existing goal file is skipped unless
`--overwrite` requests replacing generated voice_whisper timelines. Any existing
manual_timeline,voice_live,lumine2_teacher or mixed-source timeline is preserved
even with --overwrite (reported as skipped_protected). This flag retranscribes
STT manifests; it never authorizes replacing other goal sources.
Do not run simultaneous writers to these sidecars/goals. Manifest and goal files
are independently atomic, not a two-file transaction: a failed goal write leaves
the valid manifest available for retry without a second transcription.

The committed metadata's meta_json.start_ns is required. If the recorded mic
clock `audio/<episode>.json` exists, its actual audio_start_ns overrides the video
origin after validating format/video_start_ns. This preserves a late mic start.
If the clock sidecar is absent, goal generation refuses before loading models.
Only `--assume-video-clock` explicitly selects episode start as a fallback. This
does not repair an existing invalid/mismatched clock sidecar. Transcript-only
generation remains available without a clock sidecar.
The existing aligner emits offline goals at utterance start, holds/clips them at
the next utterance, and limits goal text to512characters; it does not establish
streaming ASR availability. Oversized utterances reject rather than truncate.
SenseVoice goals retain the existing `voice_whisper` source enum; backend identity
is in the STT manifest. Goal confidence remains the existing aligner's null value.

API references: [faster-whisper](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py),
[Silero](https://github.com/snakers4/silero-vad),
[SenseVoice](https://github.com/QwenAudio/SenseVoice).

## Recording storage (FLAC)

New tray recordings use `audio/<episode>.micref` to reference an exact sample range in one session FLAC in `audio_sessions/`. This is the usual input to batch and contextual STT. Older per-episode FLAC/WAV remains readable. Copy the indexed archive with the corresponding data when transporting audio.

Mic commits write `audio/<episode>.flac`; process-only game capture writes
`game_audio/<episode>.wv` (float32) or `.flac` (integer PCM) with native sample rate, channels and precision.
Clock JSON formats stay `legamer-mic-v1` / `legamer-process-audio-v1`, adding
`codec: flac` and `file`. Existing WAV data is not migrated or deleted.
The capability-checked FFmpeg executable uses compression_level5 and hidden
Windows subprocesses. Clips publish through temp+fsync+atomic replace; errors
raise, clean temp files and never silently fall back to WAV. Missing FFmpeg
prevents audio source startup with an unavailable-device notice; video capture can continue. Any failed microphone commit retains the PCM spool plus its origin/rate/channels/width JSON even after close. Game raw PCM parts are deleted only after every
requested segment and its metadata commit; any error or segment with no sample coverage preserves that raw source.
`raw_session` in JSON names the original spool for provenance, not a promised
retained file after successful finalization.

32-bit integer PCM explicitly uses `-strict experimental`: FFmpeg otherwise
reduces precision to24bits despite bits_per_raw_sample32. Encoded STREAMINFO is
checked for sample rate, channel count, bit depth and sample count before raw
spool cleanup; CPU tests compare decoded bytes including low32-bit sample bits.
See [FFmpeg FLAC encoder](https://ffmpeg.org/doxygen/8.0/libavcodec_2flacenc_8c_source.html).
FLAC size savings depend on the signal; tiny/noisy clips may be larger.
STT manifests and generated goals record the actual chosen `.flac`/`.wav` path.
A previously generated WAV manifest is not silently rebound to a newly added
FLAC: use explicit `--overwrite` if migrating such an episode.

## Background game-audio export

The tray stops native capture before playing the stop cue. Game FLAC exports
then run on one ordered background worker, allowing immediate re-recording.
Video/mic sealing still completes on the I/O worker before that cue; it confirms
capture stopped, not that pending game files have all finished saving.
The tooltip shows `게임 소리 압축 중 (N건)` while work is pending; the existing
50ms idle tick clears it after completion. The tooltip prioritizes the failure
cause and raw file name (fatal capture errors retain priority); the full path remains in `audio_finalize_errors`. History
keeps the latest8 errors and clears on the next successful recording start.

At most4 jobs are submitted to one encoder. Further stopped-session descriptors
park in a FIFO deque and are dispatched as slots free, without dropping audio.
The total queue is bounded. Further stopped sources retain their raw parts and pending receipt for explicit resume.
Each async job atomically stores `raw-session-<uuid>.pending.json` with origin_ns,
activation_end_ns and episode spans before parking/dispatch, for recovery with `python -m legamer.runtime.game_audio PENDING_JSON`.
Successful exports remove raw+pending metadata; errors retain both. There is no
blocking or synchronous encoding fallback. Normal application shutdown waits for all queued exports.
`wait_audio_finalizers(timeout=...)` reports False on timeout and leaves saves
running; it does not cancel tasks/delete raw data. Hard process termination can
interrupt a worker; raw PCM parts are removed only after all exports succeed.

Each job holds its own ProcessGameAudio and immutable episode-clock tuple;
new sessions use distinct UUID raw paths and committed episode IDs. Standalone
`ProcessGameAudio.finish()` remains synchronous and calls the same finalizer.
The previous synchronous synthetic10-minute/60segment finish took15.45s; compare
stop latency separately from eventual export/drain time. Physical WASAPI restart
and abrupt-termination behavior require a live device check.


## Source-time screening (automatic)

STT rows are checked against the exact audio window BEFORE clipping timestamps.
Up to100ms decoder rounding is tolerated; larger start/end excursions are
quarantined as timestamp_out_of_input. No phrase blacklist, minimum utterance
length or model-confidence cutoff is used. Valid short commands and actual
thank-you phrases remain valid. This is input-range integrity, not a universal
hallucination detector: within-range hallucinations can still pass.

New stt-batch-v2 manifests contain audio_samples, timestamp_guard, raw_windows
(original model text/times per exact sample window), and review_segments.
segments contains only accepted rows. needs_review marks any quarantined rows;
only accepted segments enter automatic goals. Raw outputs are retained for
review, not silently replaced with empty audio or rewritten text.

Cache reuse recomputes screening from raw_windows and compares accepted/review
rows and status before goal export. Legacy v1 clipped caches lack raw timing and
are refused; use explicit --overwrite to re-transcribe after reviewing existing
files. No automatic migration, deletion or historical dataset rewrite occurs.
Manual/teacher goal protection and original audio checksums remain unchanged.


## Recorder-session context (default Whisper route)

For two or more selected finalized episodes with the same explicit
window_capture session_epoch and valid mic clock/sample metadata, the default
Whisper path joins speech anchors across files (gap<=700ms, maximum30s).
Session membership comes from committed metadata, not a filename guess. Original
sample clocks are preserved; unrecorded gaps are zeros, never time-compacted.
Only one<=30s context window plus one decoded source clip is materialized.

Whisper word timestamps assign each word once to the episode with greatest
recorded-speech overlap (equal overlap chooses the later episode). Boundary
words retain full text but are clipped to that owner's audio interval; original
context/word times remain in raw_windows. A future sentence is not copied into
the first episode or repeated in every episode. Missing/inconsistent word
alignment or any word without recorded speech overlap holds the entire parent
segment as review evidence. Partial-word acceptance must not remove a negation
and publish a changed instruction.
Consecutive words from the same parent and owner are reassembled with original
word spacing/punctuation (e.g. 0.05 stays 0.05); raw word timing stays in the audit.
The source-range timestamp guard runs before routing and before clipping.

Context manifests use stt-batch-v3, source/clock/episode-marker hashes, cohort
and recipe fingerprint, exact speech_sample_spans, context raw_windows and
per-episode accepted/review rows. Neighbor raw-window audits may be repeated
across affected episode manifests; review_count is per episode, not a count of
unique session-wide errors. Only accepted local segments enter automatic goals;
manual/teacher goals keep their existing protection.

Cache reuse requires the same selected cohort, source files/clocks/markers and
recipe. It re-derives windows, provenance and word routing before goals. A changed
neighbor, different --episode selection, legacy v2 cache or incompatible recipe
requires explicit --overwrite; no automatic migration or old data rewrite.
Partial caches are supported: valid cached episodes are preserved, and only
windows needed by uncached episodes run. A fully cached group loads no VAD/STT
model or decoded audio. Run after recording finalizes, not on changing inputs.

Singleton/legacy sources without verified session+clock/frame metadata retain
the existing per-file v2 path. SenseVoice also stays per-file because this
backend supplies no reliable word timestamps. These are specific owning routes,
not user feature flags. Context-aware injected Whisper backends must provide
transcribe_context with word timestamps; unsupported backends fail visibly.

When repairing a partial context cache, shared windows reuse the identical raw
call from a validated cached neighbor, without re-decoding that window. Thus
cached and fresh episodes agree on boundary-word ownership even if the current
device would decode differently. Conflicting raw calls for the same window in
existing manifests are refused before model/output writes; explicitly review
and --overwrite the full selected cohort to replace them.


## Temporal speech confirmation (default local Silero path)

After the existing threshold/hysteresis/padding pass, the same model outputs
confirm each candidate. A candidate is excluded from speech anchors only when BOTH its
observed probability>=max(vad_threshold,0.65) has no continuous96ms core AND
probability>=vad_threshold occupies less than25% of the padded span. Exact
sample intersections are used at partial frames. Dense weak speech and short
strong speech pass; no absolute volume cutoff, phrase blacklist, trimming or
source-time compaction is introduced. The model runs once, not twice. Collected probability count must equal
ceil(audio_samples/512); a changed library frame layout fails explicitly before
reviewing spans or publishing outputs. The currently validated library still
needs its sequential512-sample ordering contract; count alone cannot detect a
same-count reorder.

Withheld anchors cannot open their own STT window. A neighboring context window
may still bridge across them using the original audio; no zero replacement or
compaction occurs. Word ownership uses confirmed speech spans. If a word falls
wholly outside those spans, the entire parent is reviewed, protecting negations
from partial publication.

Withheld spans are uncertain, not certified silence: source audio remains in
place and vad_review_spans stores sample bounds, reason, stable_ms,
core_fraction and peak_probability. An uncertain-only episode is needs_review,
not silent; it produces no automatic goals. review_count includes both VAD and
STT reviews. Other accepted speech in the same file can still enter goals.

vad_confirmation pins the rule version/settings in new v2/v3 manifests and
context fingerprints. Cache reuse validates its audit and status without models.
Old caches lacking this policy/audit require explicit --overwrite; no automatic
migration or deletion. Original audio and protected manual/teacher goals remain
protected. No reviewed speech is silently classified as empty audio.

For raw-VAD diagnosis or controlled baseline comparisons, use --raw-vad (library:
VADConfig(confirm_core=False)). This disables only the temporal confirmation;
the existing VAD threshold, timestamp guard and raw STT audits still apply. It
can allow sparse noise into STT; use it when investigating weak speech that was
flagged for review. EnergyVAD does not use this Silero probability rule. Custom
threshold/padding settings change the evidence and need their own validation.

Calibration evidence: one user-script recording, not a human-labeled universal
speech/silence corpus. The known isolated false-speech window was withheld while
six real-speech STT inputs stayed sample-identical. The prescribed-script CER
fell35/420->26/420 by removing an insertion; phonetic substitution errors remain.
-12/-24dB scale stress added no withheld spans versus the existing VAD on those
scaled inputs. This does not prove all faint real speech will be detected.
