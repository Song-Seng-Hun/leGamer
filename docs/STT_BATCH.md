# Local microphone STT batch

Run after recording has finalized. Inputs are committed episode metadata and
`audio/<episode>.flac` (preferred) or legacy `audio/<episode>.wav`. New microphone clips are lossless mono16kHz PCM16 FLAC. `game_audio/` is never enumerated or
mixed. One audio clip at a time, one VAD and one STT model per batch, then resources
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
folder shown above. A complete local snapshot must include config.yaml,model.pt,
tokens.json and its other referenced assets. FunASR uses its installed built-in
implementation (`trust_remote_code=False`), no remote code, update checks,
secondary VAD or punctuation model. Optional model code/assets require their
own licenses; this change bundles none. Real model/version interoperability and
speech accuracy require a separately provisioned smoke test; CPU tests use fakes.

`--language auto` or a lowercase2/3-letter code selects language. SenseVoice's
supported languages are model-specific (zh,yue,en,ja,ko); selecting a valid ISO
code does not make a backend support that language.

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

Default `--skip-existing` reuses a valid matching manifest without loading models.
It uses the manifest's original recipe even if requested flags changed. Changed
audio hashes/corrupt manifests fail: use explicit `--overwrite` to transcribe
again. Dry-run lists selected paths without validating audio contents or writing.
Repeated `--episode` selects episodes; omission selects committed episodes with
mic FLAC/WAV files. Each episode is processed once, preferring FLAC when both exist. Legacy WAV keeps its strict16kHz mono PCM16 validation; FLAC decodes through headless FFmpeg to16kHz mono float32. Invalid commit markers and decoder errors fail closed.

`--write-goals --hold-ms 15000 --merge-gap-ms 1500` calls the existing
`voice_goals.align_transcript_to_goals` and `write_episode_goals`; the existing
Parquet schema/writer is reused. A pre-existing goal file is skipped unless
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

Mic commits write `audio/<episode>.flac`; process-only game capture writes
`game_audio/<episode>.flac` with native sample rate/channels/PCM precision.
Clock JSON formats stay `legamer-mic-v1` / `legamer-process-audio-v1`, adding
`codec: flac` and `file`. Existing WAV data is not migrated or deleted.
The capability-checked FFmpeg executable uses compression_level5 and hidden
Windows subprocesses. Clips publish through temp+fsync+atomic replace; errors
raise, clean temp files and never silently fall back to WAV. Missing FFmpeg
prevents audio source startup with an unavailable-device notice; video capture can continue. Any failed microphone commit retains the PCM spool plus its origin/rate/channels/width JSON even after close. Game raw-session WAV is deleted only after every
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
The parked descriptor count is not capped; PCM remains on disk, not in the deque.
Each async job atomically stores `raw-session-<uuid>.pending.json` with origin_ns,
activation_end_ns and episode spans before parking/dispatch, for manual recovery.
Successful exports remove raw+pending metadata; errors retain both. There is no
blocking or synchronous encoding fallback. Normal application shutdown waits for all queued exports.
`wait_audio_finalizers(timeout=...)` reports False on timeout and leaves saves
running; it does not cancel tasks/delete raw data. Hard process termination can
interrupt a worker; raw WAV is removed only after all exports succeed.

Each job holds its own ProcessGameAudio and immutable episode-clock tuple;
new sessions use distinct UUID raw paths and committed episode IDs. Standalone
`ProcessGameAudio.finish()` remains synchronous and calls the same finalizer.
The previous synchronous synthetic10-minute/60segment finish took15.45s; compare
stop latency separately from eventual export/drain time. Physical WASAPI restart
and abrupt-termination behavior require a live device check.
