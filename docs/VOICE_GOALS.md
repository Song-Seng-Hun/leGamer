# Voice goals and optional microphone recording

## Record locally, transcribe later
```powershell
python -I -B scripts/legamer_tray.py --record-audio
```
OFF by default. This explicit flag starts the microphone when recording starts, using a standard-library WinMM PCM source and a CPU spool worker. No Torch/STT model or GPU is started. `SessionController(..., record_audio=True, audio_source_factory=...)` supports another **nonblocking** `AudioFrameSource` (`start`, `read_pcm16`, `stop`). Tests use fake sources, never the real microphone.

On video segment commit, `audio/<ep>.flac` contains lossless16kHz, mono, PCM16 microphone data for that video interval. `audio/<ep>.json` records the cropped `audio_start_ns`, video interval, sample count and any missing tail. Audio is outside the original episode manifest; it is optional, not needed for ReplayEnv. Existing WAVs are not overwritten. Video remains valid if mic startup or audio saving fails; the tray notice reports the failure. The tooltip reports active microphone recording.

The CPU worker keeps recording while video encoding runs, so segment sealing does not restart the device or shift the sample timeline. A session-owned `.audio-pending/<uuid>.pcm` is temporary. It can contain audio from a focus pause; only admitted video segment intervals are encoded to lossless FLAC. Stop/cancel stops the source and deletes that owned spool only after successful commits; a failed commit retains it for explicit recovery. Cancel does not write the discarded segment's FLAC and preserves already-committed audio. A process crash can leave the owned temporary spool for explicit reconciliation; it is never silently treated as committed audio. Its matching JSON stores origin_ns, sample_rate, channels and sample_width for manual clock reconciliation; successful discard removes both files. Do not enable mic capture without the speaker's consent.

Native input uses prepared buffers before start, reset/unprepare before close ([Microsoft recording lifecycle](https://learn.microsoft.com/en-us/windows/win32/multimedia/managing-waveform-audio-recording)). Buffer starvation is reported as a continuity error rather than assigning uncertain samples to a video clock. Native microphone/device latency and long-session drift are **unmeasured**: the origin is the capture-clock reading immediately after source startup, not a calibrated hardware timestamp. Actual device recording was not exercised by headless tests. A custom source must return contiguous PCM16; it must report discontinuities instead of silently dropping samples. FLAC format/crop math is tested separately from physical audio synchronization.

## Offline alignment
Use Whisper output with timed `segments` (`start`, `end`, `text`) or timed `words` (`start`, `end`, `word`), in seconds relative to the supplied audio. A list of segment objects is also accepted. Text-only JSON has no timing and cannot be aligned.
```powershell
python -I -B scripts/align_voice_goals.py --dataset-root E:\datasets\game --episode-id ep-1 --transcript-json E:\transcript.json
python -I -B scripts/train_step9c_multigame.py --data-root E:\datasets --checkpoint E:\frozen.pt --output E:\policy.pt --use-voice-goals
```
The aligner selects FLAC first, falling back to legacy WAV, and uses `audio/<ep>.json` to map audio zero into the episode's capture clock. For another WAV/clock, explicitly pass `--episode-start-ns`. Do not pass wall-clock time or a different monotonic epoch as though it were the recorder clock.

`--merge-gap-ms 1500` joins adjacent fragments. The Whisper sidecar stores the first audio timestamp in `start_ns` and exposes the complete text during **[available_ns, end_ns)**. `available_ns` is the end of the complete utterance plus `--recognition-delay-ms` (default 0 ms, the earliest possible receipt). Use a measured delay for live timing replay. Each goal expires `--hold-ms` after availability or when the next one becomes available. Choose a smaller merge gap for rapidly changing instructions. Old Whisper user rows without `available_ns` are readable but excluded from goal conditioning. Regenerate them from their timed transcript using `align_voice_goals.py` or STT batch `--write-goals --overwrite`.

`goals/<ep>.parquet` stores `episode_id`, `start_ns`, `end_ns`, stripped `goal_text` (1..512 chars), `source` (`voice_whisper/voice_live/manual_timeline`), optional confidence and safe `audio_relpath`. Nonoverlapping spans and the committed episode are validated. Only this atomic sidecar is replaced; original video, frame, signal, feedback and episode-marker bytes stay unchanged. Empty/silent timed transcripts create an empty timeline. Transcript import replaces existing Whisper-generated timelines and refuses to overwrite a timeline containing any row whose source is not `voice_whisper`. Single writer per episode.

`MixedGameTrainer(use_voice_goals=True)` snapshots timelines at construction. It resolves each tick's active text **before** the existing curriculum/condition dropout. No active spoken goal falls back to the episode's original text; no sidecar behaves as before. The default flag is OFF. Existing curriculum source tagging is retained (`[SYS2]` for the default instruct training stage); live user override is `[USER]`. We do not infer goals from future video or policy outputs.

Repeated BC and joint dialogue training loads reuse validated goal rows and
resolved half-open timelines from the disposable `.dialogue-timeline-cache`
directory. It stores the original goal text and approved replies. When joint
training supplies an approved export, the original validation still runs
before cache lookup. Edits to goal bytes or approved replies rebuild the
corresponding episode cache.

## Explicit remote/CPU STT and live override
`JsonFileTranscriptProvider` reads an already-produced transcript. `HttpTranscriptProvider(url, timeout=30, mode='multipart')` uploads an explicitly supplied WAV or FLAC to that explicit HTTP(S) URL; JSON mode sends `{audio_base64, format:'wav'|'flac'}` matching the selected extension. Multipart uses the `file` field. Default TLS verification remains enabled; redirects and automatic retries are disabled, failures propagate. Input audio limit64MiB, response2MiB, timeout<=120s. No provider/network/model starts on import.
```powershell
python -I -B scripts/align_voice_goals.py --dataset-root E:\datasets\game --episode-id ep-1 --wav E:\utterance.wav --stt-url http://trusted-cpu-server:8000/transcribe
```
For repeated HTTP alignment, pass `--stt-cache E:\runs\voice-stt.sqlite` and
`--stt-revision YOUR_PINNED_MODEL_AND_DECODER_REVISION`. The cache binds the
endpoint, mode, audio format and exact audio bytes to that revision. It stores
validated text and fragment timings, so keep the private local file outside the
dataset. The database is limited to 64 MiB. Changing the hold, merge or
recognition-delay settings re-aligns the fragments and writes a fresh goal
timeline. The CLI reports `stt_cache_hit` and `stt_cache` storage usage.
Cached responses remain usable near the limit. A miss with insufficient
space exits with status 2 and `response_cache_blocked` before uploading.
Use a new revision whenever the server's model or decoding configuration changes.
If the server supplies a deployment ID, add `--stt-revision-path /your-path`
for a same-origin GET endpoint returning `{"revision": "deployment-id"}`.
The CLI checks it before cache lookup or audio upload.

Audio upload is a separate explicit action; recording alone never uploads it. The client runs no local GPU STT; the chosen server's CPU/remote execution policy belongs to that server.

The team's existing Mac Music Lens service uses its pinned/signed client. This generic HTTP client does **not** replace that authentication or bypass its TLS pin. Use the existing `music-lens-remote` workflow for an approved file, then pass normalized timed words/segments JSON to the offline aligner. Direct compatibility with that Mac service is not claimed or live-tested here. Do not copy its keys into URLs or this project.

```python
bridge = VoiceOverrideBridge(slot, provider, default_ttl_s=15, clock=policy_clock_ns)
instruction = bridge.apply_wav(short_utterance_path)
```
This explicit call transcribes, validates nonempty text and uses `InstructionSlot.set_user`, which delegates to the existing priority/TTL owner. The returned value is `[USER] ...`. Silence leaves the slot untouched. TTL begins at completed recognition, not at request start; expiry returns the slot to IDLE. Call the provider outside the recording/UI poll loop. This task does not add automatic voice activation, a continuous STT service, or model startup. Transcripts are user instruction content, never approval for settings, memory, shell commands or external actions.

These checks demonstrate plumbing and finite BC updates, not improved ASR, game performance, or real-device timing accuracy.
