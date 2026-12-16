# Recording-only ephemeral subtitles

When microphone recording is enabled, the tray shows a CPU-only multilingual Whisper tiny preview in its existing capture-excluded subtitle overlay. AI inference keeps its existing model-output text route.

- No second microphone. The recorder taps existing16kHz mono PCM after writing the original spool.
- CPU INT8,2threads, greedy decode; built-in Silero ONNX VAD; no torch/GPU in preview.
- Latest3seconds submitted at most once per second. One pending input and output; old pending work is discarded under load. Results older than5seconds are hidden. Preview rows never enter TextEvent history, snapshots, performance logs or episode files.
- After two minutes of continuous quiet microphone audio, the preview reaps its idle model in the background. The next qualified utterance retains its first audio window while the child loads again, so the first returning caption has cold-start delay.
- An OS parent-lifetime sentinel exits the isolated child even if the tray is killed during model loading or decoding.
- Stop/save closes the isolated child and discards preview buffers. UI hides captions during saving/focus pause. STT failure shows a caption warning while recording continues.
- Capture exclusion uses the existing protected HUD; protection failure hides overlays. Real desktop capture exclusion must be verified on the target capture backend.

Default model path: E:/AI-Assets/stt_models/whisper-tiny-live. Provision Systran/faster-whisper-tiny locally before recording; missing model gives a visible warning. Runtime never downloads. Models/caches must remain outside Git. Existing raw microphone FLAC recording is unchanged.

CLI: --no-live-subtitles disables only this preview; --live-subtitle-model PATH selects a provisioned local tiny cache. Use the disable switch when CPU contention hurts gameplay; default is enabled only while the microphone recorder is active. Tiny text is a microphone-confidence preview, not the offline training transcript. Actual latency/RAM and Korean recognition depend on the CPU/audio and are measured separately.
