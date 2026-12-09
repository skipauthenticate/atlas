# Atlas services

Atlas owns the conversation, the microphone controls, and local recording data. Torch owns the chat model. The speech service loads recognition and synthesis models once and keeps them ready for other local apps.

```mermaid
flowchart LR
  B[Browser] <-->|WebSocket| A[Atlas]
  A <-->|Chat messages and text stream| T[Torch]
  A <-->|Audio and transcript| S[Speech service]
  T -. Optional audio routes .-> S
  A <--> D[(SQLite)]
  W[Recording worker] <--> D
  W -->|Recording summaries| T
```

## Conversation protocol

1. Send an empty POST request to `/api/realtime/connect`. The reply contains `websocket_path` and a process-local `token`. Set `ATLAS_ASSISTANT_ENABLED=true` to enable connections.
2. Open the socket with `Authorization: Bearer <token>`. Browser clients can offer the two subprotocols `atlas.realtime.v1` and `atlas.token.<token>`. Atlas checks the browser origin.
3. Send `{"type":"input_text","text":"Hello"}` for a typed turn. For microphone audio, send `input_audio_buffer.append` events with base64-encoded mono, little-endian, 16-bit samples in `audio`. The default input rate is 24,000 Hz. The server detects a pause to end a turn. You can also send `input_audio_buffer.commit`.
4. Read `response.text.delta` for text and `response.audio.delta` for sound. The default audio event contains one complete WAV file per phrase. To receive individual sample blocks, send `{"type":"session.update","output_audio_format":"pcm16"}` and check `session.updated`. For `audio/pcm`, play consecutive blocks at the reported sample rate. Order blocks by `sequence` within the response.
5. On `response.cancelled`, discard queued audio for that response. Send `response.cancel` to interrupt manually. A new spoken turn also interrupts playback. A speech service error produces `response.audio.failed`. The text reply remains available.

Voice Studio requests conversational turns with `{"type":"session.update","turn_mode":"conversation"}`. After the server confirms the mode, the client reports `playback.started` and `playback.ended` with the `response_id` as audio starts and ends on the device. Audio may still be playing after `response.done`. Other clients can keep the immediate interruption behavior or select it with `turn_mode: "immediate"`.

When speech overlaps playback, `input_audio_buffer.speech_started` includes `overlap_response_id`. Lower that reply's volume while Atlas checks the new speech. Restore it on `input_audio_buffer.acknowledged`. Stop it on a matching `response.cancelled`. An `input_audio_buffer.continuation` event contains the unfinished transcript and the time Atlas will wait for more speech. A manual commit submits the pending turn. Clearing the input discards it.

The default recognizer receives a completed turn over HTTP. The optional Moonshine Medium service can also receive microphone samples over a direct socket. Set `ATLAS_STREAMING_ASR_URL` to `ws://127.0.0.1:8091/v1/audio/transcriptions/stream` when using that model. Atlas sends the short audio buffer from before speech detection to keep the first word. If the stream fails, Atlas retries the completed turn through the configured audio service. This direct connection can run alongside the Torch audio routes. [Speech service setup](../voice/README.md)

Atlas sends text to synthesis as soon as it has a phrase. It continues to read Torch's text stream during synthesis. Interrupting a Torch turn closes its upstream request. The browser stops queued samples immediately. `response.done.first_audio_ms` measures server time from turn commit to the first audio event for the local speech service. Browser playback includes additional delay.

## Recording worker

The live speech service handles short conversations. The recording worker handles file uploads, speaker labels, timestamps, notes, search, and exports. The worker shares the Atlas data directory. It can restart and resume queued jobs.

On a Linux host with FFmpeg and a compatible GPU runtime, install the worker dependencies in the Atlas environment.

```sh
.venv/bin/python -m pip install -e '.[worker]'
.venv/bin/atlas-voice worker
```

To group recorded speech by speaker, accept the terms for the configured pyannote model and set `HF_TOKEN` in the local `.env`. To process recordings as one speaker when the token is absent, set `ATLAS_VOICE_ALLOW_SINGLE_SPEAKER_FALLBACK=true`. [Diarization model](https://huggingface.co/pyannote/speaker-diarization-community-1)

Linux Docker Compose can run the Atlas web service with `./setup.sh`. Add `--recordings` for the GPU worker. Start Torch and the speech service separately on the host. Compose uses host networking so those services can listen on loopback. Use a CUDA-ready `APP_BASE_IMAGE` for GPU processing on the Jetson. Jetson worker installation also has a native setup script. [Worker setup](../scripts/install-gpu-venv.sh)

## Storage and privacy

SQLite stores conversations, transcripts, search indexes, and jobs in `data/`. Atlas stores uploaded recordings in `data/originals/` and derived files in `data/artifacts/`. Completed turns can include a local WAV file. Web search and ambient microphone capture require separate setup. Use `atlas-voice privacy purge --session <id>` to preview session deletion. Add `--yes` to confirm.

## Upgrade an existing install

1. Back up `data/`, `.env`, and `config/atlas.assistant.yaml`. Keep the existing paths when you start the new version.
2. Stop the old Atlas Compose stack from the old checkout to release its ports. Start Torch and the speech service.
3. Add `ATLAS_TORCH_BASE_URL` and `ATLAS_AUDIO_BASE_URL` from the new example to your local settings. Remove old direct-voice model and speech overrides if you want the new defaults. Existing explicit profile overrides still take precedence. A separately configured chat server can continue using `LLM_BASE_URL` with its complete chat endpoint.
4. Start Atlas. Open a saved recording. Check `/api/assistant/health` and make a test call.
