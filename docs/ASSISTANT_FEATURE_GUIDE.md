# Atlas assistant feature guide

## Start a local conversation

Atlas runs the interface and stores conversation history. Torch serves the chat model. The speech service recognizes spoken words and reads replies aloud. The local address `127.0.0.1` refers to the computer where you run each command. On a new installation, copy `.env.example` to `.env` as part of setup. The example enables the assistant and uses separate local addresses for chat and speech. [Install Atlas and Torch](../README.md#install)

| Service | Default address | What to check |
| --- | --- | --- |
| Torch | `http://127.0.0.1:8080/v1` | `GET /v1/models` lists the loaded chat model. |
| Speech | `http://127.0.0.1:8091/v1` | `GET /health` lists the loaded speech models. |
| Atlas | `http://127.0.0.1:8787` | `GET /api/assistant/health` reports component status and issues. |

Run the commands below with the Atlas virtual environment active. Start Torch, the speech service, and Atlas before the call. If Torch runs on a separate Jetson, forward port 8080 as shown in the install guide. To serve chat and audio through one port, run the speech service on the Torch host, start Torch with `--voice-port 8091`, and point both Atlas service addresses at Torch. [Service connections and upgrades](ARCHITECTURE.md) · [Speech models and setup](../voice/README.md)

### Voice Studio

1. Open [Voice Studio](http://127.0.0.1:8787/voice). Select **Start call**. Allow microphone access when the browser asks.
2. Speak in the **Live call** tab. A pause ends the turn. Atlas sends the transcript to Torch and starts speaking as soon as a phrase is ready. You can also type in the message box.
3. Speak while Atlas is answering to interrupt it. The recommended setup uses Silero voice activity detection to recognize the start of speech. Atlas cancels the active reply and clears queued audio. The **Interrupt response** button also stops the reply and leaves the microphone available. A local energy detector is available as an alternative. [Detector setup](../voice/README.md)
4. Open **Transcript** to read the conversation on desktop or mobile. It also shows requested local actions, confirmation requests, and errors. Select **End call** to release the microphone.

**Live call** shows the selected voice, call status, and last response timings. **First token** measures the chat model's time to its first text token. **First audio** measures server time from turn commit to its first audio event. **Playback start** estimates the time from the last detected microphone sound or typed prompt to playback in the browser. Device output adds delay.

| Control | Effect |
| --- | --- |
| Mute microphone or Pause microphone | Stops capture. Atlas submits pending speech when present. You can still type. |
| Go private | Stops capture, discards pending microphone input, and blocks new input. |
| Toggle assistant audio | Turns reply playback off or on. |
| Assistant volume | Adjusts reply volume. |
| Voice mode | Light, Torch, and Fire set how much retrieved text can accompany a turn. They use the loaded Torch model unless a profile names another model. |

Open **Voice settings** for the **Voice Playground**, **Privacy and sessions**, and **Memory and coaching**. The playground can test speech input, speech output, and chat separately. Its routes are `POST /api/voice/playground/stt`, `POST /api/voice/playground/tts`, and `POST /api/voice/playground/model`. Atlas logs these tests in the local `model_runs` table.

### Connect a client

Request a connection token with `POST /api/realtime/connect`. Open the returned WebSocket path. A WebSocket keeps one connection open for messages in both directions. Command-line clients can use the `Authorization: Bearer <token>` header. Browser clients can offer the subprotocols `atlas.realtime.v1` and `atlas.token.<token>`. [Conversation protocol](ARCHITECTURE.md#conversation-protocol)

Send a typed turn as one event.

```json
{"type":"input_text","text":"Hello Atlas"}
```

Clients can also send `conversation.item.create` followed by `response.create`. For microphone input, send mono, signed 16-bit samples in `input_audio_buffer.append`. The default sample rate is 24 kHz. The browser requests echo cancellation and noise suppression. Atlas keeps a short buffer from before speech detection to preserve the first word. It emits `input_audio_buffer.speech_started` when it detects a speaker. After the configured pause, it emits `input_audio_buffer.speech_stopped` and commits the turn. Clients can also end the turn with `input_audio_buffer.commit`. Use an explicit commit for container audio such as a WAV file. Clients that already have a transcript can supply `transcript_delta` with an append.

Read `response.text.delta` for streamed text. Read `response.audio.delta` for audio. With Phonon, the browser requests `pcm16` and plays consecutive sample blocks. Clients that request the default format receive one playable WAV file per phrase. On a spoken interruption or a new typed turn, discard queued audio for the previous reply. Clients can send `response.cancel` to interrupt manually. Atlas replies with `response.cancelled` for active work or `response.interrupted` when no reply is running.

When a model requests a tool, Atlas emits `response.tool_call.created` and checks its local permission rules. The next event identifies a ready, denied, or pending action. An unknown tool is denied. A tool that changes data or has the `confirm` policy requires confirmation. The direct voice profile can also require confirmation for every call. A ready event reports a permitted request. The client or a separate runtime must execute the tool.

### Recognize and synthesize speech

The standard speech service uses Moonshine Base for complete English turns and Phonon 31M for streamed speech output. Moonshine v2 Medium can process audio during capture over a direct local WebSocket. Start the service with Medium and set `ATLAS_STREAMING_ASR_URL` in Atlas as described in the speech guide. If the live recognition connection fails, Atlas retries the completed turn over HTTP. Parakeet is another option for completed turns. KittenTTS can synthesize a complete sentence. Restart Atlas after changing its configuration. [Model selection and settings](../voice/README.md)

To test the full path from the end of speech to the first playable audio, use the microphone turn benchmark. It covers turn detection, recognition, chat, and speech generation. For a separate load test that runs a chat request and speech synthesis at the same time, use the following command. It reports both component times and writes generated audio under `data/artifacts/voice-stack-benchmark`. [Complete turn benchmark](../benchmarks/local-voice-mac.md)

```sh
atlas-voice benchmark-voice-stack --rounds 5 --json
```

### Search during a conversation

With automatic search, Atlas looks for earlier meetings, recordings, transcripts, and voice chats in its local SQLite search indexes. Choose a source in the message box to restrict a turn to recordings, uploads, past voice chats, web results, or local and web results.

Web search is off in the example settings. To use a local SearXNG service, add these settings to the Atlas `.env` file and restart Atlas. SearXNG sends queries to its configured external engines. Atlas treats returned snippets as untrusted data.

```dotenv
ATLAS_VOICE_WEB_SEARCH_ENABLED=true
ATLAS_VOICE_WEB_SEARCH_PROVIDER=searxng
ATLAS_VOICE_WEB_SEARCH_BASE_URL=http://127.0.0.1:8888/search
ATLAS_VOICE_WEB_SEARCH_TIMEOUT=1.5
ATLAS_VOICE_WEB_SEARCH_MAX_RESULTS=4
```

The connection emits `response.retrieval.started` and `response.retrieval.done`. The final event includes source counts, elapsed time, cache state, and source details. Atlas logs the search time in `model_runs`. The privacy report identifies outgoing web searches as `web_search_egress`.

## Privacy and service health

Run the local privacy checks. Use **Settings** → **Background listening** to select **Listening**, **Paused**, or **Private** for the ambient listener. Atlas records changes as `assistant.mode` events. The call controls in Voice Studio apply to the current call.

```sh
atlas-voice privacy status
atlas-voice privacy audit-egress
curl -fsS http://127.0.0.1:8787/api/assistant/privacy | python -m json.tool
curl -fsS http://127.0.0.1:8787/api/assistant/health | python -m json.tool
```

Use `GET /api/status` for hardware, models, and listeners. The assistant health response includes component status, audio settings, the connection path, and issues. A speech output failure can leave the service in a degraded state while text replies remain available.

Set `SESSION_ID` to the identifier from **Voice settings** → **Privacy and sessions**. Preview the matching sessions before deleting them. Add `--yes` to delete matching sessions, utterances, assistant turns, and associated files. Atlas writes a local `privacy.purge` event. Other filters include `--keyword`, `--person`, `--date`, `--before`, `--after`, and `--mode`. [Storage and privacy](ARCHITECTURE.md#storage-and-privacy)

```sh
atlas-voice privacy purge --session "$SESSION_ID"
atlas-voice privacy purge --session "$SESSION_ID" --yes
```

## Optional ambient listener

The ambient listener records files or microphone segments separately from a Voice Studio call. The optional recording worker processes file uploads and produces speaker labels and notes. Install the worker dependencies for long recordings. [Recording worker](ARCHITECTURE.md#recording-worker)

Process one meeting file.

```sh
atlas-voice ambient --source /path/to/audio.wav --mode meeting --once
```

On Linux, use the ALSA device name for your microphone. The following examples capture one segment and test a Logitech BRIO microphone. Speak a known phrase during the test. The test checks that FFmpeg can capture audio and the configured recognizer returns text.

```sh
atlas-voice ambient --source mic --mic-device plughw:2,0 --mode ambient --once --chunk-seconds 10
ATLAS_VOICE_STUB_MODE=false atlas-voice validate-brio --device plughw:2,0 --seconds 5
```

Set `ATLAS_VOICE_AMBIENT_VAD_PROVIDER` to select how the ambient listener finds speech. The `auto` setting uses a healthy Hyprwhspr detector at `ATLAS_VOICE_HYPRWHSPR_VAD_ENDPOINT` when one is configured. The default fallback is a local energy detector. The listener skips capture in `paused` or `private` mode. Set `ATLAS_VOICE_AMBIENT_MODE` in the environment or use **Settings** → **Background listening**.

Atlas stores ambient sessions and transcripts in SQLite. Local rules label speech directed at the assistant, meeting content, personal reminders, and sensitive material. Atlas saves speaker labels when the recognizer supplies them. Open **Voice settings** → **Privacy and sessions** → **Ambient Timeline** to review these labels.

Use the session list to find a session identifier. Set `SESSION_ID` to the identifier before you use the session commands in this guide. The assistant sessions route lists direct conversations. Add `?mode=all` to include ambient and meeting sessions.

```sh
curl -fsS http://127.0.0.1:8787/api/assistant/sessions | python -m json.tool
curl -fsS 'http://127.0.0.1:8787/api/ambient/sessions?q=launch'
```

To delete one ambient session, use the following command. It removes the session, utterances, assistant turns, and retained session files. Atlas records an `ambient.delete` event.

```sh
curl -X DELETE "http://127.0.0.1:8787/api/ambient/sessions/$SESSION_ID"
```

By default, Atlas deletes ambient audio after transcription and keeps the transcript. To retain audio, use `--retain-audio` or set `ATLAS_VOICE_AMBIENT_RETAIN_AUDIO=true`. You can also set a positive number of days in `ATLAS_VOICE_AMBIENT_RAW_AUDIO_RETENTION_DAYS`. Use `ATLAS_VOICE_AMBIENT_TRANSCRIPT_RETENTION_DAYS` to set a time limit on stored transcripts. Preview a retention run before applying it.

```sh
atlas-voice privacy retention
atlas-voice privacy retention --yes
```

## Coaching and memory

Open **Voice settings** → **Memory and coaching** to review goals, feedback, and saved memories. You can edit and delete memories, create a goal, and mark a goal as completed or archived. Goals can have a target date, a metric, and a next action.

The memory extraction commands recognize explicit phrases such as “remember that” and “I prefer.” They use local rules. Choose the command for the source of the session. Each command previews its changes. Add `--yes` to store the results.

```sh
atlas-voice memory extract-ambient --session "$SESSION_ID"
atlas-voice memory extract-direct --session "$SESSION_ID"
atlas-voice coaching daily --date 2026-07-03
atlas-voice coaching weekly --week-start 2026-07-06
atlas-voice coaching signals --session "$SESSION_ID"
atlas-voice coaching writing --text "Please approve the launch plan by Friday."
atlas-voice coaching writing --file ./note.txt --label "Launch note"
```

Daily and weekly summaries include session counts, questions, commitments, notes, and a suggested focus. The conversation report counts words, questions, interruptions, and overlaps. It also reports signals such as hedging and follow-through. The writing report covers clarity, structure, tone, and the requested action. It stores a hash of the input with the scores. Repeating a confirmed run for the same reporting period, session, or writing sample reuses its feedback record.

Use the local API to review progress, goals, and privacy events.

```sh
curl -fsS http://127.0.0.1:8787/api/coaching/progress
curl -fsS 'http://127.0.0.1:8787/api/coaching/goals?status=all'
curl -fsS http://127.0.0.1:8787/api/privacy/events
```

For integrations, `Database.create_memory_item`, `get_memory_item`, and `list_memory_items` provide local memory access. `search_memory_items` uses SQLite full-text search and applies each item's validity dates. Use `upsert_memory_vector` and `search_memory_items_by_vector` to store and search numeric representations of memories. The optional `vector` dependency group includes `sqlite-vec`. Use `Database.record_skill_score` and `list_skill_scores` for goal and metric history.

## Profiles and local actions

Copy `config/atlas.assistant.example.yaml` to `config/atlas.assistant.yaml` to customize the profiles. Atlas loads its environment settings and then applies explicit profile overrides. The `direct_voice` profile controls the live interface and playground. The `ambient` profile sets the source, mode, and capture duration for the optional listener. Its command-line options take precedence. The `reflection` and `summarization` profiles can select separate models for recording work. A named chat profile must point to a model your server can serve. [Configuration example](../config/atlas.assistant.example.yaml)

Use `config/prompts/*.yaml` for prompt definitions and rubrics, and `config/tools/*.yaml` for tool names, parameters, handlers, and permission policies. Applications can read these registries with `load_prompt_registry()` and `load_tool_registry()`. Set `ATLAS_VOICE_PROMPTS_DIR` or `ATLAS_VOICE_TOOLS_DIR` to use another directory.

## Optional Jetson speech providers

Existing installations can select a local recognition provider in the direct voice profile. The `local-http` provider sends direct calls to the selected speech service. For other providers, a configured and healthy Hyprwhspr endpoint or command can take priority when `ATLAS_VOICE_REALTIME_ASR_PREFER_HYPRWHSPR=true`. Atlas then tries `ATLAS_VOICE_REALTIME_ASR_FALLBACK_PROVIDER` and the configured recognizer. Use `ATLAS_VOICE_HYPRWHSPR_ENDPOINT` and `ATLAS_VOICE_HYPRWHSPR_HEALTH_URL` for an existing service, or `ATLAS_VOICE_HYPRWHSPR_CLI` for a local executable. Use `scripts/smoke-benchmark-asr.sh` with the worker environment to compare installed recognition providers.

The optional Qwen3 speech service runs on a Jetson GPU. Install the worker environment and the Qwen speech dependencies from the Atlas checkout.

```sh
scripts/install-gpu-venv.sh
scripts/install-qwen-tts.sh
```

To use the 0.6B CustomVoice model with the Aiden voice, set these values in the Jetson service configuration and in the Atlas `.env` used for calls. These loopback addresses assume both processes share a host or a forwarded port. Keep the speech recognition service available for input. Restart Atlas after changing its settings.

```dotenv
ATLAS_VOICE_TTS_PROVIDER=faster-qwen3-tts
ATLAS_TTS_BASE_URL=http://127.0.0.1:8008/v1/audio/speech
ATLAS_TTS_HEALTH_URL=http://127.0.0.1:8008/health
ATLAS_TTS_MODEL=Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
ATLAS_TTS_VOICE=Aiden
```

Start the optional service in one terminal. In another terminal, check its health and generate a test file. The initial run downloads model files and can take several minutes.

```sh
scripts/run-local-service.sh tts
```

```sh
curl -fsS http://127.0.0.1:8008/health | python -m json.tool
.venv-gpu/bin/atlas-voice validate-tts-sidecar --output-dir ./data/artifacts/tts-validation
```

Piper is another local speech output option. Set `ATLAS_VOICE_TTS_PROVIDER=piper`, `ATLAS_VOICE_PIPER_EXECUTABLE` to the executable, and `ATLAS_VOICE_PIPER_VOICE` to the installed voice file. Restart Atlas. To use simulated responses during development, set `ATLAS_VOICE_STUB_MODE=true`. Disable it before measuring recognition or voice performance.
