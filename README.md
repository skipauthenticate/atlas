<h1 align="center">Atlas</h1>

<h3 align="center">A local voice workspace for Torch.</h3>
<p align="center">Talk to a model, interrupt a reply, and search your recording notes. Your computer runs the speech models. Torch runs the chat model on a Jetson.</p>
<p align="center">
  <a href="#install"><b>Install</b></a> · <a href="#use-it">Use it</a> ·
  <a href="#voice-performance">Voice performance</a> · <a href="#connect-another-app">Connect another app</a> ·
  <a href="#help">Help</a>
</p>

![Atlas Voice Studio with the microphone off, call controls, and transcript tab](docs/assets/voice-studio.png)

## Install

Use Python 3.11 and Git. The Atlas interface and speech service can run on the same computer.
Torch needs an NVIDIA Jetson AGX Orin 64 GB. You can also use a local server that supports the same chat interface.

1. Install Torch on the Jetson. Once its model files are ready, start the chat server. [Torch install guide](https://github.com/skipauthenticate/torch#install)

   ```sh
   ~/.local/bin/torch-server --context 16384
   ```

2. On the computer that will run Atlas, install the app and its speech dependencies. Copy the example settings on a new install.

   ```sh
   git clone https://github.com/skipauthenticate/atlas.git
   cd atlas
   python3.11 -m venv .venv
   .venv/bin/python -m pip install -e '.[vad]' -r voice/requirements.txt
   cp -n .env.example .env
   ```

3. Download the speech models once. Start the speech service. Silero detects speech. Smart Turn listens for pauses at the end of a thought. Moonshine Base recognizes English. Phonon speaks the reply.

   ```sh
   .venv/bin/python -m voice.download
   .venv/bin/python -m voice.server
   ```

4. In a second terminal, open the Atlas directory and start the interface. If Torch runs on a separate Jetson, first forward its port with `ssh -N -L 8080:127.0.0.1:8080 user@jetson` in a separate terminal.

   ```sh
   .venv/bin/atlas-voice serve
   ```

Open Voice Studio and select **Start call**. The browser will ask for microphone access. You can also type a message. [Open Voice Studio](http://127.0.0.1:8787/voice)

## Use it

| Task | Where to start |
| --- | --- |
| Speak and interrupt | Open **Voice Studio** and select **Start call**. Say “mm-hmm” to keep listening. Say “stop” to end a reply. You can pause mid-sentence and continue. Open **Transcript** to read the conversation. |
| Chat about a recording | Open **Recordings**, select a recording, and start a chat about it. |
| Make searchable notes | Start the optional recording worker. Upload a file or place it in `data/inbox/`. The worker transcribes the audio and stores the notes in SQLite. [Recording setup](docs/ARCHITECTURE.md#recording-worker) |
| Change the speech models | Use Moonshine Medium for live recognition or Parakeet for more accurate English transcription in our test. [Speech service](voice/README.md) |
| Check a connection | Request `GET /api/assistant/health`. Check the chat and speech components before starting a call. |

Atlas saves direct conversations and recording notes on local disk. The microphone starts when you choose to call. Web search is off by default. [Storage and privacy](docs/ARCHITECTURE.md#storage-and-privacy)

## Voice performance

We measured the time from the end of speech to the first playable reply audio at the client. The Mac ran Moonshine Base and Phonon. Device playback adds delay.

| Chat model and hardware | Turn detection | First reply audio |
| --- | --- | ---: |
| Qwen3.5-2B in llama.cpp on an Apple M3 Pro | Silero, hands-free | **800 ms** median over nine warm turns |
| Same Mac and model | Sound level, hands-free | **700 ms** median over nine warm turns |
| Same Mac and model | Manual end of turn | **199 ms** median over nine warm turns |
| Qwen4-35B-A3B in Torch on a Jetson AGX Orin | Silero, hands-free | **915 ms** for one turn |
| Same Jetson and model | Sound level, hands-free | **1,483 ms** for one earlier turn |

The Jetson received the same question twice. Its model could reuse the earlier prompt. The two runs do not isolate the effect of speech detection. The Mac trials used three short, synthesized English questions. [Measurements and reproduction steps](benchmarks/local-voice-mac.md)

A new install uses Silero. It ignored all nine non-speech sounds in our test. It detected speech in all 77 clips mixed with simulated fan noise. The sound-level detector triggered on six of the nine sounds. [Speech detection results](benchmarks/speech-detection-mac.json)

We tested English recognition on an Apple M3 Pro with 73 clips of read speech from one speaker. Word error rate counts inserted, deleted, and substituted words against the reference transcript.

| Recognizer | Word error rate | Median processing time |
| --- | ---: | ---: |
| Moonshine Base | 7.39% | 84 ms for the full clip |
| Parakeet TDT v3 | 4.00% | 259 ms for the full clip |
| Moonshine v2 Medium Streaming | 5.65% | 57 ms to finish after the last audio block |

Phonon produced its first block of speech in **5 ms** in a separate warm synthesis test. A complete turn also includes the pause that ends speech, recognition, chat generation, transport, and browser playback. See the voice tests for timing definitions, hardware, and sample limits. [Speech model tests](voice/README.md) · [Complete turn benchmark](benchmarks/measure_voice_turns.py)

## Connect another app

The three services have separate addresses. Each can run or restart on its own.

| Service | Default address | Interface |
| --- | --- | --- |
| Atlas | `127.0.0.1:8787` | `POST /api/realtime/connect` opens access to a conversation. The client exchanges events on `/v1/realtime`. |
| Torch | `127.0.0.1:8080` | `GET /v1/models` lists the loaded chat model. `POST /v1/chat/completions` streams its answer. |
| Speech | `127.0.0.1:8091` | `POST /v1/audio/transcriptions` accepts a WAV file. `POST /v1/audio/speech` returns a WAV file or streams audio samples. |

The released Torch server works with the separate addresses above. For the optional single-port setup, use a Torch build whose `torch-server --help` lists `--voice-port`. Run the speech service on the Jetson. Start that Torch build with `--voice-port 8091`. Set both `ATLAS_TORCH_BASE_URL` and `ATLAS_AUDIO_BASE_URL` to `http://127.0.0.1:8080/v1`. [Architecture and client protocol](docs/ARCHITECTURE.md) · [Torch audio support](https://github.com/skipauthenticate/torch/pull/33)

## Help

[Contribute](CONTRIBUTING.md) · [Report a bug](https://github.com/skipauthenticate/atlas/issues/new/choose) · [Security reports](SECURITY.md) · [Assistant features](docs/ASSISTANT_FEATURE_GUIDE.md)

## License

Atlas code uses the MIT license. Speech and chat model files have their own licenses. [Atlas license](LICENSE) · [Speech model licenses](voice/README.md) · [Torch model files](https://github.com/skipauthenticate/torch/blob/main/docs/model-files.md)
