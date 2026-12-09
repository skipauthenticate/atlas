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
   .venv/bin/python -m pip install -e . -r voice/requirements.txt
   cp -n .env.example .env
   ```

3. Download the speech models once. Start the speech service. The default pair uses Moonshine Base to recognize English and Phonon to speak the reply.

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
| Speak and interrupt | Open **Voice Studio**. Speak again to stop a reply. Open **Transcript** to read both sides. |
| Chat about a recording | Open **Recordings**, select a recording, and start a chat about it. |
| Make searchable notes | Start the optional recording worker. Upload a file or place it in `data/inbox/`. The worker transcribes the audio and stores the notes in SQLite. [Recording setup](docs/ARCHITECTURE.md#recording-worker) |
| Change the speech models | Use Moonshine Medium for live recognition or Parakeet for more accurate English transcription in our test. [Speech service](voice/README.md) |
| Check a connection | Request `GET /api/assistant/health`. Check the chat and speech components before starting a call. |

Atlas saves direct conversations and recording notes on local disk. The microphone starts when you choose to call. Web search is off by default. [Storage and privacy](docs/ARCHITECTURE.md#storage-and-privacy)

## Voice performance

On an Apple M3 Pro, Atlas returned the first playable audio block **700 ms** after the last voiced frame in hands-free mode. When the client ended the turn manually, the median was **199 ms**. Each median covers nine warm turns using three synthetic English questions. Moonshine Base recognized the speech, Qwen3.5-2B ran in llama.cpp on the Mac, and Phonon spoke the answer. These are client arrival times. Speaker playback adds device delay. [Measurements and reproduction steps](benchmarks/local-voice-mac.md)

We also tested one hands-free turn with Torch on a Jetson AGX Orin. Torch ran Qwen4-35B-A3B. The Mac ran the speech models. The client received the first playable audio **1.48 seconds** after speech ended. [Jetson test](benchmarks/local-voice-mac.md#torch-on-the-jetson)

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

To use one port for chat and speech, run the speech service on the Jetson. Start the updated Torch server with `--voice-port 8091`. Set both `ATLAS_TORCH_BASE_URL` and `ATLAS_AUDIO_BASE_URL` to `http://127.0.0.1:8080/v1`. Existing Torch installations can use the separate addresses above. [Architecture and client protocol](docs/ARCHITECTURE.md)

## Help

[Contribute](CONTRIBUTING.md) · [Report a bug](https://github.com/skipauthenticate/atlas/issues/new/choose) · [Security reports](SECURITY.md) · [Assistant features](docs/ASSISTANT_FEATURE_GUIDE.md)

## License

Atlas code uses the MIT license. Speech and chat model files have their own licenses. [Atlas license](LICENSE) · [Speech model licenses](voice/README.md) · [Torch model files](https://github.com/skipauthenticate/torch/blob/main/docs/model-files.md)
