<h1 align="center"><em>Atlas</em></h1>

<p align="center"><b>A voice assistant you can talk to like a person.</b><br/>
Pause to think, say “mm-hmm”, or cut in mid-sentence. Atlas keeps up.<br/>
It runs no models itself: it drives <a href="https://github.com/skipauthenticate/torch">Torch</a> (or any OpenAI-compatible server) and a local speech service.</p>

<p align="center">
  <a href="#run-it"><b>Run it</b></a> · <a href="#what-it-does">What it does</a> · <a href="#speed">Speed</a> ·
  <a href="#settings">Settings</a> · <a href="docs/architecture.md">Architecture</a> · <a href="CONTRIBUTING.md">Contribute</a>
</p>

![Atlas during a call: the reply set large on the dark stage beside the orange sphere, an earlier reply cut off and struck through, and two running timers](docs/assets/call.png)

## Run it

Atlas has three parts, and each can run on a different machine:

| Part | Default address | What it does |
| --- | --- | --- |
| [Torch](https://github.com/skipauthenticate/torch#install) | `127.0.0.1:8080` | Runs the chat model (Qwen4-35B-A3B on a Jetson AGX Orin) |
| [Atlas Speech](https://github.com/skipauthenticate/atlas-speech) | `127.0.0.1:8091` | Recognizes speech, speaks replies, scores the end of a turn |
| Atlas | `127.0.0.1:8787` | The harness and the web page |

1. **Start Torch** on the Jetson ([install guide](https://github.com/skipauthenticate/torch#install)):

   ```sh
   ~/.local/bin/torch-server --context 16384
   ```

2. **Start Atlas Speech** on the computer you'll talk from:

   ```sh
   git clone https://github.com/skipauthenticate/atlas-speech.git && cd atlas-speech
   python3 -m venv .venv && .venv/bin/pip install -e '.[streaming]'
   .venv/bin/atlas-speech-download --stt moonshine-medium-streaming-en
   .venv/bin/atlas-speech --stt moonshine-medium-streaming-en
   ```

3. **Start Atlas** in another terminal. Python 3.11+ and Node 22+:

   ```sh
   git clone https://github.com/skipauthenticate/atlas.git && cd atlas
   python3 -m venv .venv && .venv/bin/pip install -e .
   npm --prefix web ci && npm --prefix web run build
   cp -n .env.example .env       # set ATLAS_LLM_URL if Torch is on another machine
   .venv/bin/atlas check         # both lines should say ok
   .venv/bin/atlas
   ```

4. Open [localhost:8787](http://localhost:8787) and select **Start call**. The browser asks for the microphone once.

Browsers allow the microphone only on `localhost` or HTTPS. To talk to Atlas running on another machine, forward its port: `ssh -L 8787:127.0.0.1:8787 that-machine`.

## What it does

<table>
<tr><td width="50%">

**Conversation**
- Replies start well under a second after you stop, often while you are still pausing.
- Pause mid-sentence and Atlas waits; the status reads “Go on…”.
- Say “mm-hmm” or “right” and it keeps talking.
- Talk over it and it lowers its voice at once, then stops if you meant it.
- It remembers only the part of a reply you heard, so it doesn't assume you got the rest.
- Your words appear as you say them.

</td><td>

**Tools**
- Time, weather (Open-Meteo, no key), exact arithmetic and unit conversion.
- Timers that speak up when they finish, with a live countdown.
- Lists (shopping, todo, anything) kept between conversations.
- Optional web search through Brave or your own SearXNG.
- A short “Let me check” covers slow tools.

**Everything else**
- Conversation history, type or talk, light and dark themes, full keyboard control.
- Every reply's timing, stage by stage, in the corner of the call.

</td></tr>
</table>

| Key | Action |
| --- | --- |
| `C` | Start or end a call |
| `M` | Mute |
| Hold `Space` while muted | Push to talk |
| `Esc` | Stop Atlas speaking |
| `/` | Type a message |

<img src="docs/assets/start.png" width="49%" alt="Before a call: Talk to Atlas and one Start call button"/> <img src="docs/assets/dark.png" width="49%" alt="A call in the dark theme"/>

## Speed

We timed nine short spoken questions from the end of the speaker's last word to the first reply audio leaving Atlas. Torch ran Qwen4-35B-A3B on a Jetson AGX Orin 64 GB, reached over Tailscale. Atlas and Atlas Speech (Moonshine Medium streaming, Phonon 31M) ran on an Apple M3 Pro. Questions were synthesized and streamed in real time, with the same speech events the browser sends.

| | Median | Range |
| --- | ---: | ---: |
| Atlas 1.0 | **411 ms** | 116 – 1,454 ms |
| Same, without starting the reply during the pause | 581 ms | 268 – 719 ms |

Add 250 ms for the silence that tells the browser you've stopped, and the browser's own output delay. Replies that use a tool take longer, because the model writes the whole tool call before Atlas can run it; a cached filler phrase plays meanwhile.

To reproduce: `python scripts/call_check.py "What is the capital of Japan?" "How many people live there?"`. The call screen shows the same stages for your own calls. How each stage is made fast: [UX study, section 4](docs/ux-study.md#4-latency-where-the-time-goes-and-what-atlas-does-about-it).

## Settings

Atlas reads `ATLAS_*` variables from the environment or from `.env` ([example](.env.example)):

| Variable | Default | |
| --- | --- | --- |
| `ATLAS_LLM_URL` | `http://127.0.0.1:8080/v1` | Any OpenAI-compatible server with streamed tool calls |
| `ATLAS_LLM_KEY` | | Sent as `Authorization: Bearer` |
| `ATLAS_LLM_MODEL` | first listed | |
| `ATLAS_SPEECH_URL` | `http://127.0.0.1:8091` | An Atlas Speech service |
| `ATLAS_HOME` | | Your city, for “the weather here” |
| `ATLAS_SEARCH` | off | `brave` (with `ATLAS_SEARCH_KEY`) or `searxng` (with `ATLAS_SEARXNG_URL`) |
| `ATLAS_HOST`, `ATLAS_PORT` | `127.0.0.1`, `8787` | Keep the host on loopback; see [Security](SECURITY.md) |
| `ATLAS_DATA_DIR` | `data` | Conversations and lists, in SQLite |

## Learn more

- [Architecture](docs/architecture.md): how a turn flows through Atlas, and how to add a tool or a provider
- [Protocols](docs/protocol.md): the live socket, and what a model server or speech service must offer
- [UX study](docs/ux-study.md): why Atlas behaves the way it does
- [Design system](DESIGN.md): colours, type, components and the rules for using them
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of conduct](CODE_OF_CONDUCT.md)

## License

MIT. Model files keep their own licenses: see [Torch's model files](https://github.com/skipauthenticate/torch/blob/main/docs/model-files.md) and [Atlas Speech](https://github.com/skipauthenticate/atlas-speech#license).
