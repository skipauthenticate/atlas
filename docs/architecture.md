# Architecture

Atlas is a harness: it runs no models. A browser page talks to Atlas; Atlas talks to a chat model server and a speech service, and decides everything about the conversation.

```mermaid
flowchart LR
  B["Browser<br/>mic + speech detection<br/>player"] <-->|"WebSocket /api/live<br/>PCM16 + JSON events"| A["Atlas<br/>turns · replies · tools · history"]
  A <-->|"POST /v1/chat/completions<br/>streamed, with tools"| T["Torch<br/>or any OpenAI-compatible server"]
  A <-->|"WS stream · /v1/audio/speech<br/>/v1/audio/turn"| S["Atlas Speech<br/>recognition · voice · turn model"]
  A <--> D[("SQLite<br/>data/atlas.db")]
```

| Part | Runs | Owns |
| --- | --- | --- |
| Browser (`web/`) | React page | Microphone capture, speech detection (Silero on WebAssembly), playback, ducking, the transcript |
| Atlas (`src/atlas/`) | One Python process | Turn decisions, speculation, replies, interruptions, tools, conversation history |
| Model server | Torch on a Jetson, or anything OpenAI-compatible | Text generation and tool calls |
| Speech service | [atlas-speech](https://github.com/skipauthenticate/atlas-speech) | Streaming recognition, synthesis, the end-of-turn model |

Each part can restart on its own. Atlas checks both providers at `/api/health`, and the page says which one is down and how to start it.

## Server modules

| Module | Responsibility |
| --- | --- |
| `app.py` | Routes: `/api/live` (WebSocket), `/api/health`, `/api/conversations`, and the built page |
| `session.py` | One conversation: the turn state machine, `Response` (one reply), speculation, interruption, history |
| `turns.py` | Pure rules: is this stretch of speech done, unfinished, a backchannel, a stop? |
| `chunker.py` | Pure: cut streamed text into speakable pieces; strip markdown |
| `llm.py` | Streamed chat completions with tool calls; prompt warm-up |
| `speech.py` | Streamed or whole recognition, turn scores, streamed synthesis |
| `tools/` | Tool registry, and the built-in tools |
| `store.py` | SQLite: conversations as the exact messages the model saw, and lists |
| `prompt.py` | The system prompt; stable across turns so the model server reuses its cache |
| `config.py` | Settings from `ATLAS_*` environment variables and `.env` |

## A turn, step by step

1. The browser streams 32 ms frames all the time while the microphone is on. Atlas keeps the last 300 ms, so the first word survives the detector's reaction time.
2. **speech.start**: Atlas opens a recognition stream and feeds it the kept audio, then every new frame. Partial text goes back to the page as you speak.
3. **speech.pause** (about 96 ms of silence): Atlas asks the recognizer for the text so far and starts a *held* reply on it. Its text and audio are produced but not sent.
4. **speech.end** (250 ms of silence): the recognizer returns the final text and Smart Turn's probability together.
5. `turns.classify` decides:
   - **done:** commit the turn. If the held reply was made from the same words, release it; else start a new one.
   - **more:** keep listening for 0.6-2 s, with a held reply ready. New speech drops it; silence releases it.
   - **stop / backchannel / empty:** see interruptions below.
6. The reply streams from the model. The chunker cuts it into pieces; a speaker task synthesizes them in order and sends audio frames tagged with the reply id.
7. Tool calls run in parallel once the reply is released. A cached filler covers the wait if nothing has been said yet.
8. The page reports playback (`playing`, `ended`, `stopped` with milliseconds played). Atlas records the reply in history when playback ends, or trims it to what was heard if it was cut off.

## Interruptions

While Atlas speaks, the browser ducks the volume on any detected speech. Atlas then decides from the words:

- a stop word, or 3+ words that are not a backchannel or our own echo: cancel at once (from partial text, before you finish)
- a backchannel, an echo, or noise: send `resume`; the page restores the volume
- anything else at speech end: cancel, then handle it as a new turn

A cancelled reply is stored as the words actually heard plus "—". A reply that made no sound before you spoke again is withdrawn, and your two stretches become one turn.

## Unprompted speech

A finished timer queues an announcement. It plays once nothing is being said or heard, and is stored as an assistant message.

## Storage

`data/atlas.db` (SQLite, WAL) holds conversations (each message stored exactly as sent to the model) and lists. Microphone audio is never stored. Delete a conversation from the sidebar, or remove the file to forget everything.

## Extending

- **A tool:** add a spec to `tools/builtin.py` `specs()`: name, description, JSON-schema parameters, an async `run`, and a filler phrase if it can be slow. Return a short string; errors are returned to the model, not raised.
- **A model server:** set `ATLAS_LLM_URL`. It needs `/v1/models` and streamed `/v1/chat/completions` with function tools. Atlas sends `reasoning_effort: "none"` for quick replies and stops sending it if the server rejects it.
- **A speech service:** implement the routes in [docs/protocol.md](protocol.md#speech-service). The streaming route and `/v1/audio/turn` are optional; without them Atlas recognizes whole stretches and decides from the words alone.
