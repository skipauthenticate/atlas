# Protocols

## Browser ↔ Atlas: `/api/live`

One WebSocket per open page. Add `?conversation=ID` to continue a stored conversation. A page from another origin is refused.

**Audio.** Binary frames. Up: mono PCM16 at 16 kHz, any frame size (the page sends 512 samples). Down: a 4-byte little-endian reply id, then mono PCM16 at 24 kHz. Audio with an id the page has cancelled is dropped.

### Page → Atlas

| Event | Fields | When |
| --- | --- | --- |
| `speech.start` | | The detector heard speech |
| `speech.pause` | | ~96 ms of silence after real speech |
| `speech.resume` | | Speech again before the pause became an end |
| `speech.end` | | 250 ms of silence: this stretch is over |
| `text` | `text`, `speak` | A typed message; `speak: false` for a text-only reply |
| `interrupt` | | Stop the current reply (Esc, the stop button, ending the call) |
| `playback` | `id`, `state` (`playing`, `ended`, `stopped`), `played_ms` | Every 250 ms while a reply plays, and when it ends or is stopped |

### Atlas → page

| Event | Fields | Meaning |
| --- | --- | --- |
| `ready` | `conversation`, `sample_rate`, `input_rate`, `messages` | Session open; `messages` is the stored history |
| `state` | `lists`, `timers` | Lists or timers changed (sent to every open page) |
| `conversation` | `id` | The conversation was saved for the first time |
| `user.partial` | `text`, `waiting?` | Words so far; `waiting: true` means Atlas thinks you aren't done |
| `user.final` | `text`, `kind?` | The turn as committed; `kind: "stop"` for a stop request |
| `resume` | `heard` | What you said over Atlas was not an interruption; restore the volume |
| `assistant.start` | `id` | A reply begins |
| `assistant.delta` | `id`, `text` | More reply text |
| `tool.call` | `id`, `call`, `name`, `arguments` | A tool started |
| `tool.result` | `id`, `call`, `result` | A tool finished |
| `assistant.done` | `id`, `marks` | All text and audio sent. `marks` are ms from the end of your speech: `transcribed`, `adopted`, `first_token`, `first_piece`, `first_audio`. Negative means the stage finished before you stopped talking. |
| `assistant.cancel` | `id`, `retracted?` | Stop playing this reply; `retracted` means it is withdrawn entirely |
| `assistant.heard` | `id`, `text` | After a cut: the part you heard, which is what the conversation keeps |
| `error` | `message`, `id?` | A provider failed; the text says what to do |

### REST

| Route | Returns |
| --- | --- |
| `GET /api/health` | `version`, `ok`, `llm` and `speech` status with URLs, and the tool names |
| `GET /api/conversations` | `[{id, title, updated}]`, newest first |
| `GET /api/conversations/{id}` | `{id, messages}` |
| `DELETE /api/conversations/{id}` | 204 |

## Atlas → model server

OpenAI chat completions, streamed: `model`, `messages`, `stream: true`, `max_tokens`, `temperature`, `tools` (function tools), and `reasoning_effort: "none"`. Tool calls may arrive whole (as Torch sends them) or in fragments; Atlas accepts both. A one-token request at session start warms the server's prompt cache.

## Speech service

| Route | Required | Contract |
| --- | --- | --- |
| `GET /health` | yes | JSON; `streaming: true` and `turn: true` turn on the optional routes |
| `POST /v1/audio/speech` | yes | `{"input", "response_format": "pcm", "voice"}` → streamed 24 kHz mono PCM16 |
| `POST /v1/audio/transcriptions` | yes | WAV body → `{"text"}` |
| `POST /v1/audio/turn` | no | WAV body → `{"probability"}` that the speaker finished |
| `WS /v1/audio/transcriptions/stream` | no | `{"type":"start","sample_rate":16000}`, PCM16 blocks, `{"type":"flush"}` any time, `{"type":"finish"}` → `partial` events (`flushed: true` after a flush), then `{"type":"final","text","turn_probability"}` |
