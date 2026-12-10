# Changelog

All notable changes to Atlas are listed here. Versions follow [Semantic Versioning](https://semver.org).

## Unreleased

## 1.0.0

A rebuild from the ground up. Atlas is now a harness: it runs no models, and connects to a chat model server (Torch by default) and the separate [Atlas Speech](https://github.com/skipauthenticate/atlas-speech) service.

### Added

- Turn-taking from three signals: speech detection in the browser, the words, and the Smart Turn model. Atlas waits through mid-thought pauses and replies at once when you're done.
- Replies start during the pause that ends your speech, and go out the moment the pause confirms the end. Median time from end of speech to first reply audio: 411 ms on the reference setup, 581 ms without.
- Interruptions: Atlas lowers its voice the instant you speak, stops on "stop" or on real words, keeps going on "mm-hmm", ignores its own echo, and remembers only the part of a reply you heard.
- Tools: time, weather, calculator, unit conversion, timers that speak up when they finish, and lists kept between conversations. Optional web search (Brave or SearXNG).
- A new web app built on the original Atlas studio look: one dark stage with the conversation set large beside the orange sphere, words you cut off shown struck through, timers and changed lists that appear only while they matter, per-reply timing, history in a drawer, light and dark themes, keyboard control.
- `atlas check` tests both provider connections; `scripts/call_check.py` measures reply latency.

### Removed

- The speech service moved to its own repository, [atlas-speech](https://github.com/skipauthenticate/atlas-speech).
- Recording upload, speaker labels, recording notes and the recording worker. They will return as a separate feature built on the same harness.
- Model installers, benchmark tooling for model selection, ambient capture and coaching.

### Upgrading from 0.2

Stop the old service. Install Atlas and Atlas Speech as described in the README. `ATLAS_TORCH_BASE_URL` is now `ATLAS_LLM_URL` and `ATLAS_AUDIO_BASE_URL` is now `ATLAS_SPEECH_URL` (without `/v1`). Conversations from 0.2 are not imported.
