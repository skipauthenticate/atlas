# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Three audiences, in this order (confirmed 2026-12-10):
1. The owner, hands-free at home: Atlas is left open on a laptop or spare screen, spoken to from across the room, glanced at rather than read.
2. People trying Atlas to see how fast a local model (Torch) can hold a spoken conversation. The first call is the demo.
3. Developers evaluating the harness, who need latency and tool activity to be inspectable.

## Product Purpose

A voice assistant you talk to like a person: pause mid-thought, say "mm-hmm", cut in. Atlas runs no models; it drives a chat model server and a speech service and owns turn-taking, interruptions, tools and history. Success: the conversation feels natural and immediate, and the screen confirms what was heard and said without demanding attention.

## Positioning

End-of-speech to first audio around 400 ms on a self-hosted model, with interruptions that keep only what the listener actually heard. All models run on hardware the owner controls.

## Operating Context

A call is the primary activity. The screen is seen from a distance, often while doing something else. During a call the screen centers on the words: live captions of both sides, large and readable, like subtitles (confirmed). Typing is a fallback. History, timers, lists and latency are secondary and must not crowd the call.

## Capabilities and Constraints

- Call: start/end, mute, push to talk, stop Atlas speaking, talk over Atlas to interrupt; live partial transcript of the user; cut-off replies keep only the heard part.
- States: off, starting, listening, hearing, waiting (mid-thought pause), thinking, speaking.
- Tools: time, weather, calculator, units, timers (announce when done), lists, optional web search.
- Conversation history (SQLite), typed messages with or without speech, per-turn latency marks.
- Keyboard: C call, M mute, hold Space push-to-talk, Esc stop, / type.
- Web app: Vite + React + TypeScript, CSS modules, served as static files by the Python server. Protocol in docs/protocol.md must not change for UI work.
- Microphone needs localhost or HTTPS.

## Brand Commitments

Name: Atlas. No other committed assets. The previous visual design (warm paper, serif transcript, contour texture, teal/vermilion, sidebar + side panel + bottom dock) was rejected in full: look, density, chat-app feel and call flow.

## Evidence on Hand

Measured latency: 411 ms median end of speech to first reply audio (9 questions), 581 ms without pause speculation. No users, testimonials or press; do not invent any.

## Product Principles

1. The call is the product: everything else waits until asked for.
2. The words carry the state: what was heard, what is being said, what was cut.
3. Readable from across the room.
4. Show speed honestly: latency is visible on demand, never decorative.
5. Never a chat app: no message bubbles, no log-first layout.

## Accessibility & Inclusion

WCAG AA contrast, full keyboard control, screen-reader live region for state and captions, prefers-reduced-motion respected.
