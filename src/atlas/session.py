"""One live conversation: hear the user, decide when they are done, reply in speech, yield when cut off.

The browser detects speech and streams microphone audio; the session owns every decision.
A stretch of speech ends at a short pause. The transcript and the turn model then say
whether the user is done (reply now), mid-thought (wait, while a reply is prepared in the
background), backchanneling over our reply (keep talking) or asking us to stop.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import struct
import time
from collections import deque
from collections.abc import Awaitable, Callable

from . import turns
from .chunker import Chunker
from .llm import ChatModel, ProviderError
from .prompt import system_prompt
from .speech import INPUT_RATE, OUTPUT_RATE, Recognition, Speech
from .store import Store
from .tools import Tool, call

log = logging.getLogger("atlas.session")

PREROLL_MS = 300  # audio kept from before the browser's speech start, so first words survive
MAX_TOOL_ROUNDS = 4
SHORT_REPLY_WORDS = 2  # a reply cut within this many words was not really heard


def now_ms() -> float:
    return time.monotonic() * 1000


class Services:
    """What every session shares: providers, storage, tools and cached phrases."""

    def __init__(
        self, llm: ChatModel, speech: Speech, store: Store, tools: dict[str, Tool], home: str = ""
    ) -> None:
        self.llm, self.speech, self.store, self.tools, self.home = llm, speech, store, tools, home
        self.phrases: dict[str, bytes] = {}

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    async def phrase(self, text: str) -> bytes:
        """Fillers are synthesized once and replayed instantly."""
        if text not in self.phrases:
            self.phrases[text] = b"".join([pcm async for pcm in self.speech.say(text)])
        return self.phrases[text]


class Response:
    """One assistant reply: text from the model, spoken piece by piece."""

    def __init__(
        self,
        session: Session,
        rid: int,
        user_text: str | None,
        *,
        held: bool,
        fixed: str | None = None,
        speak: bool = True,
        started: float | None = None,
    ):
        self.s, self.id, self.user_text, self.fixed, self.speak = (
            session,
            rid,
            user_text,
            fixed,
            speak,
        )
        self.held = held  # speculative: prepared quietly, sent only once adopted
        self.adopted = asyncio.Event()
        if not held:
            self.adopted.set()
        self.outbox: list[tuple[str, object]] = []
        self.pieces: asyncio.Queue[tuple[str, bool] | None] = asyncio.Queue()
        self.spoken: list[list] = []  # [text, samples, filler] per piece, in order
        self.produced: list[dict] = []  # messages this reply adds to the conversation
        self.queued_speech = False
        self.interrupted = False
        self.retracted = False  # withdrawn before a sound played: as if never started
        # Playback, as the browser reports it.
        self.played_ms, self.played_at, self.playing = 0.0, 0.0, False
        self.audio_done = asyncio.Event()
        self.t0 = started or now_ms()
        self.marks: dict[str, float] = {}
        self.task = asyncio.create_task(self._run())

    # Sending: held replies keep everything in an outbox until adopted.
    async def emit(self, event: dict) -> None:
        if self.held:
            self.outbox.append(("json", event))
        else:
            await self.s.send(event)

    async def emit_audio(self, pcm: bytes) -> None:
        if self.held:
            self.outbox.append(("audio", pcm))
        else:
            await self.s.send_audio(self.id, pcm)

    async def adopt(self, started: float) -> None:
        self.held, self.t0 = False, started
        self.mark("adopted")
        self.adopted.set()
        for kind, item in self.outbox:
            if kind == "json":
                await self.s.send(item)
            else:
                await self.s.send_audio(self.id, item)
        self.outbox.clear()

    def mark(self, name: str, at: float | None = None) -> None:
        if name not in self.marks:
            self.marks[name] = at or now_ms()

    def timings(self) -> dict[str, int]:
        """Milliseconds from the end of the user's speech; negative means it happened earlier."""
        return {k: round(v - self.t0) for k, v in self.marks.items()}

    def heard(self) -> str:
        """The part of the reply the user heard, from the browser's playback position."""
        played = self.played_ms + ((now_ms() - self.played_at) if self.playing else 0)
        left = played * OUTPUT_RATE / 1000
        out = []
        for text, samples, filler in self.spoken:
            if left <= 0:
                break
            if left >= samples:
                part = text
            else:  # spread characters evenly over the piece's audio; stop at a word boundary
                part = text[: int(len(text) * left / max(samples, 1))].rsplit(" ", 1)[0]
            if not filler and part:
                out.append(part)
            left -= samples
        return " ".join(out)

    async def _run(self) -> None:
        speaker = asyncio.create_task(self._speaker())
        try:
            await self.emit({"type": "assistant.start", "id": self.id})
            if self.fixed:
                await self.emit({"type": "assistant.delta", "id": self.id, "text": self.fixed})
                self._say(self.fixed)
                self.produced.append({"role": "assistant", "content": self.fixed})
            else:
                await self._generate()
            self.pieces.put_nowait(None)
            await speaker
            await self.emit({"type": "assistant.done", "id": self.id, "marks": self.timings()})
            if self.queued_speech:
                # Interruptions can land until the last sample plays.
                total = sum(p[1] for p in self.spoken) / OUTPUT_RATE
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.audio_done.wait(), total + 3)
        except ProviderError as error:
            await self.s.send({"type": "error", "id": self.id, "message": str(error)})
        except asyncio.CancelledError:
            pass
        finally:
            speaker.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await speaker
            self.s.finalize(self)

    def _say(self, text: str, filler: bool = False) -> None:
        if self.speak:
            self.queued_speech = True
            self.pieces.put_nowait((text, filler))

    async def _generate(self) -> None:
        s = self.s
        messages = s.history + (
            [{"role": "user", "content": self.user_text}] if self.user_text else []
        )
        for _ in range(MAX_TOOL_ROUNDS):
            chunker, text, calls = Chunker(), "", []
            async for delta in s.services.llm.stream(
                messages + self.produced, s.services.schemas()
            ):
                if delta.text:
                    self.mark("first_token")
                    text += delta.text
                    await self.emit({"type": "assistant.delta", "id": self.id, "text": delta.text})
                    for piece in chunker.push(delta.text):
                        self._say(piece)
                calls += delta.calls
            for piece in chunker.flush():
                self._say(piece)
            if not calls:
                self.produced.append({"role": "assistant", "content": text})
                return
            self.produced.append(
                {
                    "role": "assistant",
                    "content": text or None,
                    "tool_calls": [c.as_message() for c in calls],
                }
            )
            fillers = [s.services.tools[c.name].filler for c in calls if c.name in s.services.tools]
            if not self.queued_speech and any(fillers):
                self._say(next(f for f in fillers if f), filler=True)
            # Tools change things (timers, lists), so a speculative reply waits to be adopted.
            await self.adopted.wait()
            for c in calls:
                await self.emit(
                    {
                        "type": "tool.call",
                        "id": self.id,
                        "call": c.id,
                        "name": c.name,
                        "arguments": c.arguments,
                    }
                )
            results = await asyncio.gather(
                *(call(s.services.tools, c.name, c.arguments) for c in calls)
            )
            for c, result in zip(calls, results, strict=True):
                self.produced.append({"role": "tool", "tool_call_id": c.id, "content": result})
                await self.emit(
                    {"type": "tool.result", "id": self.id, "call": c.id, "result": result}
                )
        self.produced.append({"role": "assistant", "content": "Sorry, I couldn't finish that."})

    async def _speaker(self) -> None:
        while (item := await self.pieces.get()) is not None:
            text, filler = item
            self.mark("first_piece")
            entry = [text, 0, filler]
            self.spoken.append(entry)
            if filler:
                stream = _once(await self.s.services.phrase(text))
            else:
                stream = self.s.services.speech.say(text)
            async for pcm in stream:
                self.mark("first_audio")
                entry[1] += len(pcm) // 2
                await self.emit_audio(pcm)


async def _once(pcm: bytes):
    yield pcm


class Session:
    def __init__(
        self,
        services: Services,
        send: Callable[[dict], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        conversation: str | None,
    ) -> None:
        self.services = services
        self._send, self._send_bytes = send, send_bytes
        self._lock = asyncio.Lock()
        self.conversation = conversation
        stored = services.store.messages(conversation) if conversation else []
        self.history: list[dict] = [system_prompt(services.home), *stored]
        self.preroll: deque[bytes] = deque()
        self.preroll_bytes = 0
        self.recognition: Recognition | None = None
        self.segments: list[str] = []  # what the user said this turn, stretch by stretch
        self.wait: asyncio.Task | None = None  # waiting for more after a mid-thought pause
        self.response: Response | None = None  # the reply being sent
        self.speculative: Response | None = None  # a reply prepared during a pause
        self.overlap = False  # the user started talking over our reply
        self.pausing = False  # silence began; the browser hasn't called it the end yet
        self.announcements: deque[str] = deque()
        self.next_id = 1
        self.speech_end_at = 0.0
        self.closed = False

    # Transport ---------------------------------------------------------------
    async def send(self, event: dict) -> None:
        if not self.closed:
            async with self._lock:
                with contextlib.suppress(Exception):
                    await self._send(event)

    async def send_audio(self, rid: int, pcm: bytes) -> None:
        if not self.closed:
            async with self._lock:
                with contextlib.suppress(Exception):
                    await self._send_bytes(struct.pack("<I", rid) + pcm)

    async def start(self) -> None:
        await self.send(
            {
                "type": "ready",
                "conversation": self.conversation,
                "sample_rate": OUTPUT_RATE,
                "input_rate": INPUT_RATE,
                "messages": [m for m in self.history[1:]],
            }
        )
        # Read the system prompt and tools now so the first reply starts sooner.
        with contextlib.suppress(ProviderError):
            await self.services.llm.warm(self.history, self.services.schemas())

    async def close(self) -> None:
        self.closed = True
        for task in (self.wait,):
            if task:
                task.cancel()
        for r in (self.response, self.speculative):
            if r:
                r.task.cancel()
        if self.recognition:
            await self.recognition.close()

    @property
    def speaking(self) -> bool:
        r = self.response
        return bool(r and not r.held and r.queued_speech and not r.audio_done.is_set())

    # Microphone --------------------------------------------------------------
    def on_audio(self, pcm: bytes) -> None:
        if self.recognition:
            self.recognition.feed(pcm)
            return
        self.preroll.append(pcm)
        self.preroll_bytes += len(pcm)
        while self.preroll_bytes > INPUT_RATE * 2 * PREROLL_MS // 1000:
            self.preroll_bytes -= len(self.preroll.popleft())

    async def on_speech_start(self) -> None:
        if self.wait:  # they kept going after a pause
            self.wait.cancel()
            self.wait = None
        await self._drop_speculative()
        r = self.response
        if r and r.user_text and not r.playing and not r.played_ms and not r.fixed:
            # They kept talking before hearing a sound of the reply: take it back and
            # treat everything as one turn.
            r.retracted = True
            self.segments = [r.user_text, *self.segments]
            await self.send({"type": "assistant.cancel", "id": r.id, "retracted": True})
            r.task.cancel()
        self.overlap = self.speaking
        if self.recognition is None:
            self.recognition = self.services.speech.listen(self._on_partial)
            for pcm in self.preroll:
                self.recognition.feed(pcm)
            self.preroll.clear()
            self.preroll_bytes = 0

    async def on_speech_pause(self) -> None:
        """The first ~100 ms of silence: get the words so far and start a reply on them."""
        if self.recognition and not self.overlap and not self.speaking:
            self.pausing = True
            self.recognition.flush()

    async def on_speech_resume(self) -> None:
        self.pausing = False
        await self._drop_speculative()

    def _echo(self, text: str) -> bool:
        """Our own voice leaking back through the microphone, past the browser's echo canceller."""
        r = self.response
        heard = turns.words(text).split()
        if not r or not heard:
            return False
        ours = set(turns.words(" ".join(p[0] for p in r.spoken[-3:])).split())
        return sum(w in ours for w in heard) >= 0.8 * len(heard)

    def _on_partial(self, text: str, flushed: bool = False) -> None:
        full = " ".join([*self.segments, text])
        asyncio.create_task(self.send({"type": "user.partial", "text": full}))
        if flushed and self.pausing and self.speculative is None:
            if turns.classify(full, None, assistant_speaking=False) in (
                turns.Turn.DONE,
                turns.Turn.MORE,
            ):
                # If this pause ends the turn, the reply is already on its way.
                self.speculative = self._respond(full, held=True, started=now_ms())
        # Barge in on clear speech without waiting for the pause: a stop word, or a few real words.
        if (
            self.overlap
            and self.response
            and not self._echo(text)
            and (
                turns.is_stop(text)
                or (len(turns.words(text).split()) >= 3 and not turns.is_backchannel(text))
            )
        ):
            self.overlap = False
            asyncio.create_task(self.interrupt())

    async def on_speech_end(self) -> None:
        self.speech_end_at = now_ms()
        self.pausing = False
        rec, self.recognition = self.recognition, None
        if rec is None:
            return
        try:
            text, probability = await rec.finish()
        except ProviderError as error:
            await self.send({"type": "error", "message": str(error)})
            return
        transcribed = now_ms()
        over_us = self.overlap and self.speaking
        self.overlap = False
        kind = turns.classify(
            " ".join([*self.segments, text]), probability, assistant_speaking=False
        )
        if over_us:
            kind = turns.classify(text, probability, assistant_speaking=True)
            echo = kind is not turns.Turn.STOP and self._echo(text)
            if kind in (turns.Turn.BACKCHANNEL, turns.Turn.EMPTY) or echo:
                await self.send({"type": "resume", "heard": text})
                return
        if kind is turns.Turn.STOP:
            await self.send({"type": "user.final", "text": text, "kind": "stop"})
            await self.interrupt()
            return
        if kind is turns.Turn.EMPTY:
            await self.send({"type": "user.partial", "text": " ".join(self.segments)})
            if self.segments and not self.wait:
                self._wait_then_commit(turns.wait_ms(None))
            return
        if self.response:  # anything else said over a reply takes the floor
            await self.interrupt()
        self.segments.append(text)
        full = " ".join(self.segments)
        log.info(
            "speech end: %r p=%s -> %s (%.0f ms)",
            text,
            probability,
            kind.value,
            transcribed - self.speech_end_at,
        )
        marks = {"transcribed": transcribed}
        if kind is turns.Turn.DONE:
            await self.commit(full, started=self.speech_end_at, marks=marks)
        else:
            await self.send({"type": "user.partial", "text": full, "waiting": True})
            # Prepare the likely reply now; it goes out at once if they stay quiet.
            if not self._speculating(full):
                await self._drop_speculative()
                self.speculative = self._respond(full, held=True, started=self.speech_end_at)
            self.speculative.mark("transcribed", transcribed)
            self._wait_then_commit(turns.wait_ms(probability))

    def _wait_then_commit(self, ms: int) -> None:
        async def later() -> None:
            await asyncio.sleep(ms / 1000)
            self.wait = None
            await self.commit(" ".join(self.segments), started=self.speech_end_at)

        self.wait = asyncio.create_task(later())

    # Turns -------------------------------------------------------------------
    async def on_text(self, text: str, speak: bool) -> None:
        await self.interrupt()
        await self.commit(text.strip()[:4000], started=now_ms(), speak=speak)

    async def commit(
        self, text: str, *, started: float, speak: bool = True, marks: dict | None = None
    ) -> None:
        self.segments = []
        if self.wait:
            self.wait.cancel()
            self.wait = None
        if not turns.words(text):
            return
        await self.send({"type": "user.final", "text": text})
        same = self._speculating(text)
        spec, self.speculative = self.speculative, None
        if spec and same and speak:
            self.response = spec
            await spec.adopt(started)
        else:
            if spec:
                spec.task.cancel()
            self.response = self._respond(text, held=False, started=started, speak=speak)
        for name, at in (marks or {}).items():
            self.response.mark(name, at)

    def _respond(
        self,
        text: str | None,
        *,
        held: bool,
        started: float,
        speak: bool = True,
        fixed: str | None = None,
    ) -> Response:
        rid, self.next_id = self.next_id, self.next_id + 1
        return Response(self, rid, text, held=held, fixed=fixed, speak=speak, started=started)

    async def interrupt(self) -> None:
        """Stop the current reply; keep what the user heard of it."""
        r = self.response
        if r is None:
            return
        r.interrupted = True
        await self.send({"type": "assistant.cancel", "id": r.id})
        r.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await r.task

    def _speculating(self, text: str) -> bool:
        spec = self.speculative
        return bool(spec and turns.words(spec.user_text or "") == turns.words(text))

    async def _drop_speculative(self) -> None:
        spec, self.speculative = self.speculative, None
        if spec:
            spec.task.cancel()

    def on_playback(self, rid: int, state: str, played_ms: float) -> None:
        r = self.response
        if r is None or r.id != rid:
            return
        r.played_ms, r.played_at, r.playing = played_ms, now_ms(), state == "playing"
        if state in ("ended", "stopped"):
            r.audio_done.set()

    def finalize(self, r: Response) -> None:
        """A reply ended or was cut: record what the user actually got."""
        if self.response is r:
            self.response = None
        if r.held or r.retracted:
            return  # never heard: forget it
        produced = list(r.produced)
        if r.interrupted:
            while produced and produced[-1]["role"] == "assistant":
                produced.pop()  # replaced by what was heard
            if produced and produced[-1].get("tool_calls"):
                produced.pop()  # calls without results
            heard = r.heard()
            produced.append({"role": "assistant", "content": f"{heard} —".strip()})
            asyncio.create_task(self.send({"type": "assistant.heard", "id": r.id, "text": heard}))
        messages = ([{"role": "user", "content": r.user_text}] if r.user_text else []) + produced
        if not messages:
            return
        self.history += messages
        first = self.conversation is None
        self.conversation = self.services.store.append(self.conversation, messages)
        if first:
            asyncio.create_task(self.send({"type": "conversation", "id": self.conversation}))
        self._announce_next()

    # Things Atlas says unprompted (timers) ------------------------------------
    def announce(self, text: str) -> None:
        self.announcements.append(text)
        self._announce_next()

    def _announce_next(self) -> None:
        if self.announcements and not self.response and not self.recognition and not self.segments:
            self.response = self._respond(
                None, held=False, started=now_ms(), fixed=self.announcements.popleft()
            )
