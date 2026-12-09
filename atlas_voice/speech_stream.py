"""Speak completed phrases while the chat server is still generating text."""

from __future__ import annotations

import asyncio
import io
import re
import time
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import ExitStack
from pathlib import Path

import httpx

from .config import Settings
from .model_client import model_headers
from .realtime import audio_delta_payload

# Wait for whitespace after punctuation to keep decimals and partial words together.
_BOUNDARY = re.compile(r"[.!?](?:[\"'”’)]*)\s+|\n+")


class SpeechStream:
    def __init__(
        self,
        settings: Settings,
        path: Path,
        started: float,
        emit: Callable[..., Awaitable[None]],
        *,
        pcm: bool = False,
    ):
        self.settings = settings
        self.path = path
        self.started = started
        self.emit = emit
        self.media_type = "audio/pcm" if pcm else "audio/wav"
        self.pending = ""
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.task: asyncio.Task | None = None
        self.first_audio_ms: int | None = None
        self.synthesis_ms = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    def feed(self, delta: str) -> None:
        self.pending += delta
        while self.pending:
            boundary = _BOUNDARY.search(self.pending)
            if boundary and boundary.end() <= 160:
                stop = boundary.end()
            elif len(self.pending) >= 160:
                stop = self.pending.rfind(" ", 0, 160) + 1 or 160
            else:
                break
            self._enqueue(self.pending[:stop])
            self.pending = self.pending[stop:]

    def _enqueue(self, text: str) -> None:
        if any(c.isalnum() for c in text):
            if self.task is None:
                self.task = asyncio.create_task(self._speak())
            self.queue.put_nowait(text.strip())

    async def finish(self) -> Path | None:
        self._enqueue(self.pending)
        self.pending = ""
        if self.task is None:
            return None
        self.queue.put_nowait(None)
        await self.task
        return self.path

    async def _chunks(
        self, client: httpx.AsyncClient, text: str
    ) -> AsyncIterator[tuple[bytes, bytes, tuple[int, int, int]]]:
        pcm = self.media_type == "audio/pcm"
        body = {
            "input": text,
            "voice": self.settings.tts_voice,
            "model": self.settings.tts_model,
            "response_format": "pcm" if pcm else "wav",
        }
        async with client.stream("POST", self.settings.tts_base_url, json=body) as response:
            response.raise_for_status()
            if pcm:
                if response.headers.get("content-type", "").partition(";")[0] != "audio/pcm":
                    raise ValueError("The speech service did not return 24 kHz PCM audio")
                carry = b""
                async for chunk in response.aiter_bytes():
                    data = carry + chunk
                    end = len(data) - len(data) % 2
                    carry = data[end:]
                    if end:
                        yield data[:end], data[:end], (1, 2, 24000)
                if carry:
                    raise ValueError("Incomplete 16-bit audio sample")
            else:
                data = await response.aread()
                with wave.open(io.BytesIO(data)) as clip:
                    fmt = (clip.getnchannels(), clip.getsampwidth(), clip.getframerate())
                    frames = clip.readframes(clip.getnframes())
                    if frames:
                        yield data, frames, fmt

    async def _speak(self) -> None:
        settings = self.settings
        await self.emit("response.audio.started", provider="local-http", model=settings.tts_model)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".part")
        sequence = 0
        recording_format = None
        try:
            async with httpx.AsyncClient(
                timeout=settings.tts_timeout,
                trust_env=False,
                headers=model_headers(settings, settings.tts_base_url),
            ) as client:
                with ExitStack() as files:
                    while (text := await self.queue.get()) is not None:
                        before = time.monotonic()
                        first = sequence
                        async for data, frames, fmt in self._chunks(client, text):
                            if recording_format is None:
                                recording = files.enter_context(wave.open(str(part), "wb"))
                                recording.setparams((*fmt, 0, "NONE", "not compressed"))
                                recording_format = fmt
                            elif fmt != recording_format:
                                raise ValueError("The speech service changed audio format")
                            recording.writeframesraw(frames)
                            await self.emit(
                                "response.audio.delta",
                                delta=audio_delta_payload(data),
                                media_type=self.media_type,
                                sample_rate=fmt[2],
                                sequence=sequence,
                            )
                            if self.first_audio_ms is None:
                                self.first_audio_ms = round(
                                    1000 * (time.monotonic() - self.started)
                                )
                            sequence += 1
                        if sequence == first:
                            raise ValueError("The speech service returned empty audio")
                        self.synthesis_ms += round(1000 * (time.monotonic() - before))
            part.replace(self.path)
        finally:
            part.unlink(missing_ok=True)
