"""Talk to the speech service: recognition (streamed or whole), turn scoring, synthesis."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import wave
from collections.abc import AsyncIterator, Callable

import httpx
import websockets

from .config import Settings
from .llm import ProviderError

FLUSH = b""  # queued in place of audio: ask the recognizer for the text so far
INPUT_RATE = 16000  # the browser sends 16 kHz mono PCM16
OUTPUT_RATE = 24000  # Phonon and Kitten speak 24 kHz mono PCM16


def wav(pcm: bytes, rate: int = INPUT_RATE) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes(pcm)
    return out.getvalue()


class Speech:
    def __init__(self, settings: Settings, http: httpx.AsyncClient) -> None:
        self.url = settings.speech_url
        self.voice = settings.voice
        self.http = http
        self.headers = (
            {"Authorization": f"Bearer {settings.speech_key}"} if settings.speech_key else {}
        )
        self.features = {"streaming": False, "turn": False}

    async def health(self) -> dict:
        try:
            response = await self.http.get(f"{self.url}/health", headers=self.headers, timeout=3)
            response.raise_for_status()
            info = response.json()
        except (httpx.HTTPError, ValueError):
            return {"ok": False, "url": self.url, "error": f"No speech service at {self.url}."}
        self.features = {"streaming": bool(info.get("streaming")), "turn": bool(info.get("turn"))}
        return {"ok": True, "url": self.url, **info}

    def listen(self, on_partial: Callable[[str, bool], None]) -> Recognition:
        if self.features["streaming"]:
            return StreamedRecognition(self, on_partial)
        return Recognition(self, on_partial)

    async def transcribe(self, pcm: bytes) -> str:
        response = await self._post(
            "/v1/audio/transcriptions", content=wav(pcm), headers={"Content-Type": "audio/wav"}
        )
        return response.json().get("text", "").strip()

    async def turn(self, pcm: bytes) -> float | None:
        if not self.features["turn"]:
            return None
        try:
            response = await self._post(
                "/v1/audio/turn",
                content=wav(pcm[-8 * INPUT_RATE * 2 :]),
                headers={"Content-Type": "audio/wav"},
            )
            return response.json().get("probability")
        except ProviderError:
            return None  # transcript cues still decide

    async def say(self, text: str) -> AsyncIterator[bytes]:
        body = {"input": text, "response_format": "pcm", "voice": self.voice}
        try:
            async with self.http.stream(
                "POST",
                f"{self.url}/v1/audio/speech",
                json=body,
                headers=self.headers,
                timeout=httpx.Timeout(30, connect=3),
            ) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode(errors="replace")[:200]
                    raise ProviderError(f"The speech service could not say that: {detail}")
                carry = b""
                async for block in response.aiter_bytes():
                    block, carry = carry + block, b""
                    if len(block) % 2:  # keep samples whole across network blocks
                        block, carry = block[:-1], block[-1:]
                    if block:
                        yield block
        except httpx.HTTPError as error:
            raise ProviderError(f"Lost the speech service at {self.url}.") from error

    async def _post(self, path: str, **kwargs) -> httpx.Response:
        try:
            response = await self.http.post(
                f"{self.url}{path}",
                headers={**self.headers, **kwargs.pop("headers", {})},
                timeout=15,
                **kwargs,
            )
            response.raise_for_status()
            return response
        except httpx.HTTPError as error:
            raise ProviderError(f"The speech service failed at {path}.") from error


class Recognition:
    """One stretch of speech, recognized whole when it ends."""

    def __init__(self, speech: Speech, on_partial: Callable[[str, bool], None]) -> None:
        self.speech = speech
        self.on_partial = on_partial
        self.audio = bytearray()

    def feed(self, pcm: bytes) -> None:
        self.audio += pcm

    def flush(self) -> None:
        """Ask for the text so far; it arrives as a flushed partial. Whole recognition can't."""

    async def finish(self) -> tuple[str, float | None]:
        pcm = bytes(self.audio)
        if len(pcm) < INPUT_RATE // 5:  # under 100 ms: nothing to recognize
            return "", None
        text, probability = await asyncio.gather(self.speech.transcribe(pcm), self.speech.turn(pcm))
        return text, probability

    async def close(self) -> None:
        pass


class StreamedRecognition(Recognition):
    """Recognized while it is spoken: partial text arrives before the speaker stops."""

    def __init__(self, speech: Speech, on_partial: Callable[[str, bool], None]) -> None:
        super().__init__(speech, on_partial)
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.final: asyncio.Future = asyncio.get_running_loop().create_future()
        self.task = asyncio.create_task(self._run())

    def feed(self, pcm: bytes) -> None:
        super().feed(pcm)
        self.queue.put_nowait(pcm)

    def flush(self) -> None:
        self.queue.put_nowait(FLUSH)

    async def finish(self) -> tuple[str, float | None]:
        if len(self.audio) < INPUT_RATE // 5:
            await self.close()
            return "", None
        self.queue.put_nowait(None)
        try:
            return await asyncio.wait_for(asyncio.shield(self.final), 10)
        except (TimeoutError, ProviderError, websockets.WebSocketException, OSError):
            # The stream failed; the whole recording can still be recognized.
            await self.close()
            return await Recognition.finish(self)

    async def close(self) -> None:
        self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self.task

    async def _run(self) -> None:
        url = self.speech.url.replace("http", "ws", 1) + "/v1/audio/transcriptions/stream"
        try:
            async with websockets.connect(
                url, additional_headers=self.speech.headers, open_timeout=3, max_size=2**20
            ) as socket:
                await socket.send(json.dumps({"type": "start", "sample_rate": INPUT_RATE}))
                reader = asyncio.create_task(self._read(socket))
                while (block := await self.queue.get()) is not None:
                    await socket.send(block if block else json.dumps({"type": "flush"}))
                await socket.send(json.dumps({"type": "finish"}))
                await reader
        except Exception as error:  # noqa: BLE001 - any failure falls back to whole recognition
            if not self.final.done():
                self.final.set_exception(ProviderError(str(error) or "stream failed"))
                self.final.exception()  # mark retrieved

    async def _read(self, socket) -> None:
        async for message in socket:
            event = json.loads(message)
            if event.get("type") == "partial":
                self.on_partial(event.get("text", ""), bool(event.get("flushed")))
            elif event.get("type") == "final":
                self.final.set_result(
                    (event.get("text", "").strip(), event.get("turn_probability"))
                )
                return
        raise ProviderError("The speech stream closed early.")
