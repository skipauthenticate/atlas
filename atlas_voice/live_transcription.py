"""Send one microphone turn to a local streaming recognizer."""

from __future__ import annotations

import asyncio
import json

from websockets.asyncio.client import connect


class LiveTranscription:
    def __init__(self, url: str, sample_rate: int):
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=128)
        self.overflowed = False
        self.task = asyncio.create_task(self._recognize(url, sample_rate))

    def append(self, audio: bytes) -> None:
        if self.task.done():
            return
        try:
            self.queue.put_nowait(audio)
        except asyncio.QueueFull:
            # The full recording remains in the turn buffer for the HTTP recognizer.
            self.overflowed = True
            self.task.cancel()

    async def _recognize(self, url: str, sample_rate: int) -> str:
        async with connect(url, proxy=None, open_timeout=2, close_timeout=1, max_size=65536) as ws:
            await ws.send(json.dumps({"type": "start", "sample_rate": sample_rate}))
            while (audio := await self.queue.get()) is not None:
                await ws.send(audio)
            await ws.send('{"type":"finish"}')
            result = json.loads(await ws.recv())
            if result.get("type") != "final" or not isinstance(result.get("text"), str):
                raise ValueError("The recognizer returned an invalid final transcript")
            return result["text"].strip()

    async def finish(self) -> str:
        # Any transport failure leaves Atlas free to recognize the saved audio.
        if self.overflowed or self.task.cancelled():
            return ""
        try:
            if not self.task.done():
                self.queue.put_nowait(None)
            return await asyncio.wait_for(self.task, timeout=5)
        except Exception:
            return ""
        finally:
            await self.close()

    async def close(self) -> None:
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
