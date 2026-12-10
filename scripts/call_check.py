"""Speak questions into a running Atlas the way the browser does, and time each reply.

Questions are synthesized by the speech service, streamed in 32 ms frames with the same
speech events the browser sends, and timed from the end of speech to the first reply audio.

    python scripts/call_check.py "What is the capital of Japan?" "How many people live there?"
"""

from __future__ import annotations

import argparse
import array
import asyncio
import io
import json
import statistics
import time
import wave

import httpx
import websockets

FRAME = 512  # samples at 16 kHz
PAUSE_FRAMES, END_FRAMES = 3, 8  # the browser reports a pause at ~96 ms and the end at ~250 ms


def to_16k(wav_bytes: bytes) -> bytes:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        rate, pcm = w.getframerate(), array.array("h", w.readframes(w.getnframes()))
    n = len(pcm) * 16000 // rate
    step = rate / 16000
    out = array.array("h", (pcm[min(int(i * step), len(pcm) - 1)] for i in range(n)))
    return out.tobytes()


async def turn(ws, pcm: bytes, inbox: asyncio.Queue, pause: bool) -> tuple[float, str]:
    silence = bytes(FRAME * 2)

    async def frames(data: bytes) -> None:
        for i in range(0, len(data), FRAME * 2):
            await ws.send(data[i : i + FRAME * 2])
            await asyncio.sleep(0.032)

    await frames(silence * 5)
    await ws.send(json.dumps({"type": "speech.start"}))
    await frames(pcm)
    await frames(silence * PAUSE_FRAMES)
    if pause:
        await ws.send(json.dumps({"type": "speech.pause"}))
    await frames(silence * (END_FRAMES - PAUSE_FRAMES))
    ended = time.perf_counter()
    await ws.send(json.dumps({"type": "speech.end"}))
    first, reply = None, ""
    while True:
        m = await asyncio.wait_for(inbox.get(), 30)
        if isinstance(m, bytes):
            first = first or time.perf_counter() - ended
        elif m["type"] == "assistant.delta":
            reply += m["text"]
        elif m["type"] == "error":
            raise RuntimeError(m["message"])
        elif m["type"] == "assistant.done":
            await ws.send(
                json.dumps({"type": "playback", "id": m["id"], "state": "ended", "played_ms": 1e7})
            )
            return (first or 0) * 1000, reply


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--atlas", default="ws://127.0.0.1:8787/api/live")
    parser.add_argument("--speech", default="http://127.0.0.1:8091")
    parser.add_argument("--no-pause", action="store_true", help="skip the early pause event")
    args = parser.parse_args()
    async with httpx.AsyncClient(timeout=30) as http:
        clips = [
            to_16k((await http.post(f"{args.speech}/v1/audio/speech", json={"input": q})).content)
            for q in args.questions
        ]
    async with websockets.connect(args.atlas, max_size=1 << 22) as ws:
        inbox: asyncio.Queue = asyncio.Queue()

        async def read() -> None:
            async for m in ws:
                inbox.put_nowait(m if isinstance(m, bytes) else json.loads(m))

        reader = asyncio.create_task(read())
        await asyncio.sleep(1.5)  # let Atlas read the system prompt once
        times = []
        for q, pcm in zip(args.questions, clips, strict=True):
            ms, reply = await turn(ws, pcm, inbox, not args.no_pause)
            times.append(ms)
            print(f"{ms:6.0f} ms  {q}  ->  {reply[:70]}")
            await asyncio.sleep(0.5)
        reader.cancel()
    print(
        f"median {statistics.median(times):.0f} ms over {len(times)} turns, from end of speech to first reply audio"
    )


if __name__ == "__main__":
    asyncio.run(main())
