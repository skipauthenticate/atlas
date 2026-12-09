"""Measure end of input to the first playable reply audio through the Atlas WebSocket."""
import argparse
import asyncio
import base64
import io
import json
import math
import statistics
import sys
import time
import wave
from array import array
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import websockets

REFERENCE_RMS = 500.0  # Fixed acoustic reference for every detector, in 16-bit sample units.

def read_clip(path):
    with wave.open(str(path)) as clip:
        if clip.getnchannels() != 1 or clip.getsampwidth() != 2 or clip.getcomptype() != "NONE":
            raise ValueError(f"{path}: supply mono 16-bit PCM WAV")
        data = clip.readframes(clip.getnframes())
        if not data:
            raise ValueError(f"{path}: the WAV file is empty")
        return data, clip.getframerate()


def audible(chunk, threshold):
    samples = array("h")
    samples.frombytes(chunk)
    if sys.byteorder != "little":
        samples.byteswap()
    return sum(s * s for s in samples) >= len(samples) * threshold ** 2


def check_audio(event, output_format):
    data = base64.b64decode(event["delta"], validate=True)
    if output_format == "pcm16":
        if event["media_type"] != "audio/pcm" or event["sample_rate"] != 24000 or len(data) < 2 or len(data) % 2:
            raise ValueError("Expected a playable chunk of mono 24 kHz PCM16")
    else:
        with wave.open(io.BytesIO(data)) as clip:
            if not clip.readframes(1):
                raise ValueError("The first WAV event contained no frames")


async def turn(uri, headers, path, mode, output_format):
    data, rate = read_clip(path)
    async with websockets.connect(uri, additional_headers=headers, proxy=None, max_size=16 << 20) as ws:
        async def send(kind, **fields):
            await ws.send(json.dumps({"type": kind, **fields}))

        hello = json.loads(await ws.recv())
        if hello["type"] != "session.created":
            raise RuntimeError(hello)
        vad = hello["session"]["input_audio_vad"]
        await send("session.update", sample_rate=rate, channels=1, media_type="audio/pcm",
                   output_audio_format=output_format)
        updated = json.loads(await ws.recv())
        if updated["type"] != "session.updated" or updated["session"].get("output_audio_format") != output_format:
            raise RuntimeError(updated)

        clock = {}
        text, transcript = [], []

        async def receive():
            async for raw in ws:
                now = time.perf_counter()
                event = json.loads(raw)
                kind = event["type"]
                if kind == "input_audio_buffer.committed":
                    clock["commit_ack"] = now
                elif kind == "conversation.item.input_audio_transcription.done":
                    clock["transcript"] = now
                    transcript.append(event["text"])
                elif kind == "response.text.delta":
                    clock.setdefault("first_text", now)
                    text.append(event["delta"])
                elif kind == "response.audio.delta" and "first_audio" not in clock:
                    check_audio(event, output_format)
                    clock["first_audio"] = now
                elif kind in ("response.audio.failed", "error"):
                    raise RuntimeError(event)
                elif kind == "response.done":
                    if "first_audio" not in clock or event["response"]["status"] != "completed":
                        raise RuntimeError(f"Incomplete spoken reply: {event}")
                    clock["done"] = now
                    return
            raise RuntimeError("Atlas closed the connection before delivering the reply")

        receiver = asyncio.create_task(receive())
        try:
            if mode == "manual":
                await send("input_audio_buffer.append", audio=base64.b64encode(data).decode(), media_type="audio/pcm")
                clock["end"] = time.perf_counter()
                await send("input_audio_buffer.commit")
            else:
                if not vad["enabled"]:
                    raise ValueError("Enable server voice activity detection for hands-free measurements")
                size = max(1, round(rate * 0.020)) * 2
                chunks = [data[i:i + size] for i in range(0, len(data), size)]
                # Use the same end-of-speech time for energy and model-based detectors.
                while chunks and not audible(chunks[-1], REFERENCE_RMS):
                    chunks.pop()
                if not chunks:
                    raise ValueError(f"{path}: the clip has no frames above the acoustic reference")
                last_voice = len(chunks) - 1
                # Model-based detectors can retain a short tail after the acoustic reference.
                silence_frames = math.ceil((vad["silence_ms"] + 2000) / 20)
                chunks.extend([bytes(size)] * silence_frames)
                due = time.perf_counter()
                for i, chunk in enumerate(chunks):
                    if "commit_ack" in clock or receiver.done():
                        break
                    due += len(chunk) / (rate * 2)
                    await asyncio.sleep(max(0, due - time.perf_counter()))
                    if i == last_voice:
                        clock["end"] = time.perf_counter()
                    await send("input_audio_buffer.append", audio=base64.b64encode(chunk).decode(),
                               media_type="audio/pcm")
            await receiver
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)

    if "end" not in clock or clock["commit_ack"] < clock["end"]:
        raise ValueError(f"{path}: Atlas detected the end of the turn before the input ended")
    timings = {key + "_ms": round(1000 * (t - clock["end"])) for key, t in clock.items() if key != "end"}
    return {"clip": path.name, "transcript": "".join(transcript), "reply": "".join(text), **timings}, vad


async def run(args):
    base = urlsplit(args.url.rstrip("/"))
    async with httpx.AsyncClient(trust_env=False) as client:
        response = await client.post(args.url.rstrip("/") + "/api/realtime/connect")
        response.raise_for_status()
        connect = response.json()
    uri = urlunsplit(("wss" if base.scheme == "https" else "ws", base.netloc, connect["websocket_path"], "", ""))
    headers = {"Authorization": f"Bearer {connect['token']}"}
    if args.warmup:
        await asyncio.wait_for(turn(uri, headers, args.warmup, args.mode, args.format), 90)
    rows = []
    for _ in range(args.repeats):
        for path in args.files:
            row, vad = await asyncio.wait_for(turn(uri, headers, path, args.mode, args.format), 90)
            rows.append(row)
    return {"mode": args.mode, "format": args.format, "input_audio_vad": vad, "turns": rows,
            "median_first_audio_ms": statistics.median(row["first_audio_ms"] for row in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="mono 16-bit WAV files with one question per file")
    parser.add_argument("--url", default="http://127.0.0.1:8787")
    parser.add_argument("--mode", choices=("manual", "hands-free"), default="manual")
    parser.add_argument("--format", choices=("wav", "pcm16"), default="wav")
    parser.add_argument("--warmup", type=Path, help="one input WAV to run before measurement")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(asyncio.run(run(args)), indent=2))
