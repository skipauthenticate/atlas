import asyncio
import io
import json
import os
import time
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from atlas_voice.config import Settings
from atlas_voice.model_client import model_headers
from atlas_voice.providers.local_http import _utterances
from atlas_voice.speech_stream import SpeechStream


class _Frames(httpx.AsyncByteStream):
    def __init__(self, release):
        self.release = release

    async def __aiter__(self):
        yield b"\x01"
        yield b"\x00"
        await self.release.wait()
        yield b"\x02\x00"


class VoiceStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_sample_arrives_before_phrase_finishes_and_wav_contains_all_phrases(self):
        first = asyncio.Event()
        release = asyncio.Event()
        events, phrases = [], []

        async def receive(request):
            phrases.append(json.loads(request.content)["input"])
            return httpx.Response(
                200, headers={"Content-Type": "audio/pcm"}, stream=_Frames(release)
            )

        async def emit(kind, **payload):
            if kind == "response.audio.delta":
                events.append(payload)
                first.set()

        with TemporaryDirectory() as directory:
            path = Path(directory) / "reply.wav"
            with patch.dict(os.environ, {"ATLAS_VOICE_ENV_FILE": str(path)}, clear=True):
                settings = Settings.from_env()
            client = httpx.AsyncClient(transport=httpx.MockTransport(receive))
            with patch("atlas_voice.speech_stream.httpx.AsyncClient", return_value=client):
                async with SpeechStream(settings, path, time.monotonic(), emit, pcm=True) as stream:
                    stream.feed("---\n")
                    stream.feed("A value of 3.")
                    stream.feed("14 is close. ")
                    await asyncio.wait_for(first.wait(), 2)
                    self.assertFalse(path.exists())
                    self.assertEqual(events[0]["sequence"], 0)
                    self.assertEqual(events[0]["sample_rate"], 24000)
                    stream.feed("One more.")
                    release.set()
                    self.assertEqual(await stream.finish(), path)
                self.assertEqual(phrases, ["A value of 3.14 is close.", "One more."])
                self.assertEqual([item["sequence"] for item in events], list(range(4)))
                with wave.open(str(path)) as audio:
                    self.assertEqual(audio.getnframes(), 4)
                    self.assertEqual(audio.readframes(4), b"\x01\x00\x02\x00" * 2)

    async def test_interrupt_closes_the_audio_stream_and_removes_the_partial_recording(self):
        delivered = asyncio.Event()

        async def emit(kind, **payload):
            if kind == "response.audio.delta":
                delivered.set()

        with TemporaryDirectory() as directory:
            path = Path(directory) / "interrupted.wav"
            with patch.dict(os.environ, {"ATLAS_VOICE_ENV_FILE": str(path)}, clear=True):
                settings = Settings.from_env()
            transport = httpx.MockTransport(
                lambda request: httpx.Response(
                    200, headers={"Content-Type": "audio/pcm"}, stream=_Frames(asyncio.Event())
                )
            )
            client = httpx.AsyncClient(transport=transport)
            with patch("atlas_voice.speech_stream.httpx.AsyncClient", return_value=client):
                async with SpeechStream(settings, path, time.monotonic(), emit, pcm=True) as stream:
                    stream.feed("Start now. ")
                    await asyncio.wait_for(delivered.wait(), 2)
                self.assertTrue(client.is_closed)
                self.assertFalse(path.exists())
                self.assertFalse(path.with_suffix(".part").exists())

    def test_long_turn_preserves_all_samples_in_bounded_wav_files(self):
        rate = 16000
        frames = bytes(2 * rate * 61)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "long.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(frames)
            received = bytearray()
            for part in _utterances(path):
                with wave.open(io.BytesIO(part)) as wav:
                    self.assertLessEqual(wav.getnframes(), 30 * rate)
                    self.assertGreaterEqual(wav.getnframes(), rate // 10)
                    received.extend(wav.readframes(wav.getnframes()))
            self.assertEqual(received, frames)

    def test_direct_speech_service_does_not_receive_torch_credentials(self):
        with patch.dict(
            os.environ,
            {"ATLAS_TORCH_API_KEY": "local-test", "ATLAS_VOICE_ENV_FILE": "/missing-env-file"},
            clear=True,
        ):
            settings = Settings.from_env()
        self.assertEqual(
            model_headers(settings, settings.llm_base_url), {"Authorization": "Bearer local-test"}
        )
        self.assertEqual(model_headers(settings, settings.tts_base_url), {})
