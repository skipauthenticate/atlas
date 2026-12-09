"""Speech recognition on a local audio server."""

import io
import sys
import tempfile
import wave
from array import array
from collections.abc import Iterator
from pathlib import Path

from atlas_voice.audio import normalize_audio
from atlas_voice.config import Settings
from atlas_voice.model_client import model_client


def _utterances(path: Path) -> Iterator[bytes]:
    """Split long turns near a quiet frame and keep every sample."""
    with wave.open(str(path)) as source:
        rate = source.getframerate()
        while (start := source.tell()) < source.getnframes():
            frames = source.readframes(30 * rate)
            if not frames:
                raise ValueError("The WAV file ended before its declared length")
            if source.tell() < source.getnframes() and len(frames) == 60 * rate:
                # Keep the tail of the turn for the next request. Limit the search to 4 s.
                window = rate // 50
                samples = array("h", frames[-8 * rate :])
                if sys.byteorder != "little":
                    samples.byteswap()
                stop = min(
                    range(0, len(samples) - window + 1, window),
                    key=lambda i: sum(abs(x) for x in samples[i : i + window]),
                )
                count = min(
                    len(frames) // 2 - len(samples) + stop + window // 2,
                    source.getnframes() - start - rate // 5,
                )
                source.setpos(start + count)
                frames = frames[: 2 * count]
            wav = io.BytesIO()
            with wave.open(wav, "wb") as out:
                out.setparams(source.getparams())
                out.writeframes(frames)
            yield wav.getvalue()


def transcribe_local(audio_path: Path, settings: Settings) -> dict:
    url = f"{settings.voice_base_url}/audio/transcriptions"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            with wave.open(str(audio_path)) as wav:
                supported = (
                    wav.getnchannels() == 1
                    and wav.getsampwidth() == 2
                    and 8000 <= wav.getframerate() <= 48000
                )
        except (wave.Error, EOFError):
            supported = False
        if not supported:
            normalized = Path(tmp) / "input.wav"
            normalize_audio(audio_path, normalized)
            audio_path = normalized
        text = []
        with model_client(settings, url, 60) as client:
            for audio in _utterances(audio_path):
                response = client.post(url, content=audio, headers={"Content-Type": "audio/wav"})
                response.raise_for_status()
                transcript = response.json().get("text")
                if not isinstance(transcript, str):
                    raise ValueError("The speech service returned an invalid transcript")
                if transcript.strip():
                    text.append(transcript.strip())
        return {"text": " ".join(text)}
