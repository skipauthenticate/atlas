"""Local speech detection for realtime microphone input."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .config import Settings

SILERO_FILE = "silero-v6.3.onnx"
SILERO_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


def session_detector(settings: Settings) -> tuple[SileroDetector | None, str | None]:
    if not settings.realtime_vad_enabled or settings.realtime_vad_provider == "energy":
        return None, None
    if settings.realtime_vad_provider != "silero":
        raise ValueError("Set ATLAS_VOICE_REALTIME_VAD_PROVIDER to silero or energy.")
    try:
        detector = SileroDetector(
            settings.models_dir / "voice" / SILERO_FILE,
            settings.realtime_vad_min_speech_ms,
            settings.realtime_vad_silence_ms,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        return None, f"Atlas is using energy detection. {exc}"
    return detector, None


class SileroDetector:
    threshold = 0.5

    def __init__(self, model: Path, min_speech_ms: int, silence_ms: int) -> None:
        if not model.is_file() or hashlib.sha256(model.read_bytes()).hexdigest() != SILERO_SHA256:
            raise ValueError(
                f"Install the verified Silero model at {model} with python -m voice.download --vad-only."
            )
        if not 0 < min_speech_ms < 30000 or not 0 < silence_ms < 30000:
            raise ValueError("Set the Silero speech and silence durations between 1 and 29999 ms.")
        try:
            import numpy
            import sherpa_onnx
            import soxr
        except ImportError as exc:
            raise ValueError(
                "Install the Silero dependencies with python -m pip install -e '.[vad]'."
            ) from exc

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(model)
        config.silero_vad.threshold = self.threshold
        config.silero_vad.min_speech_duration = min_speech_ms / 1000
        config.silero_vad.min_silence_duration = silence_ms / 1000
        config.sample_rate = 16000
        config.num_threads = 1
        # Use the model directly. A turn ends on sustained silence at any speech length.
        self._vad = sherpa_onnx.VadModel.create(config)
        self._window = self._vad.window_size()
        self._hop = config.silero_vad.window_size
        self._numpy = numpy
        self._soxr = soxr
        self.reset()

    def reset(self) -> None:
        self._vad.reset()
        self._pending = self._numpy.empty(0, dtype=self._numpy.float32)
        self._active = False
        self._resampler = None
        self._sample_rate = None
        self._trailing_byte = b""

    def feed(self, pcm: bytes, sample_rate: int) -> tuple[bool, bool]:
        """Return active speech and endpoint flags. Keep partial samples between packets."""
        if sample_rate != self._sample_rate:
            self.reset()
            self._sample_rate = sample_rate
            if sample_rate != 16000:
                self._resampler = self._soxr.ResampleStream(sample_rate, 16000, 1, quality="LQ")

        pcm = self._trailing_byte + pcm
        end = len(pcm) - len(pcm) % 2
        self._trailing_byte = pcm[end:]
        ended = False
        # Bound native calls even if one packet contains a full recording.
        for start in range(0, end, sample_rate * 2):
            data = self._numpy.frombuffer(
                memoryview(pcm)[start : min(start + sample_rate * 2, end)], dtype="<i2"
            )
            samples = data.astype(self._numpy.float32) / 32768
            if self._resampler is not None:
                samples = self._resampler.resample_chunk(samples)
            if not len(samples):
                continue
            buffer = self._numpy.concatenate((self._pending, samples))
            offset = 0
            while offset + self._window <= len(buffer):
                active = self._vad.is_speech(buffer[offset : offset + self._window])
                ended = ended or (self._active and not active)
                self._active = active
                offset += self._hop
            self._pending = buffer[offset:].copy()
        return self._active, ended
