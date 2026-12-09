"""Recognize conversational cues without starting another chat generation."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

TURN_MODEL_FILE = "smart-turn-v3.2-cpu.onnx"
TURN_MODEL_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
logger = logging.getLogger(__name__)


def _words(text: str) -> str:
    return " ".join(re.findall(r"[\w']+", text.casefold().replace("’", "'")))


def is_acknowledgement(text: str) -> bool:
    """Short listener cues. A yes or no can answer a question and keeps its turn."""
    words = _words(text)
    if words in {
        "i see",
        "go on",
        "keep going",
        "i'm listening",
        "uh huh",
        "uhuh",
        "uhhuh",
        "um hum",
    }:
        return True
    return bool(re.fullmatch(r"m+|hm+|m+h+m+", words.replace(" ", "")))


def is_stop_request(text: str) -> bool:
    words = _words(text).removeprefix("hey atlas ").removeprefix("atlas ")
    words = words.removeprefix("please ").removesuffix(" please")
    return words in {
        "stop",
        "stop talking",
        "stop speaking",
        "pause",
        "hold on",
        "hang on",
        "wait",
        "one moment",
        "that's enough",
        "that is enough",
    }


def needs_continuation(text: str, completion_probability: float | None = None) -> bool:
    """Keep the floor open for unfinished speech, including when audio scoring is unavailable."""
    words = _words(text)
    if not words:
        return False
    if words in {"um", "uh", "let me think", "give me a second", "i was wondering"}:
        return True
    if words.rsplit(" ", 1)[-1] in {"and", "or", "but", "because", "the", "my", "your"}:
        return True
    # Recognition often supplies a question mark even after an unfinished noun phrase.
    if re.search(r"(?:^| )(?:the|a|an|my|your|our|their) [\w'-]+ of$", words):
        return True
    if any(
        words == end or words.endswith(" " + end)
        for end in (
            "i want to",
            "i'd like to",
            "i need to",
            "can you",
            "could you",
            "tell me about",
            "ask you about",
            "what is the",
            "i mean",
            "such as",
            "for example",
        )
    ):
        return True
    # Require a confident incomplete prediction. A wrong decision adds a full pause.
    return completion_probability is not None and completion_probability < 0.35


def trim_endpoint_silence(
    audio: bytes, sample_rate: int, silence_ms: int, *, keep_ms: int = 0
) -> bytes:
    """Remove only the pause already confirmed on an automatic mono PCM16 turn."""
    if not 8000 <= sample_rate <= 96000 or len(audio) % 2:
        return audio
    trim_samples = sample_rate * max(0, silence_ms - keep_ms) // 1000
    # Short utterances must still meet the recognizer's 100 ms minimum.
    end = max(sample_rate // 10, len(audio) // 2 - trim_samples)
    return audio[: 2 * end]


def load_turn_detector(models_dir: Path) -> Callable[[bytes, int], float | None] | None:
    """Load a verified local model. An install without it can use the text cues above."""
    path = models_dir / "voice" / TURN_MODEL_FILE
    try:
        stat = path.stat()
    except OSError:
        return None
    return _load_model(path, stat.st_mtime_ns)


@lru_cache(maxsize=2)
def _load_model(path: Path, _revision: int) -> Callable[[bytes, int], float | None] | None:
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() != TURN_MODEL_SHA256:
            raise ValueError("model checksum mismatch")
        import numpy as np
        import onnxruntime as ort
        import soxr
        from transformers import WhisperFeatureExtractor

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        features = WhisperFeatureExtractor(chunk_length=8)
    except Exception as exc:  # noqa: BLE001 - optional native runtimes use unrelated exception types.
        logger.warning("Using transcript cues for turn detection: %s", exc)
        return None

    def score(audio: bytes, sample_rate: int) -> float | None:
        if not 8000 <= sample_rate <= 96000 or len(audio) < sample_rate // 5 or len(audio) % 2:
            return None
        try:
            # The model expects the last eight seconds, aligned to the right of its input.
            tail = memoryview(audio)[-8 * sample_rate * 2 :]
            samples = np.frombuffer(tail, dtype="<i2").astype(np.float32) / 32768
            if sample_rate != 16000:
                samples = soxr.resample(samples, sample_rate, 16000)
            samples = samples[-128000:]
            samples = np.pad(samples, (128000 - len(samples), 0))
            inputs = features(samples, sampling_rate=16000, do_normalize=True, return_tensors="np")
            probability = float(
                session.run(None, {"input_features": inputs.input_features})[0].item()
            )
            return probability if math.isfinite(probability) and 0 <= probability <= 1 else None
        except Exception as exc:  # noqa: BLE001 - an inference failure must allow transcript cues.
            logger.warning("Could not score the end of the turn: %s", exc)
            return None

    return score
