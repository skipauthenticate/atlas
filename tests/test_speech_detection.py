import hashlib
import math
import os
import struct
import tempfile
import unittest
import wave
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from atlas_voice.config import Settings
from atlas_voice.speech_detection import SILERO_FILE, SileroDetector, session_detector
from atlas_voice.turn_state import RealtimeTurnState
from voice import download


class SpeechDetectionTests(unittest.TestCase):
    def test_energy_and_disabled_sessions_do_not_load_a_model(self):
        settings = replace(Settings.from_env(), realtime_vad_provider="energy")
        with patch("atlas_voice.speech_detection.SileroDetector") as model:
            self.assertEqual(session_detector(settings), (None, None))
            disabled = replace(settings, realtime_vad_enabled=False, realtime_vad_provider="silero")
            self.assertEqual(session_detector(disabled), (None, None))
            model.assert_not_called()

    def test_missing_model_falls_back_and_unknown_provider_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            settings = replace(
                Settings.from_env(), models_dir=Path(work), realtime_vad_provider="silero"
            )
            detector, warning = session_detector(settings)
            self.assertIsNone(detector)
            self.assertIn("--vad-only", warning)
            with self.assertRaisesRegex(ValueError, "silero or energy"):
                session_detector(replace(settings, realtime_vad_provider="unknown"))

    def test_single_packet_endpoint_and_reset(self):
        detector = Mock()
        detector.feed.return_value = (False, True)
        state = RealtimeTurnState(24000, 1, detector=detector)
        event = state.update_realtime_vad(b"12")
        self.assertTrue(event.speech_started)
        self.assertTrue(event.end_of_turn)
        self.assertTrue(state.vad_speech_started)
        state.clear_audio()
        self.assertFalse(state.vad_speech_started)
        detector.reset.assert_called_once()
        state.update_audio_format({"sample_rate": 16000})
        state.commit_audio()
        self.assertEqual(detector.reset.call_count, 3)

    def test_installer_reuses_verified_file_and_keeps_old_file_on_download_error(self):
        payload = b"verified fixture"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as work, patch.object(download, "SILERO_SHA256", digest):
            target = Path(work) / SILERO_FILE
            target.write_bytes(payload)
            with patch.object(download, "fetch") as fetch:
                download.install_vad(Path(work))
                fetch.assert_not_called()
                target.write_bytes(b"old damaged file")
                fetch.side_effect = ValueError("checksum mismatch")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    download.install_vad(Path(work))
                self.assertEqual(target.read_bytes(), b"old damaged file")
                self.assertEqual(list(Path(work).iterdir()), [target])


MODEL = Path(os.environ.get("ATLAS_TEST_SILERO_MODEL", f"models/voice/{SILERO_FILE}"))


@unittest.skipUnless(
    MODEL.is_file() and find_spec("sherpa_onnx") and find_spec("soxr"),
    "Install the optional Silero runtime and model for native tests.",
)
class NativeSileroTests(unittest.TestCase):
    def test_noise_rejected_with_split_samples_and_rate_changes(self):
        detector = SileroDetector(MODEL, 96, 420)
        for rate in (24000, 16000, 48000):
            tone = b"".join(
                struct.pack("<h", round(1414 * math.sin(2 * math.pi * 300 * i / rate)))
                for i in range(rate * 220 // 1000)
            )
            pcm = tone + bytes(2 * rate)
            for start in range(0, len(pcm), 577):
                self.assertEqual(detector.feed(pcm[start : start + 577], rate), (False, False))
            detector.reset()

    @unittest.skipUnless(os.environ.get("ATLAS_TEST_SPEECH_WAV"), "Supply a short spoken PCM WAV.")
    def test_local_speech_in_one_packet_and_after_reset(self):
        with wave.open(os.environ["ATLAS_TEST_SPEECH_WAV"], "rb") as audio:
            self.assertEqual((audio.getnchannels(), audio.getsampwidth()), (1, 2))
            rate = audio.getframerate()
            pcm = audio.readframes(audio.getnframes()) + bytes(rate * 2)
        state = RealtimeTurnState(rate, 1, detector=SileroDetector(MODEL, 96, 420))
        event = state.update_realtime_vad(pcm, min_speech_ms=96)
        self.assertTrue(event.speech_started and event.end_of_turn)
        state.commit_audio()
        events = [
            state.update_realtime_vad(pcm[i : i + 479], min_speech_ms=96)
            for i in range(0, len(pcm), 479)
        ]
        self.assertEqual(sum(event.speech_started for event in events), 1)
        self.assertEqual(sum(event.end_of_turn for event in events), 1)
