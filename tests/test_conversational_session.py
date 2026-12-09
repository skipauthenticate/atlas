import base64
import importlib
import os
import struct
import threading
import time
import unittest
import wave
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from atlas_voice.realtime import RealtimeReply


class ConversationalSessionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(TemporaryDirectory()))
        env = {
            "ATLAS_VOICE_DATA_DIR": str(root / "data"),
            "ATLAS_VOICE_MODELS_DIR": str(root / "models"),
            "ATLAS_VOICE_HF_CACHE": str(root / "cache"),
            "ATLAS_VOICE_ASSISTANT_CONFIG": str(root / "assistant.yaml"),
            "ATLAS_VOICE_REALTIME_VAD_PROVIDER": "energy",
            "ATLAS_ASSISTANT_ENABLED": "true",
            "ATLAS_VOICE_STUB_MODE": "true",
            "ATLAS_VOICE_TTS_PROVIDER": "none",
        }
        self.stack.enter_context(patch.dict(os.environ, env))
        import atlas_voice.web.app as web

        self.web = importlib.reload(web)
        self.acoustic = Mock(return_value=None)
        self.model_loaded = threading.Event()

        def load_model(_models_dir):
            self.model_loaded.set()
            return self.acoustic

        self.stack.enter_context(patch.object(web, "load_turn_detector", side_effect=load_model))
        self.stack.enter_context(patch.object(web, "CONVERSATION_PAUSE_SECONDS", 0.16))
        self.client = self.stack.enter_context(TestClient(web.app))
        self.ws = self.stack.enter_context(
            self.client.websocket_connect(f"/v1/realtime?token={web._REALTIME_ACCESS_TOKEN}")
        )
        self.session = self.ws.receive_json()["session"]["id"]
        self.send("session.update", turn_mode="conversation")
        self.assertEqual(self.until("session.updated")[-1]["session"]["turn_mode"], "conversation")
        self.assertTrue(self.model_loaded.wait(1))

    def send(self, kind, **fields):
        self.ws.send_json({"type": kind, **fields})

    def until(self, kind):
        events = []
        for _ in range(80):
            event = self.ws.receive_json()
            events.append(event)
            if event["type"] == kind:
                return events
            if event["type"] == "error":
                self.fail(event)
        self.fail(f"Missing event {kind}")

    def audio(self, pcm, text=None):
        payload = {"audio": base64.b64encode(pcm).decode(), "media_type": "audio/pcm"}
        if text is not None:
            payload["transcript_delta"] = text
        self.send("input_audio_buffer.append", **payload)

    def speak(self, text=None):
        self.audio(struct.pack("<h", 7000) * 4800, text)
        return self.until("input_audio_buffer.speech_started")[-1]

    def finish(self):
        self.audio(bytes(24000))
        self.until("input_audio_buffer.committed")

    def completed_playback(self):
        self.send("input_text", text="Tell me a story.")
        events = self.until("response.done")
        response_id = events[-1]["response"]["id"]
        self.send("playback.started", response_id=response_id)
        return response_id

    def texts(self):
        return [u["text"] for u in self.web.db.list_utterances(self.session)]

    def test_acknowledgement_preserves_playback_and_new_question_replaces_it(self):
        response_id = self.completed_playback()
        self.assertEqual(self.speak("I see.")["overlap_response_id"], response_id)
        self.finish()
        ack = self.until("input_audio_buffer.acknowledged")[-1]
        self.assertEqual((ack["response_id"], ack["text"]), (response_id, "I see."))
        self.assertEqual(self.speak("What happens next?")["overlap_response_id"], response_id)
        self.finish()
        events = self.until("response.done")
        cancelled = [e for e in events if e["type"] == "response.cancelled"]
        self.assertEqual(
            [(e["response_id"], e["reason"]) for e in cancelled], [(response_id, "barge_in")]
        )
        self.assertEqual(self.texts(), ["Tell me a story.", "What happens next?"])

    def test_stop_cancels_active_generation_and_late_playback_cannot_reopen_it(self):
        entered, release = threading.Event(), threading.Event()

        def reply(text, *_args, **_kwargs):
            if text == "Long reply":
                entered.set()
                release.wait(2)
            return RealtimeReply(text="A reply", latency_ms=1, tokens_in=1, tokens_out=2)

        with patch.object(self.web, "generate_realtime_reply", side_effect=reply):
            self.send("input_text", text="Long reply")
            old = self.until("response.created")[-1]["response"]["id"]
            self.assertTrue(entered.wait(1))
            self.send("playback.started", response_id=old)
            self.speak("Stop talking.")
            self.finish()
            event = self.until("response.cancelled")[-1]
            self.assertEqual((event["reason"], event["response_id"]), ("spoken_stop", old))
            release.set()
            self.send("playback.started", response_id=old)
            self.assertIsNone(self.speak("What time is it?")["overlap_response_id"])
            self.finish()
            events = self.until("response.done")
        self.assertNotEqual(events[-1]["response"]["id"], old)
        self.assertEqual(self.texts(), ["Long reply", "What time is it?"])

    def test_continuation_merges_after_speech_starts_within_window(self):
        self.speak("Could you")
        self.finish()
        self.assertEqual(self.until("input_audio_buffer.continuation")[-1]["text"], "Could you")
        self.speak("read the next page?")
        time.sleep(0.22)
        self.finish()
        self.until("response.done")
        self.assertEqual(self.texts(), ["Could you read the next page?"])

    def test_timeout_answers_once_and_manual_commit_finishes_immediately(self):
        self.speak("I want to")
        self.finish()
        self.until("input_audio_buffer.continuation")
        self.until("response.done")
        self.speak("Tell me about")
        self.finish()
        self.until("input_audio_buffer.continuation")
        self.send("input_audio_buffer.commit")
        self.until("response.done")
        self.assertEqual(self.texts(), ["I want to", "Tell me about"])

    def test_clear_discards_held_text_and_late_recognition(self):
        self.speak("Can you")
        self.finish()
        self.until("input_audio_buffer.continuation")
        self.send("input_audio_buffer.clear")
        self.until("input_audio_buffer.cleared")
        entered, release = threading.Event(), threading.Event()
        output_paths = []

        def decode(_audio, _settings, directory, **_kwargs):
            output_paths.append(directory)
            entered.set()
            release.wait(2)
            return "Old microphone audio", directory / "audio.wav"

        with patch.object(self.web, "transcribe_realtime_audio", side_effect=decode):
            self.speak()
            self.finish()
            self.assertTrue(entered.wait(1))
            self.send("input_audio_buffer.clear")
            self.until("input_audio_buffer.cleared")
            release.set()
            time.sleep(0.22)
        self.send("input_text", text="New request")
        self.until("response.done")
        self.assertEqual(self.texts(), ["New request"])
        self.assertFalse(output_paths[0].exists())

    def test_long_overlap_cancels_before_speech_ends_and_ignores_stale_controls(self):
        old = self.completed_playback()
        self.speak("Please read the next sentence.")
        self.audio(struct.pack("<h", 7000) * 36000)
        self.assertEqual(self.until("response.cancelled")[-1]["response_id"], old)
        self.finish()
        new = self.until("response.done")[-1]["response"]["id"]
        self.send("playback.started", response_id=new)
        self.send("playback.ended", response_id=old)
        self.send("response.cancel", response_id=old)
        self.assertEqual(self.speak("Keep going.")["overlap_response_id"], new)
        self.finish()
        self.assertEqual(self.until("input_audio_buffer.acknowledged")[-1]["response_id"], new)

    def test_repeated_continuation_removes_false_endpoint_punctuation(self):
        self.speak("Could you.")
        self.finish()
        self.until("input_audio_buffer.continuation")
        self.speak("tell me about?")
        self.finish()
        update = self.until("input_audio_buffer.continuation")[-1]
        self.assertEqual(update["text"], "Could you tell me about?")
        self.speak("the moon?")
        self.finish()
        self.until("response.done")
        self.assertEqual(self.texts(), ["Could you tell me about the moon?"])

    def test_speech_during_generation_stops_the_reply_before_playback(self):
        entered, release = threading.Event(), threading.Event()

        def delayed(text, *_args, **_kwargs):
            entered.set()
            release.wait(2)
            return RealtimeReply(text="Late words", latency_ms=1, tokens_in=1, tokens_out=2)

        with patch.object(self.web, "generate_realtime_reply", side_effect=delayed):
            self.send("input_text", text="Start the story")
            old = self.until("response.created")[-1]["response"]["id"]
            self.assertTrue(entered.wait(1))
            self.audio(struct.pack("<h", 7000) * 4800, "Stop.")
            events = self.until("input_audio_buffer.speech_started")
            self.assertIsNone(events[-1]["overlap_response_id"])
            self.assertEqual(
                [e["response_id"] for e in events if e["type"] == "response.cancelled"], [old]
            )
            self.finish()
            release.set()
            self.send("session.update", turn_mode="conversation")
            self.until("session.updated")
        self.assertEqual(self.texts(), ["Start the story"])

    def test_disconnect_drops_held_transcript_and_accepted_audio_is_retained(self):
        self.speak()
        self.finish()
        self.until("response.done")
        retained = list(self.web.settings.data_dir.rglob("input-*.wav"))
        self.assertEqual(len(retained), 1)
        self.speak("I want to")
        self.finish()
        self.until("input_audio_buffer.continuation")
        self.ws.close()
        time.sleep(0.22)
        self.assertEqual(self.texts(), ["Audio input received."])

    def test_acoustic_score_runs_with_asr_and_manual_text_bypasses_it(self):
        rendezvous = threading.Barrier(2, timeout=2)

        def score(_pcm, rate):
            self.assertEqual(rate, 24000)
            rendezvous.wait()
            return 0.01

        def transcribe(_audio, _settings, directory, **_kwargs):
            rendezvous.wait()
            return "The other thing.", directory / "input.wav"

        self.acoustic.side_effect = score
        with patch.object(self.web, "transcribe_realtime_audio", side_effect=transcribe):
            self.speak()
            self.finish()
            self.assertEqual(
                self.until("input_audio_buffer.continuation")[-1]["text"], "The other thing."
            )
        self.send("input_audio_buffer.commit", text="is the budget.")
        self.until("response.done")
        self.assertEqual(self.acoustic.call_count, 1)
        self.assertEqual(self.texts(), ["The other thing is the budget."])

    def test_recognition_error_restores_ducked_audio_and_next_turn_succeeds(self):
        response_id = self.completed_playback()
        with patch.object(
            self.web, "transcribe_realtime_audio", side_effect=ValueError("unreadable audio")
        ):
            self.speak()
            self.finish()
            event = self.until("input_audio_buffer.acknowledged")[-1]
            self.assertEqual((event["response_id"], event["text"]), (response_id, ""))
            self.until("error")
        self.speak("Which chapter?")
        self.finish()
        self.until("response.done")
        self.assertEqual(self.texts(), ["Tell me a story.", "Which chapter?"])

    def test_automatic_recognition_trims_silence_and_keeps_the_full_recording(self):
        seen = []

        def transcribe(pcm, _settings, directory, **_kwargs):
            seen.append(pcm)
            return "The next page.", directory / "input.wav"

        speech = struct.pack("<h", 7000) * 4800
        trailing = bytes(24000)  # One 500 ms input block at 24 kHz.
        with patch.object(self.web, "transcribe_realtime_audio", side_effect=transcribe):
            self.speak()
            self.finish()
            self.until("response.done")
        self.assertEqual(seen, [speech + bytes(600 * 2)])  # 25 ms at 24 kHz.
        saved = list(self.web.settings.data_dir.rglob("input-*.wav"))
        self.assertEqual(len(saved), 1)
        with wave.open(str(saved[0]), "rb") as wav:
            self.assertEqual(wav.readframes(wav.getnframes()), speech + trailing)

    def test_manual_and_legacy_recognition_keep_trailing_silence(self):
        seen = []

        def transcribe(pcm, _settings, directory, **_kwargs):
            seen.append(pcm)
            return "The next page.", directory / "input.wav"

        speech = struct.pack("<h", 7000) * 4800
        pause = bytes(9600)  # Below the automatic endpoint.
        with patch.object(self.web, "transcribe_realtime_audio", side_effect=transcribe):
            self.speak()
            self.audio(pause)
            self.send("input_audio_buffer.commit")
            self.until("response.done")
            self.send("session.update", turn_mode="immediate")
            self.until("session.updated")
            self.speak()
            self.finish()
            self.until("response.done")
        self.assertEqual(seen, [speech + pause, speech + bytes(24000)])
