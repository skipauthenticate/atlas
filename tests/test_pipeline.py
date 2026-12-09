from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from atlas_voice.config import Settings
from atlas_voice.database import Database
from atlas_voice.pipeline import PipelineProcessor


class PipelineTests(unittest.TestCase):
    def test_summarize_records_model_usage(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.ensure_directories()
            db = Database(settings.db_path)
            db.initialize()
            recording_id = db.create_recording(root / "meeting.wav", title="Meeting")
            db.replace_segments(
                recording_id,
                [{"start": 0, "end": 1, "speaker": "SPEAKER_00", "text": "Hello."}],
            )
            db.enqueue_job(recording_id, "summarize")
            job = db.claim_next_job()

            processor = PipelineProcessor(settings, db)
            processor.process_job(dict(job))

            self.assertEqual(db.get_recording(recording_id)["status"], "done")
            self.assertIsNotNone(db.get_summary(recording_id))
            self.assertEqual(db.list_model_runs()[0]["task"], "summarize")

    def test_first_summary_generates_a_semantic_title_for_filename_titles(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.ensure_directories()
            db = Database(settings.db_path)
            db.initialize()
            recording_id = db.create_recording(root / "2026-07-09-audio.wav")
            db.replace_segments(
                recording_id,
                [{"start": 0, "end": 1, "speaker": "SPEAKER_00", "text": "Hello."}],
            )
            db.enqueue_job(recording_id, "summarize")

            PipelineProcessor(settings, db).process_job(dict(db.claim_next_job()))

            recording = db.get_recording(recording_id)
            self.assertEqual(recording["status"], "done")
            self.assertEqual(recording["title_origin"], "generated")
            self.assertEqual(recording["title"], "Atlas Voice processed a local test recording")

    def test_summary_never_overwrites_a_manual_title(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.ensure_directories()
            db = Database(settings.db_path)
            db.initialize()
            recording_id = db.create_recording(root / "audio.wav", title="My chosen title")
            db.replace_segments(
                recording_id,
                [{"start": 0, "end": 1, "speaker": "SPEAKER_00", "text": "Hello."}],
            )
            db.enqueue_job(recording_id, "summarize")

            PipelineProcessor(settings, db).process_job(dict(db.claim_next_job()))

            recording = db.get_recording(recording_id)
            self.assertEqual(recording["title"], "My chosen title")
            self.assertEqual(recording["title_origin"], "manual")

    def test_title_generation_failure_does_not_fail_the_recording(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            settings.ensure_directories()
            db = Database(settings.db_path)
            db.initialize()
            recording_id = db.create_recording(root / "audio.wav")
            db.replace_segments(
                recording_id,
                [{"start": 0, "end": 1, "speaker": "SPEAKER_00", "text": "Hello."}],
            )
            db.enqueue_job(recording_id, "summarize")

            with patch(
                "atlas_voice.pipeline.generate_recording_title",
                side_effect=RuntimeError("title model unavailable"),
            ):
                PipelineProcessor(settings, db).process_job(dict(db.claim_next_job()))

            recording = db.get_recording(recording_id)
            self.assertEqual(recording["status"], "done")
            self.assertEqual(recording["title_origin"], "filename")
            title_runs = [run for run in db.list_model_runs() if run["task"] == "generate_title"]
            self.assertEqual(len(title_runs), 1)
            self.assertIn("title model unavailable", title_runs[0]["error"])


def _settings(root: Path, **overrides: object) -> Settings:
    values = {
        "host": "127.0.0.1",
        "port": 8787,
        "data_dir": root / "data",
        "models_dir": root / "models",
        "hf_cache_dir": root / "cache" / "huggingface",
        "whisperx_model": "tiny.en",
        "whisperx_device": "cpu",
        "whisperx_compute_type": "int8",
        "pyannote_model": "pyannote/speaker-diarization-community-1",
        "hf_token": None,
        "llm_base_url": "http://127.0.0.1:8080/v1/chat/completions",
        "llm_model": "qwen-local",
        "llm_temperature": 0.2,
        "llm_max_tokens": 1200,
        "stub_mode": True,
        "allow_single_speaker_fallback": True,
        "asr_provider": "whisperx",
        "asr_model": None,
        "diarization_provider": "pyannote",
        "nemo_source_lang": "en",
        "nemo_target_lang": "en",
        "vibevoice_model": "microsoft/VibeVoice-ASR",
        "vibevoice_max_new_tokens": 32768,
    }
    values.update(overrides)
    return Settings(**values)


if __name__ == "__main__":
    unittest.main()
