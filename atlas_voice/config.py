from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

VAD_MIN_SPEECH_MS = 160
VAD_SILENCE_MS = 420


def dotenv_path(path: Path | None = None) -> Path:
    if path is not None:
        return path.expanduser().resolve()
    configured = os.environ.get("ATLAS_VOICE_ENV_FILE")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path.cwd() / ".env"


def load_dotenv(path: Path | None = None) -> None:
    env_path = dotenv_path(path)
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _path_from_env(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


def _bool_from_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _optional_int_from_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    data_dir: Path
    models_dir: Path
    hf_cache_dir: Path
    whisperx_model: str
    whisperx_device: str
    whisperx_compute_type: str
    pyannote_model: str
    hf_token: str | None
    llm_base_url: str
    llm_model: str
    llm_temperature: float
    llm_max_tokens: int
    stub_mode: bool
    allow_single_speaker_fallback: bool = False
    asr_provider: str = "whisperx"
    asr_model: str | None = None
    diarization_provider: str = "pyannote"
    nemo_source_lang: str = "en"
    nemo_target_lang: str = "en"
    vibevoice_model: str = "microsoft/VibeVoice-ASR"
    vibevoice_max_new_tokens: int = 32768
    hyprwhspr_endpoint: str | None = None
    hyprwhspr_health_url: str | None = None
    hyprwhspr_vad_endpoint: str | None = None
    hyprwhspr_cli: str = "hyprwhspr"
    hyprwhspr_timeout: float = 10.0
    realtime_asr_prefer_hyprwhspr: bool = True
    realtime_asr_fallback_provider: str = "faster-whisper"
    faster_whisper_model: str = "large-v3-turbo"
    default_quality_tier: str = "torch"
    quality_light_asr_provider: str = "faster-whisper"
    quality_light_asr_model: str = "tiny.en"
    quality_torch_asr_provider: str = "faster-whisper"
    quality_torch_asr_model: str = "large-v3-turbo"
    quality_fire_asr_provider: str = "whisperx"
    quality_fire_asr_model: str = "large-v3"
    asr_beam_size: int = 1
    audio_cleanup: str = "none"
    assistant_config_path: Path = Path("config/atlas.assistant.yaml")
    assistant_enabled: bool = False
    tts_provider: str = "none"
    tts_base_url: str = "http://127.0.0.1:8008/v1/audio/speech"
    tts_health_url: str = "http://127.0.0.1:8008/health"
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    tts_voice: str = "Aiden"
    tts_response_format: str = "wav"
    tts_timeout: float = 60.0
    tts_health_timeout: float = 2.0
    piper_executable: str = "piper"
    piper_voice: str | None = None
    realtime_audio_sample_rate: int = 24000
    realtime_audio_channels: int = 1
    realtime_vad_enabled: bool = True
    realtime_vad_provider: str = "energy"
    realtime_vad_threshold: float = 500.0
    realtime_vad_min_speech_ms: int = VAD_MIN_SPEECH_MS
    realtime_vad_silence_ms: int = VAD_SILENCE_MS
    web_search_enabled: bool = False
    web_search_provider: str = "searxng"
    web_search_base_url: str = "http://127.0.0.1:8888/search"
    web_search_api_key: str | None = None
    web_search_timeout: float = 1.5
    web_search_max_results: int = 4
    web_search_cache_ttl_seconds: float = 300.0
    ambient_source: str = "mic"
    ambient_mode: str = "ambient"
    ambient_chunk_seconds: float = 15.0
    ambient_poll_seconds: float = 2.0
    ambient_mic_device: str = "default"
    ambient_vad_provider: str = "auto"
    ambient_vad_fallback_provider: str = "energy"
    ambient_vad_threshold: float = 500.0
    ambient_min_speech_seconds: float = 0.4
    ambient_retain_audio: bool = False
    ambient_raw_audio_retention_days: float = 0.0
    ambient_transcript_retention_days: int | None = None
    streaming_asr_url: str | None = None
    tts_stream_pcm: bool = False
    torch_base_url: str | None = None
    voice_base_url: str | None = None
    torch_api_key: str | None = field(default=None, repr=False)
    configured_env: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        configured_env = frozenset(os.environ)
        torch_url = os.environ.get("ATLAS_TORCH_BASE_URL")
        if not torch_url and not os.environ.get("LLM_BASE_URL"):
            torch_url = "http://127.0.0.1:8080/v1"
        torch_url = torch_url.rstrip("/") if torch_url else None
        voice_url = os.environ.get("ATLAS_AUDIO_BASE_URL")
        legacy_voice = {
            "ATLAS_VOICE_TTS_PROVIDER", "ATLAS_VOICE_ASR_PROVIDER",
            "ATLAS_VOICE_REALTIME_ASR_FALLBACK_PROVIDER",
        }
        if not voice_url and torch_url and not legacy_voice.intersection(configured_env):
            voice_url = "http://127.0.0.1:8091/v1"
        voice_url = voice_url.rstrip("/") if voice_url else None
        speech_health = "http://127.0.0.1:8008/health"
        if voice_url:
            speech_health = (
                f"{voice_url}/audio/health" if voice_url == torch_url
                else f"{voice_url.removesuffix('/v1')}/health"
            )
        speech_model = os.environ.get("ATLAS_TTS_MODEL") or (
            "phonon-31m-en" if voice_url else "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
        )
        return cls(
            tts_stream_pcm=_bool_from_env("ATLAS_TTS_STREAM_PCM", speech_model == "phonon-31m-en"),
            streaming_asr_url=os.environ.get("ATLAS_STREAMING_ASR_URL") or None,
            torch_base_url=torch_url,
            torch_api_key=os.environ.get("ATLAS_TORCH_API_KEY") or None,
            voice_base_url=voice_url,
            host=os.environ.get(
                "ATLAS_REALTIME_HOST",
                os.environ.get("ATLAS_VOICE_HOST", "127.0.0.1"),
            ),
            port=int(os.environ.get("ATLAS_VOICE_PORT", "8787")),
            data_dir=_path_from_env("ATLAS_VOICE_DATA_DIR", "./data"),
            models_dir=_path_from_env("ATLAS_VOICE_MODELS_DIR", "./models"),
            hf_cache_dir=_path_from_env("ATLAS_VOICE_HF_CACHE", "./cache/huggingface"),
            whisperx_model=os.environ.get("WHISPERX_MODEL", "large-v3-turbo"),
            whisperx_device=os.environ.get("WHISPERX_DEVICE", "cuda"),
            whisperx_compute_type=os.environ.get("WHISPERX_COMPUTE_TYPE", "float16"),
            pyannote_model=os.environ.get(
                "PYANNOTE_MODEL", "pyannote/speaker-diarization-community-1"
            ),
            hf_token=os.environ.get("HF_TOKEN") or None,
            llm_base_url=f"{torch_url}/chat/completions" if torch_url else os.environ["LLM_BASE_URL"],
            llm_model=os.environ.get("LLM_MODEL", "torch" if torch_url else "qwen-local"),
            llm_temperature=float(os.environ.get("LLM_TEMPERATURE", "0.2")),
            llm_max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "1200")),
            stub_mode=_bool_from_env("ATLAS_VOICE_STUB_MODE", False),
            allow_single_speaker_fallback=_bool_from_env(
                "ATLAS_VOICE_ALLOW_SINGLE_SPEAKER_FALLBACK", False
            ),
            asr_provider=os.environ.get("ATLAS_VOICE_ASR_PROVIDER", "whisperx").strip().lower(),
            asr_model=os.environ.get("ATLAS_VOICE_ASR_MODEL") or None,
            diarization_provider=os.environ.get("ATLAS_VOICE_DIARIZATION_PROVIDER", "pyannote")
            .strip()
            .lower(),
            nemo_source_lang=os.environ.get("ATLAS_VOICE_NEMO_SOURCE_LANG", "en"),
            nemo_target_lang=os.environ.get("ATLAS_VOICE_NEMO_TARGET_LANG", "en"),
            vibevoice_model=os.environ.get(
                "ATLAS_VOICE_VIBEVOICE_MODEL", "microsoft/VibeVoice-ASR"
            ),
            vibevoice_max_new_tokens=int(
                os.environ.get("ATLAS_VOICE_VIBEVOICE_MAX_NEW_TOKENS", "32768")
            ),
            hyprwhspr_endpoint=os.environ.get("ATLAS_VOICE_HYPRWHSPR_ENDPOINT") or None,
            hyprwhspr_health_url=os.environ.get("ATLAS_VOICE_HYPRWHSPR_HEALTH_URL") or None,
            hyprwhspr_vad_endpoint=os.environ.get("ATLAS_VOICE_HYPRWHSPR_VAD_ENDPOINT") or None,
            hyprwhspr_cli=os.environ.get("ATLAS_VOICE_HYPRWHSPR_CLI", "hyprwhspr"),
            hyprwhspr_timeout=float(os.environ.get("ATLAS_VOICE_HYPRWHSPR_TIMEOUT", "10")),
            realtime_asr_prefer_hyprwhspr=_bool_from_env(
                "ATLAS_VOICE_REALTIME_ASR_PREFER_HYPRWHSPR", True
            ),
            realtime_asr_fallback_provider=os.environ.get(
                "ATLAS_VOICE_REALTIME_ASR_FALLBACK_PROVIDER", "faster-whisper"
            )
            .strip()
            .lower(),
            faster_whisper_model=os.environ.get(
                "ATLAS_VOICE_FASTER_WHISPER_MODEL",
                os.environ.get("WHISPERX_MODEL", "large-v3-turbo"),
            ),
            default_quality_tier=os.environ.get(
                "ATLAS_VOICE_DEFAULT_QUALITY_TIER", "torch"
            ).strip().lower(),
            quality_light_asr_provider=os.environ.get(
                "ATLAS_VOICE_LIGHT_ASR_PROVIDER", "faster-whisper"
            ).strip().lower(),
            quality_light_asr_model=os.environ.get(
                "ATLAS_VOICE_LIGHT_ASR_MODEL", "tiny.en"
            ).strip(),
            quality_torch_asr_provider=os.environ.get(
                "ATLAS_VOICE_TORCH_ASR_PROVIDER", "faster-whisper"
            ).strip().lower(),
            quality_torch_asr_model=os.environ.get(
                "ATLAS_VOICE_TORCH_ASR_MODEL", "large-v3-turbo"
            ).strip(),
            quality_fire_asr_provider=os.environ.get(
                "ATLAS_VOICE_FIRE_ASR_PROVIDER", "whisperx"
            ).strip().lower(),
            quality_fire_asr_model=os.environ.get(
                "ATLAS_VOICE_FIRE_ASR_MODEL", "large-v3"
            ).strip(),
            asr_beam_size=max(
                int(os.environ.get("ATLAS_VOICE_ASR_BEAM_SIZE", "1")), 1
            ),
            audio_cleanup=os.environ.get("ATLAS_VOICE_AUDIO_CLEANUP", "none")
            .strip()
            .lower(),
            assistant_config_path=_path_from_env(
                "ATLAS_VOICE_ASSISTANT_CONFIG", "./config/atlas.assistant.yaml"
            ),
            assistant_enabled=_bool_from_env(
                "ATLAS_ASSISTANT_ENABLED",
                _bool_from_env("ATLAS_VOICE_ASSISTANT_ENABLED", False),
            ),
            tts_provider=os.environ.get("ATLAS_VOICE_TTS_PROVIDER", "local-http" if voice_url else "none").strip().lower(),
            tts_base_url=os.environ.get(
                "ATLAS_TTS_BASE_URL",
                os.environ.get(
                    "ATLAS_VOICE_TTS_BASE_URL",
                    f"{voice_url}/audio/speech" if voice_url else "http://127.0.0.1:8008/v1/audio/speech",
                ),
            ).rstrip("/"),
            tts_health_url=os.environ.get(
                "ATLAS_TTS_HEALTH_URL",
                os.environ.get("ATLAS_VOICE_TTS_HEALTH_URL", speech_health),
            ).rstrip("/"),
            tts_model=speech_model,
            tts_voice=os.environ.get("ATLAS_TTS_VOICE") or ("default" if voice_url else "Aiden"),
            tts_response_format=os.environ.get("ATLAS_TTS_RESPONSE_FORMAT", "wav").strip().lower(),
            tts_timeout=float(os.environ.get("ATLAS_TTS_TIMEOUT", "60")),
            tts_health_timeout=float(os.environ.get("ATLAS_TTS_HEALTH_TIMEOUT", "2")),
            piper_executable=os.environ.get("ATLAS_VOICE_PIPER_EXECUTABLE", "piper"),
            piper_voice=os.environ.get("ATLAS_VOICE_PIPER_VOICE") or None,
            realtime_audio_sample_rate=int(
                os.environ.get("ATLAS_VOICE_REALTIME_AUDIO_SAMPLE_RATE", "24000")
            ),
            realtime_audio_channels=int(os.environ.get("ATLAS_VOICE_REALTIME_AUDIO_CHANNELS", "1")),
            realtime_vad_enabled=_bool_from_env("ATLAS_VOICE_REALTIME_VAD_ENABLED", True),
            realtime_vad_provider=os.environ.get(
                "ATLAS_VOICE_REALTIME_VAD_PROVIDER", "energy"
            ).strip().lower(),
            realtime_vad_threshold=float(
                os.environ.get("ATLAS_VOICE_REALTIME_VAD_THRESHOLD", "500")
            ),
            realtime_vad_min_speech_ms=int(
                os.environ.get("ATLAS_VOICE_REALTIME_VAD_MIN_SPEECH_MS", VAD_MIN_SPEECH_MS)
            ),
            realtime_vad_silence_ms=int(
                os.environ.get("ATLAS_VOICE_REALTIME_VAD_SILENCE_MS", VAD_SILENCE_MS)
            ),
            web_search_enabled=_bool_from_env("ATLAS_VOICE_WEB_SEARCH_ENABLED", False),
            web_search_provider=os.environ.get(
                "ATLAS_VOICE_WEB_SEARCH_PROVIDER", "searxng"
            ).strip().lower(),
            web_search_base_url=os.environ.get(
                "ATLAS_VOICE_WEB_SEARCH_BASE_URL", "http://127.0.0.1:8888/search"
            ).rstrip("/"),
            web_search_api_key=(
                os.environ.get("ATLAS_VOICE_WEB_SEARCH_API_KEY")
                or os.environ.get("BRAVE_SEARCH_API_KEY")
                or None
            ),
            web_search_timeout=max(
                float(os.environ.get("ATLAS_VOICE_WEB_SEARCH_TIMEOUT", "1.5")), 0.1
            ),
            web_search_max_results=max(
                min(int(os.environ.get("ATLAS_VOICE_WEB_SEARCH_MAX_RESULTS", "4")), 10), 1
            ),
            web_search_cache_ttl_seconds=max(
                float(os.environ.get("ATLAS_VOICE_WEB_SEARCH_CACHE_TTL_SECONDS", "300")), 0.0
            ),
            ambient_source=os.environ.get("ATLAS_VOICE_AMBIENT_SOURCE", "mic"),
            ambient_mode=os.environ.get("ATLAS_VOICE_AMBIENT_MODE", "ambient").strip().lower(),
            ambient_chunk_seconds=float(os.environ.get("ATLAS_VOICE_AMBIENT_CHUNK_SECONDS", "15")),
            ambient_poll_seconds=float(os.environ.get("ATLAS_VOICE_AMBIENT_POLL_SECONDS", "2")),
            ambient_mic_device=os.environ.get("ATLAS_VOICE_AMBIENT_MIC_DEVICE", "default"),
            ambient_vad_provider=os.environ.get("ATLAS_VOICE_AMBIENT_VAD_PROVIDER", "auto")
            .strip()
            .lower(),
            ambient_vad_fallback_provider=os.environ.get(
                "ATLAS_VOICE_AMBIENT_VAD_FALLBACK_PROVIDER", "energy"
            )
            .strip()
            .lower(),
            ambient_vad_threshold=float(os.environ.get("ATLAS_VOICE_AMBIENT_VAD_THRESHOLD", "500")),
            ambient_min_speech_seconds=float(
                os.environ.get("ATLAS_VOICE_AMBIENT_MIN_SPEECH_SECONDS", "0.4")
            ),
            ambient_retain_audio=_bool_from_env("ATLAS_VOICE_AMBIENT_RETAIN_AUDIO", False),
            ambient_raw_audio_retention_days=max(
                float(os.environ.get("ATLAS_VOICE_AMBIENT_RAW_AUDIO_RETENTION_DAYS", "0")),
                0.0,
            ),
            ambient_transcript_retention_days=_optional_int_from_env(
                "ATLAS_VOICE_AMBIENT_TRANSCRIPT_RETENTION_DAYS"
            ),
            configured_env=configured_env,
        )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "atlas_voice.sqlite"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def originals_dir(self) -> Path:
        return self.data_dir / "originals"

    @property
    def normalized_dir(self) -> Path:
        return self.data_dir / "normalized"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.inbox_dir,
            self.originals_dir,
            self.normalized_dir,
            self.artifacts_dir,
            self.models_dir / "asr",
            self.models_dir / "diarization",
            self.models_dir / "llm",
            self.hf_cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
