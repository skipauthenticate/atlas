"""Settings, read once from the environment (and a .env file in the working directory)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key, value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8787
    data_dir: Path = Path("data")
    # Chat model: any OpenAI-compatible server. Torch is the default.
    llm_url: str = "http://127.0.0.1:8080/v1"
    llm_key: str = ""
    llm_model: str = ""  # empty: the first model the server lists
    # Speech: an Atlas Speech service, or any server with the same routes.
    speech_url: str = "http://127.0.0.1:8091"
    speech_key: str = ""
    voice: str = "default"
    # Web search is off unless a provider is set: "brave" (key) or "searxng" (URL).
    search: str = ""
    search_key: str = ""
    searxng_url: str = ""
    home: str = ""  # a city, for "the weather here"
    max_reply_tokens: int = 400

    @classmethod
    def from_env(cls) -> Settings:
        _load_dotenv(Path(".env"))
        env = os.environ.get
        return cls(
            host=env("ATLAS_HOST", cls.host),
            port=int(env("ATLAS_PORT", cls.port)),
            data_dir=Path(env("ATLAS_DATA_DIR", str(cls.data_dir))),
            llm_url=env("ATLAS_LLM_URL", cls.llm_url).rstrip("/"),
            llm_key=env("ATLAS_LLM_KEY", ""),
            llm_model=env("ATLAS_LLM_MODEL", ""),
            speech_url=env("ATLAS_SPEECH_URL", cls.speech_url).rstrip("/"),
            speech_key=env("ATLAS_SPEECH_KEY", ""),
            voice=env("ATLAS_VOICE", cls.voice),
            search=env("ATLAS_SEARCH", "").lower(),
            search_key=env("ATLAS_SEARCH_KEY", ""),
            searxng_url=env("ATLAS_SEARXNG_URL", "").rstrip("/"),
            home=env("ATLAS_HOME", ""),
            max_reply_tokens=int(env("ATLAS_MAX_REPLY_TOKENS", cls.max_reply_tokens)),
        )
