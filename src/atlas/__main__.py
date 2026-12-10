"""Command line: `atlas` serves the app; `atlas check` tests the connections."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

import httpx

from . import __version__
from .config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(prog="atlas", description="Atlas voice assistant.")
    parser.add_argument("command", nargs="?", default="serve", choices=("serve", "check"))
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--version", action="version", version=f"atlas {__version__}")
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.command == "check":
        sys.exit(asyncio.run(check(settings)))
    import uvicorn

    from .app import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    host, port = args.host or settings.host, args.port or settings.port
    print(f"Atlas {__version__} on http://{'localhost' if host == '127.0.0.1' else host}:{port}")
    uvicorn.run(
        create_app(settings), host=host, port=port, log_level="warning", ws_max_size=1 << 20
    )


async def check(settings: Settings) -> int:
    from .llm import ChatModel
    from .speech import Speech

    async with httpx.AsyncClient() as http:
        llm, speech = await asyncio.gather(
            ChatModel(settings, http).health(), Speech(settings, http).health()
        )
    ok = True
    for name, info, fix in (
        ("Chat model", llm, "Start torch-server, or set ATLAS_LLM_URL."),
        ("Speech", speech, "Start atlas-speech, or set ATLAS_SPEECH_URL."),
    ):
        if info["ok"]:
            detail = info.get("model") or f"{info.get('stt_model')} + {info.get('tts_model')}"
            print(f"ok    {name}: {detail} at {info['url']}")
        else:
            ok = False
            print(f"fail  {name}: {info['error']} {fix}")
    return 0 if ok else 1


if __name__ == "__main__":
    main()
