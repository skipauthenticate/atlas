"""HTTP and WebSocket routes, and the built web app."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse

from . import __version__
from .config import Settings
from .llm import ChatModel
from .session import Services, Session
from .speech import Speech
from .store import Store
from .tools import builtin, registry

WEB = Path(__file__).parent / "web"
log = logging.getLogger("atlas")


def create_app(settings: Settings, services: Services | None = None) -> FastAPI:
    sessions: set[Session] = set()

    def broadcast(event: dict) -> None:
        for s in sessions:
            asyncio.create_task(s.send(event))

    def state() -> dict:
        return {
            "type": "state",
            "lists": app.state.services.store.lists(),
            "timers": [t.public() for t in ctx.timers.values()],
        }

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient() as http:
            nonlocal ctx
            store = Store(settings.data_dir / "atlas.db")
            ctx = builtin.Context(
                settings,
                store,
                http,
                announce=lambda text: [s.announce(text) for s in sessions],
                changed=lambda: broadcast(state()),
            )
            app.state.services = services or Services(
                ChatModel(settings, http),
                Speech(settings, http),
                store,
                registry(ctx),
                settings.home,
            )
            # Learn what the speech service can do, and make the fillers, before the first call.
            svc = app.state.services
            await svc.speech.health()
            fillers = {t.filler for t in svc.tools.values() if t.filler}
            warm = asyncio.gather(*(svc.phrase(f) for f in fillers), return_exceptions=True)
            yield
            warm.cancel()

    ctx: builtin.Context
    app = FastAPI(
        title="Atlas", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None
    )

    @app.get("/api/health")
    async def health():
        svc = app.state.services
        llm, speech = await asyncio.gather(svc.llm.health(), svc.speech.health())
        return {
            "version": __version__,
            "llm": llm,
            "speech": speech,
            "tools": sorted(svc.tools),
            "ok": llm["ok"] and speech["ok"],
        }

    @app.get("/api/conversations")
    async def conversations():
        return app.state.services.store.conversations()

    @app.get("/api/conversations/{cid}")
    async def conversation(cid: str):
        store = app.state.services.store
        if not store.exists(cid):
            raise HTTPException(404, "No such conversation.")
        return {"id": cid, "messages": store.messages(cid)}

    @app.delete("/api/conversations/{cid}", status_code=204)
    async def delete(cid: str):
        app.state.services.store.delete(cid)

    @app.websocket("/api/live")
    async def live(socket: WebSocket, conversation: str | None = None):
        # Browsers send Origin; a page from another site must not drive the microphone session.
        origin = socket.headers.get("origin")
        if origin and urlsplit(origin).netloc != socket.headers.get("host"):
            await socket.close(code=1008)
            return
        await socket.accept()
        store = app.state.services.store
        session = Session(
            app.state.services,
            socket.send_json,
            socket.send_bytes,
            conversation if conversation and store.exists(conversation) else None,
        )
        sessions.add(session)
        warm = asyncio.create_task(session.start())
        await session.send(state())
        try:
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes"):
                    session.on_audio(message["bytes"])
                    continue
                event = json.loads(message.get("text") or "{}")
                kind = event.get("type")
                if kind == "speech.start":
                    await session.on_speech_start()
                elif kind == "speech.end":
                    await session.on_speech_end()
                elif kind == "speech.pause":
                    await session.on_speech_pause()
                elif kind == "speech.resume":
                    await session.on_speech_resume()
                elif (
                    kind == "text" and isinstance(event.get("text"), str) and event["text"].strip()
                ):
                    await session.on_text(event["text"], bool(event.get("speak", True)))
                elif kind == "interrupt":
                    await session.interrupt()
                elif kind == "playback":
                    session.on_playback(
                        int(event.get("id", 0)),
                        str(event.get("state")),
                        float(event.get("played_ms", 0)),
                    )
        except (WebSocketDisconnect, ValueError, RuntimeError):
            pass
        finally:
            sessions.discard(session)
            warm.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await warm
            await session.close()

    @app.get("/{path:path}", include_in_schema=False)
    async def web(path: str):
        if not (WEB / "index.html").is_file():
            return HTMLResponse(
                "<p>The web app isn't built. Run <code>npm --prefix web ci && npm --prefix web run "
                "build</code>, or use the dev server: <code>npm --prefix web run dev</code>.</p>",
                status_code=503,
            )
        file = (WEB / path).resolve()
        if path and file.is_file() and file.is_relative_to(WEB.resolve()):
            return FileResponse(file)
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    return app
