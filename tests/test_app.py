import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from atlas.app import create_app
from atlas.config import Settings
from atlas.session import Services
from atlas.store import Store


class Up:
    features = {"streaming": False, "turn": False}

    async def health(self):
        return {"ok": True, "url": "http://x", "model": "m"}

    async def say(self, text):
        yield b"\x00\x00"

    async def warm(self, messages, tools):
        pass


@pytest.fixture
def client(tmp_path):
    store = Store(tmp_path / "a.db")
    store.append(
        "c1", [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    )
    app = create_app(Settings(data_dir=tmp_path), Services(Up(), Up(), store, {}))
    with TestClient(app) as c:
        yield c


def test_health_and_conversations(client):
    assert client.get("/api/health").json()["ok"] is True
    assert [c["title"] for c in client.get("/api/conversations").json()] == ["hello"]
    assert client.get("/api/conversations/c1").json()["messages"][1]["content"] == "hi"
    assert client.get("/api/conversations/nope").status_code == 404
    assert client.delete("/api/conversations/c1").status_code == 204
    assert client.get("/api/conversations").json() == []


def test_live_session_loads_history_and_refuses_other_sites(client):
    with client.websocket_connect("/api/live?conversation=c1") as ws:
        events = [ws.receive_json(), ws.receive_json()]
        ready = next(e for e in events if e["type"] == "ready")
        assert ready["messages"][0] == {"role": "user", "content": "hello"}
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/api/live", headers={"origin": "http://evil.example"}) as ws,
    ):
        ws.receive_json()
