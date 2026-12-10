"""Conversations and lists, in one SQLite file under the data directory."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY, conversation TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  message TEXT NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation, id);
CREATE TABLE IF NOT EXISTS items (
  id INTEGER PRIMARY KEY, list TEXT NOT NULL, text TEXT NOT NULL, created REAL NOT NULL);
"""


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    # Conversations hold OpenAI-style messages, so a reload sends the model exactly what it saw.
    def conversations(self, limit: int = 100) -> list[dict]:
        rows = self.db.execute(
            "SELECT id, title, updated FROM conversations ORDER BY updated DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]

    def messages(self, conversation: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT message FROM messages WHERE conversation = ? ORDER BY id", (conversation,)
        )
        return [json.loads(r["message"]) for r in rows]

    def exists(self, conversation: str) -> bool:
        return bool(
            self.db.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation,)).fetchone()
        )

    def append(self, conversation: str | None, messages: list[dict]) -> str:
        now = time.time()
        if conversation is None or not self.exists(conversation):
            first = next((m["content"] for m in messages if m["role"] == "user"), "Conversation")
            conversation = conversation or uuid.uuid4().hex[:12]
            title = first if len(first) <= 60 else first[:57].rsplit(" ", 1)[0] + "…"
            self.db.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?)", (conversation, title, now, now)
            )
        with self.db:
            self.db.executemany(
                "INSERT INTO messages (conversation, message, created) VALUES (?, ?, ?)",
                [(conversation, json.dumps(m), now) for m in messages],
            )
            self.db.execute(
                "UPDATE conversations SET updated = ? WHERE id = ?", (now, conversation)
            )
        return conversation

    def delete(self, conversation: str) -> None:
        self.db.execute("DELETE FROM conversations WHERE id = ?", (conversation,))

    # Lists: "shopping", "todo", "notes" ... one table, one row per item.
    def add_item(self, list_name: str, text: str) -> None:
        self.db.execute(
            "INSERT INTO items (list, text, created) VALUES (?, ?, ?)",
            (list_name.strip().lower(), text.strip(), time.time()),
        )

    def remove_item(self, list_name: str, text: str) -> bool:
        row = self.db.execute(
            "SELECT id FROM items WHERE list = ? AND lower(text) LIKE ? ORDER BY id LIMIT 1",
            (list_name.strip().lower(), f"%{text.strip().lower()}%"),
        ).fetchone()
        if row:
            self.db.execute("DELETE FROM items WHERE id = ?", (row["id"],))
        return bool(row)

    def lists(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for row in self.db.execute("SELECT list, text FROM items ORDER BY list, id"):
            out.setdefault(row["list"], []).append(row["text"])
        return out
