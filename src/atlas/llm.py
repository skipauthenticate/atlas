"""Stream replies from an OpenAI-compatible chat server such as Torch."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

from .config import Settings


class ProviderError(Exception):
    """A model or speech server is unreachable or refused a request; the text is for people."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str = ""

    def as_message(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments or "{}"},
        }


@dataclass
class Delta:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)


class ChatModel:
    def __init__(self, settings: Settings, http: httpx.AsyncClient) -> None:
        self.url = settings.llm_url
        self.model = settings.llm_model
        self.max_tokens = settings.max_reply_tokens
        self.http = http
        self.headers = {"Authorization": f"Bearer {settings.llm_key}"} if settings.llm_key else {}
        # Voice replies skip thinking. Servers that don't know the field drop it after one 400.
        self.extra: dict = {"reasoning_effort": "none"}

    async def health(self) -> dict:
        try:
            model = await self.model_id()
        except ProviderError as error:
            return {"ok": False, "url": self.url, "error": str(error)}
        return {"ok": True, "url": self.url, "model": model}

    async def model_id(self) -> str:
        if self.model:
            return self.model
        try:
            response = await self.http.get(f"{self.url}/models", headers=self.headers, timeout=3)
            response.raise_for_status()
            self.model = response.json()["data"][0]["id"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
            raise ProviderError(f"No chat model answers at {self.url}.") from error
        return self.model

    async def warm(self, messages: list[dict], tools: list[dict]) -> None:
        """Read the prompt once so the server's prefix cache holds it for the first turn."""
        async for _ in self.stream(messages, tools, max_tokens=1):
            pass

    async def stream(
        self, messages: list[dict], tools: list[dict], max_tokens: int | None = None
    ) -> AsyncIterator[Delta]:
        body = {
            "model": await self.model_id(),
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": 0.6,
            **({"tools": tools} if tools else {}),
            **self.extra,
        }
        calls: dict[int, ToolCall] = {}
        try:
            async with self.http.stream(
                "POST",
                f"{self.url}/chat/completions",
                json=body,
                headers=self.headers,
                timeout=httpx.Timeout(60, connect=3),
            ) as response:
                if response.status_code == 400 and self.extra:
                    detail = (await response.aread()).decode(errors="replace")
                    if "reasoning" in detail:
                        self.extra = {}
                        async for delta in self.stream(messages, tools, max_tokens):
                            yield delta
                        return
                if response.status_code >= 400:
                    detail = (await response.aread()).decode(errors="replace")[:300]
                    raise ProviderError(f"The chat model refused the request: {detail}")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    choice = (json.loads(data).get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    for part in delta.get("tool_calls") or []:
                        call = calls.setdefault(
                            part.get("index", 0), ToolCall(part.get("id", ""), "")
                        )
                        fn = part.get("function") or {}
                        call.id = part.get("id") or call.id
                        call.name += fn.get("name") or ""
                        call.arguments += fn.get("arguments") or ""
                    if delta.get("content"):
                        yield Delta(text=delta["content"])
        except httpx.HTTPError as error:
            raise ProviderError(f"Lost the chat model at {self.url}.") from error
        if calls:
            for i, call in calls.items():
                call.id = call.id or f"call_{i}"
            yield Delta(calls=list(calls.values()))
