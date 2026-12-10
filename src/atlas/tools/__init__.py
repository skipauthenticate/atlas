"""Tools the model can call. Each is a schema plus an async function returning a short string."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from . import builtin


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[..., Awaitable[str]]
    # Spoken while the tool runs, if the reply has said nothing yet.
    filler: str = "One moment."

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def registry(context: builtin.Context) -> dict[str, Tool]:
    return {spec["name"]: Tool(**spec) for spec in builtin.specs(context)}


async def call(tools: dict[str, Tool], name: str, arguments: str) -> str:
    tool = tools.get(name)
    if tool is None:
        return f"Error: there is no tool named {name}."
    try:
        args = json.loads(arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError
    except ValueError:
        return "Error: the arguments were not a JSON object."
    try:
        async with asyncio.timeout(8):
            return await tool.run(**args)
    except TypeError:
        return f"Error: wrong arguments for {name}."
    except TimeoutError:
        return f"Error: {name} took too long."
    except Exception as error:  # noqa: BLE001 - the model gets the failure, the call goes on
        return f"Error: {error}"
