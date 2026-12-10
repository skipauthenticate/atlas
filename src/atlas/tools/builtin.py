"""Built-in tools: time, weather, arithmetic, units, timers, lists and optional web search."""

from __future__ import annotations

import ast
import asyncio
import math
import operator
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from ..config import Settings
from ..store import Store


@dataclass
class Timer:
    id: int
    label: str
    ends: float  # time.time()
    task: asyncio.Task | None = None

    def public(self) -> dict:
        return {"id": self.id, "label": self.label, "ends": self.ends}


@dataclass
class Context:
    settings: Settings
    store: Store
    http: httpx.AsyncClient
    announce: Callable[[str], None]  # say something unprompted, e.g. a finished timer
    changed: Callable[[], None]  # timers or lists changed: refresh what the page shows
    timers: dict[int, Timer] = field(default_factory=dict)
    next_timer: int = 1


def specs(ctx: Context) -> list[dict]:
    def obj(required: list[str] | None = None, **props) -> dict:
        return {"type": "object", "properties": props, "required": required or []}

    def s(description: str, **extra) -> dict:
        return {"type": "string", "description": description, **extra}

    out = [
        dict(
            name="get_time",
            description="The current date and time, here or in a time zone.",
            parameters=obj(timezone=s("IANA zone such as Europe/Paris; empty for local time")),
            run=lambda timezone="": get_time(timezone),
            filler="",
        ),
        dict(
            name="get_weather",
            description="Current weather and a 3-day forecast for a place.",
            parameters=obj(["location"], location=s("City name; empty for the user's home")),
            run=lambda location="": get_weather(ctx, location),
            filler="Let me check.",
        ),
        dict(
            name="calculate",
            description="Evaluate arithmetic exactly. Supports + - * / ** %, "
            "sqrt, sin, cos, log, pi, and 'X% of Y'.",
            parameters=obj(["expression"], expression=s("e.g. (17.5 * 3) / 4 or 15% of 80")),
            run=lambda expression: _now(calculate(expression)),
            filler="Let's see.",
        ),
        dict(
            name="convert_units",
            description="Convert a quantity between units of length, mass, "
            "volume, temperature, speed or time.",
            parameters=obj(
                ["value", "from_unit", "to_unit"],
                value={"type": "number"},
                from_unit=s("e.g. mi, kg, cup, F"),
                to_unit=s("e.g. km, lb, ml, C"),
            ),
            run=lambda value, from_unit, to_unit: _now(convert(value, from_unit, to_unit)),
            filler="Let's see.",
        ),
        dict(
            name="timer",
            description="Set, cancel or list countdown timers. Atlas speaks up when one ends.",
            parameters=obj(
                ["action"],
                action=s("set, cancel or list", enum=["set", "cancel", "list"]),
                seconds={"type": "number", "description": "duration, for set"},
                label=s("what it is for, e.g. pasta"),
            ),
            run=lambda action, seconds=0, label="": _now(timer(ctx, action, seconds, label)),
            filler="Okay.",
        ),
        dict(
            name="list_items",
            description="Add to, remove from, or read one of the user's lists "
            "(shopping, todo, notes, or any name). Lists are kept between conversations.",
            parameters=obj(
                ["action", "list"],
                action=s("add, remove or show", enum=["add", "remove", "show"]),
                list=s("list name, e.g. shopping"),
                item=s("the item, for add or remove"),
            ),
            run=lambda action, list, item="": _now(list_items(ctx, action, list, item)),
            filler="Okay.",
        ),
    ]
    if ctx.settings.search in ("brave", "searxng"):
        out.append(
            dict(
                name="web_search",
                description="Search the web for recent or specific facts.",
                parameters=obj(["query"], query=s("search terms")),
                run=lambda query: web_search(ctx, query),
                filler="Let me look that up.",
            )
        )
    return out


async def _now(value: str) -> str:
    return value


async def get_time(timezone: str = "") -> str:
    try:
        now = datetime.now(ZoneInfo(timezone)) if timezone else datetime.now().astimezone()
    except (ZoneInfoNotFoundError, ValueError):
        return f"Unknown time zone {timezone!r}."
    return now.strftime("%A %d %B %Y, %H:%M %Z").strip()


_WEATHER = {
    0: "clear",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "showers",
    81: "showers",
    82: "heavy showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "thunderstorms with hail",
}


async def get_weather(ctx: Context, location: str = "") -> str:
    place = location.strip() or ctx.settings.home
    if not place:
        return "No location given and no home city set (ATLAS_HOME)."
    found = (
        await ctx.http.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": place, "count": 1},
            timeout=4,
        )
    ).json()
    if not found.get("results"):
        return f"Could not find a place called {place}."
    p = found["results"][0]
    data = (
        await ctx.http.get(
            "https://api.open-meteo.com/v1/forecast",
            timeout=4,
            params={
                "latitude": p["latitude"],
                "longitude": p["longitude"],
                "timezone": "auto",
                "current": "temperature_2m,weather_code,wind_speed_10m",
                "forecast_days": 3,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
            },
        )
    ).json()
    c, d = data["current"], data["daily"]
    lines = [
        f"{p['name']}, {p.get('country', '')}: now {c['temperature_2m']:.0f}°C "
        f"({c['temperature_2m'] * 9 / 5 + 32:.0f}°F), {_WEATHER.get(c['weather_code'], 'mixed')}, "
        f"wind {c['wind_speed_10m']:.0f} km/h."
    ]
    for i, day in enumerate(d["time"]):
        lines.append(
            f"{day}: {_WEATHER.get(d['weather_code'][i], 'mixed')}, "
            f"{d['temperature_2m_min'][i]:.0f} to {d['temperature_2m_max'][i]:.0f}°C, "
            f"{d['precipitation_probability_max'][i]}% chance of rain."
        )
    return "\n".join(lines)


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_NAMES = {
    "pi": math.pi,
    "e": math.e,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
}


def calculate(expression: str) -> str:
    text = expression.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*", r"(\1/100)*", text, flags=re.I)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _NAMES:
            return _NAMES[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = _NAMES.get(node.func.id)
            if callable(fn):
                return fn(*[ev(a) for a in node.args])
        raise ValueError("only arithmetic is allowed")

    try:
        value = ev(ast.parse(text, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError) as error:
        return f"Could not calculate {expression!r}: {error}."
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return f"{expression} = {round(value, 10) if isinstance(value, float) else value}"


# Factor to the base unit of each dimension.
_UNITS: dict[str, tuple[str, float]] = {}
for dim, table in {
    "length": {
        "m": 1,
        "km": 1e3,
        "cm": 0.01,
        "mm": 1e-3,
        "mi": 1609.344,
        "mile": 1609.344,
        "yd": 0.9144,
        "ft": 0.3048,
        "foot": 0.3048,
        "feet": 0.3048,
        "in": 0.0254,
        "inch": 0.0254,
    },
    "mass": {
        "kg": 1,
        "g": 1e-3,
        "mg": 1e-6,
        "lb": 0.45359237,
        "pound": 0.45359237,
        "oz": 0.028349523125,
        "ounce": 0.028349523125,
        "st": 6.35029318,
        "t": 1000,
    },
    "volume": {
        "l": 1,
        "liter": 1,
        "litre": 1,
        "ml": 1e-3,
        "gal": 3.785411784,
        "gallon": 3.785411784,
        "qt": 0.946352946,
        "pt": 0.473176473,
        "cup": 0.2365882365,
        "floz": 0.0295735295625,
        "tbsp": 0.01478676478125,
        "tsp": 0.00492892159375,
    },
    "speed": {
        "m/s": 1,
        "km/h": 1 / 3.6,
        "kph": 1 / 3.6,
        "mph": 0.44704,
        "kn": 0.514444,
        "knot": 0.514444,
    },
    "time": {
        "s": 1,
        "sec": 1,
        "second": 1,
        "min": 60,
        "minute": 60,
        "h": 3600,
        "hr": 3600,
        "hour": 3600,
        "day": 86400,
        "week": 604800,
    },
}.items():
    _UNITS.update({name: (dim, factor) for name, factor in table.items()})


def _unit(name: str) -> str:
    u = name.strip().lower().replace(" ", "").replace("°", "").replace(".", "")
    u = {"celsius": "c", "fahrenheit": "f", "kelvin": "k"}.get(u, u)
    return next((c for c in (u, u.removesuffix("es"), u.removesuffix("s")) if c in _UNITS), u)


def convert(value: float, from_unit: str, to_unit: str) -> str:
    a, b = _unit(from_unit), _unit(to_unit)
    temps = {"c": (1, 0), "f": (5 / 9, -32 * 5 / 9), "k": (1, -273.15)}  # to Celsius: x*m + k
    if a in temps and b in temps:
        celsius = value * temps[a][0] + temps[a][1]
        result = (celsius - temps[b][1]) / temps[b][0]
    elif a in _UNITS and b in _UNITS and _UNITS[a][0] == _UNITS[b][0]:
        result = value * _UNITS[a][1] / _UNITS[b][1]
    else:
        return f"Cannot convert {from_unit} to {to_unit}."
    return f"{value:g} {from_unit} = {result:.4g} {to_unit}"


def _duration(seconds: float) -> str:
    seconds = round(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    parts = [
        f"{h} hour{'s' * (h != 1)}" * bool(h),
        f"{m} minute{'s' * (m != 1)}" * bool(m),
        f"{s} second{'s' * (s != 1)}" * bool(s),
    ]
    return " ".join(p for p in parts if p) or "0 seconds"


def timer(ctx: Context, action: str, seconds: float = 0, label: str = "") -> str:
    if action == "list":
        if not ctx.timers:
            return "No timers are running."
        return "; ".join(
            f"{t.label or 'timer'}: {_duration(t.ends - time.time())} left"
            for t in ctx.timers.values()
        )
    if action == "cancel":
        match = [t for t in ctx.timers.values() if not label or label.lower() in t.label.lower()]
        if not match:
            return "No such timer."
        for t in match:
            t.task.cancel()
            del ctx.timers[t.id]
        ctx.changed()
        return f"Cancelled {len(match)} timer{'s' * (len(match) != 1)}."
    if action != "set" or not 0 < seconds <= 86400:
        return "Give set with 1 second to 24 hours, cancel, or list."
    t = Timer(ctx.next_timer, label.strip(), time.time() + seconds)
    ctx.next_timer += 1

    async def ring() -> None:
        await asyncio.sleep(seconds)
        ctx.timers.pop(t.id, None)
        ctx.changed()
        ctx.announce(f"Your {t.label + ' ' if t.label else ''}timer is done.")

    t.task = asyncio.create_task(ring())
    ctx.timers[t.id] = t
    ctx.changed()
    return f"Timer set for {_duration(seconds)}{' (' + t.label + ')' if t.label else ''}."


def list_items(ctx: Context, action: str, list_name: str, item: str = "") -> str:
    name = list_name.strip().lower() or "notes"
    if action == "show":
        items = ctx.store.lists().get(name, [])
        return f"The {name} list is empty." if not items else f"{name}: " + "; ".join(items)
    if not item.strip():
        return "Say which item."
    if action == "add":
        ctx.store.add_item(name, item)
        ctx.changed()
        return f"Added {item} to {name}."
    if action == "remove":
        found = ctx.store.remove_item(name, item)
        ctx.changed()
        return f"Removed {item} from {name}." if found else f"{item} is not on {name}."
    return "Use add, remove or show."


async def web_search(ctx: Context, query: str) -> str:
    st = ctx.settings
    if st.search == "brave":
        data = (
            await ctx.http.get(
                "https://api.search.brave.com/res/v1/web/search",
                timeout=4,
                params={"q": query, "count": 5},
                headers={"X-Subscription-Token": st.search_key},
            )
        ).json()
        hits = [
            (r.get("title", ""), r.get("description", ""))
            for r in data.get("web", {}).get("results", [])
        ]
    else:
        data = (
            await ctx.http.get(
                f"{st.searxng_url}/search", timeout=4, params={"q": query, "format": "json"}
            )
        ).json()
        hits = [(r.get("title", ""), r.get("content", "")) for r in data.get("results", [])]
    if not hits:
        return f"No results for {query!r}."
    clean = lambda t: re.sub(r"<[^>]+>", "", t)[:300]  # noqa: E731
    return "\n".join(f"- {clean(t)}: {clean(d)}" for t, d in hits[:5])
