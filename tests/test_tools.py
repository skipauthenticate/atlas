import asyncio

import pytest

from atlas.config import Settings
from atlas.store import Store
from atlas.tools import builtin, call, registry


@pytest.fixture
def ctx(tmp_path):
    events = []
    c = builtin.Context(
        Settings(), Store(tmp_path / "t.db"), None, announce=events.append, changed=lambda: None
    )
    c.events = events
    return c


@pytest.mark.parametrize(
    ("expr", "result"),
    [
        ("2 + 3 * 4", "14"),
        ("15% of 80", "12"),
        ("sqrt(16) ^ 2", "16"),
        ("1/3", "0.3333333333"),
        ("1,000 * 3", "3000"),
    ],
)
def test_calculate(expr, result):
    assert builtin.calculate(expr).endswith(f"= {result}")


@pytest.mark.parametrize("expr", ["__import__('os')", "2 ** 99999", "open('x')", "1/0"])
def test_calculate_refuses_anything_but_arithmetic(expr):
    assert builtin.calculate(expr).startswith("Could not calculate")


def test_convert():
    assert builtin.convert(10, "miles", "km") == "10 miles = 16.09 km"
    assert builtin.convert(212, "°F", "celsius") == "212 °F = 100 celsius"
    assert builtin.convert(2, "cups", "ml") == "2 cups = 473.2 ml"
    assert builtin.convert(1, "kg", "km").startswith("Cannot")


def test_lists(ctx):
    assert builtin.list_items(ctx, "add", "Shopping", "oat milk") == "Added oat milk to shopping."
    builtin.list_items(ctx, "add", "shopping", "eggs")
    assert builtin.list_items(ctx, "remove", "shopping", "milk").startswith("Removed")
    assert builtin.list_items(ctx, "show", "shopping", "") == "shopping: eggs"
    assert builtin.list_items(ctx, "show", "todo", "") == "The todo list is empty."


async def test_timer_rings_and_cancels(ctx):
    assert builtin.timer(ctx, "set", 0.05, "tea") == "Timer set for 0 seconds (tea)."
    builtin.timer(ctx, "set", 60, "pasta")
    assert "pasta: 1 minute left" in builtin.timer(ctx, "list")
    await asyncio.sleep(0.1)
    assert ctx.events == ["Your tea timer is done."]
    assert builtin.timer(ctx, "cancel", label="pasta") == "Cancelled 1 timer."
    assert builtin.timer(ctx, "list") == "No timers are running."


async def test_call_reports_bad_input_to_the_model(ctx):
    tools = registry(ctx)
    assert await call(tools, "nope", "{}") == "Error: there is no tool named nope."
    assert (
        await call(tools, "calculate", "not json") == "Error: the arguments were not a JSON object."
    )
    assert await call(tools, "calculate", '{"x": 1}') == "Error: wrong arguments for calculate."
    assert (await call(tools, "calculate", '{"expression": "6*7"}')).endswith("= 42")
    assert "web_search" not in tools  # off unless configured
