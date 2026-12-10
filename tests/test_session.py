"""Whole conversations against fake model and speech servers."""

import asyncio
import struct

import pytest

from atlas.config import Settings
from atlas.llm import Delta, ToolCall
from atlas.session import Services, Session
from atlas.store import Store
from atlas.tools import builtin, registry

PCM = b"\x01\x00" * 2400  # 100 ms at 24 kHz


class FakeLLM:
    def __init__(self):
        self.replies: list[list[Delta]] = []
        self.requests: list[list[dict]] = []
        self.delay = 0.0

    async def stream(self, messages, tools, max_tokens=None):
        if max_tokens == 1:
            return
        self.requests.append(messages)
        for delta in self.replies.pop(0) if self.replies else [Delta("Okay.")]:
            await asyncio.sleep(self.delay)
            yield delta

    async def warm(self, messages, tools):
        pass


class FakeRecognition:
    def __init__(self, result, on_partial):
        self.result, self.on_partial = result, on_partial

    def feed(self, pcm):
        pass

    def flush(self):
        self.flushes = getattr(self, "flushes", 0) + 1

    async def finish(self):
        return self.result

    async def close(self):
        pass


class FakeSpeech:
    def __init__(self):
        self.heard: list[tuple[str, float | None]] = []
        self.said: list[str] = []
        self.current: FakeRecognition | None = None

    def listen(self, on_partial):
        self.current = FakeRecognition(self.heard.pop(0), on_partial)
        return self.current

    async def say(self, text):
        self.said.append(text)
        for _ in range(5):  # 500 ms of audio per piece
            yield PCM


class Client:
    def __init__(self, tmp_path):
        self.llm, self.speech = FakeLLM(), FakeSpeech()
        store = Store(tmp_path / "a.db")
        ctx = builtin.Context(
            Settings(), store, None, announce=lambda t: None, changed=lambda: None
        )
        self.services = Services(self.llm, self.speech, store, registry(ctx))
        self.events: list[dict] = []
        self.audio: list[tuple[int, bytes]] = []
        self.session = Session(self.services, self._json, self._bytes, None)

    async def _json(self, event):
        self.events.append(event)

    async def _bytes(self, data):
        self.audio.append((struct.unpack("<I", data[:4])[0], data[4:]))

    async def say(self, text, p=0.9):
        self.speech.heard.append((text, p))
        await self.session.on_speech_start()
        await self.session.on_speech_end()

    def kinds(self):
        return [e["type"] for e in self.events]

    async def settle(self, seconds=0.05):
        await asyncio.sleep(seconds)

    async def play_all(self):
        r = self.session.response
        if r:
            self.session.on_playback(r.id, "ended", 10_000)
        await self.settle()


@pytest.fixture
def client(tmp_path):
    return Client(tmp_path)


async def test_a_finished_question_gets_a_spoken_reply(client):
    client.llm.replies = [[Delta("Sure thing. "), Delta("It is sunny in Paris today.")]]
    await client.say("What's the weather in Paris?")
    await client.settle()
    assert client.events[0] == {"type": "user.final", "text": "What's the weather in Paris?"}
    assert client.speech.said == ["Sure thing.", "It is sunny in Paris today."]
    assert {rid for rid, _ in client.audio} == {1}
    await client.play_all()
    history = client.session.history
    assert history[-2:] == [
        {"role": "user", "content": "What's the weather in Paris?"},
        {"role": "assistant", "content": "Sure thing. It is sunny in Paris today."},
    ]
    # Saved: a reload sends the model the same messages.
    assert client.services.store.messages(client.session.conversation) == history[1:]


async def test_a_mid_thought_pause_waits_then_answers_both_parts_together(client):
    await client.say("Set a timer for", p=0.1)
    await client.settle()
    assert "user.final" not in client.kinds()  # still listening
    assert client.events[-1]["waiting"] is True
    assert client.audio == []  # the speculative reply stays quiet
    await client.say("ten minutes")
    await client.settle()
    assert client.events[-1]["type"] == "assistant.start" or "user.final" in client.kinds()
    final = [e for e in client.events if e["type"] == "user.final"]
    assert final == [{"type": "user.final", "text": "Set a timer for ten minutes"}]


async def test_a_speculative_reply_is_adopted_when_the_pause_was_the_end(client):
    client.llm.replies = [[Delta("Ten minutes, starting now.")]]
    await client.say("Start a ten minute timer please, and", p=0.3)
    await client.settle()
    assert client.speech.said == ["Ten minutes, starting now."]  # made while we waited
    assert client.audio == []
    await asyncio.sleep(1.7)  # nothing more was said (the wait at p=0.3 is 1.58 s)
    assert [rid for rid, _ in client.audio][:1] == [1]
    assert len(client.llm.requests) == 1  # no second generation


async def test_a_reply_starts_during_the_pause_and_is_used_when_it_ends(client):
    client.llm.replies = [[Delta("Canberra.")]]
    client.speech.heard.append(("What is the capital of Australia?", 0.95))
    s = client.session
    await s.on_speech_start()
    await s.on_speech_pause()
    assert client.speech.current.flushes == 1
    client.speech.current.on_partial("What is the capital of Australia", True)
    await client.settle()
    assert client.speech.said == ["Canberra."] and client.audio == []  # ready, not sent
    await s.on_speech_end()
    await client.settle()
    assert len(client.llm.requests) == 1  # the early reply was used
    assert (
        client.audio and client.events[-1]["marks"]["first_audio"] <= 0
    )  # sound was ready by the end


async def test_talking_again_after_a_short_pause_drops_the_early_reply(client):
    client.speech.heard.append(("Book a table for two", 0.9))
    s = client.session
    await s.on_speech_start()
    await s.on_speech_pause()
    client.speech.current.on_partial("Book a table", True)
    await s.on_speech_resume()
    await s.on_speech_end()
    await client.settle()
    assert [m[-1]["content"] for m in client.llm.requests][-1] == "Book a table for two"
    assert client.session.speculative is None


async def test_backchannel_over_our_reply_keeps_it_going(client):
    client.llm.replies = [[Delta("Here is a long story about the sea. " * 3)]]
    await client.say("Tell me a story.")
    await client.settle()
    client.session.on_playback(1, "playing", 300)
    await client.say("mm-hmm")
    assert client.events[-1]["type"] == "resume"
    assert "assistant.cancel" not in client.kinds()
    assert client.session.response is not None


async def test_our_own_voice_through_the_microphone_is_not_an_interruption(client):
    client.llm.replies = [[Delta("The museum opens at nine and closes at five on weekdays.")]]
    await client.say("When is the museum open?")
    await client.settle()
    client.session.on_playback(1, "playing", 400)
    await client.say("opens at nine and closes at five")
    assert client.events[-1]["type"] == "resume"
    assert "assistant.cancel" not in client.kinds()


async def test_cutting_in_keeps_only_what_was_heard(client):
    client.llm.replies = [
        [Delta("The first part is here. The second part never gets heard at all.")],
        [Delta("Sure.")],
    ]
    await client.say("Explain it.")
    await client.settle()
    client.session.on_playback(1, "playing", 750)  # the first piece and half the second
    await client.say("Wait, actually make it shorter.")
    await client.settle()
    assert "assistant.cancel" in client.kinds()
    reply = client.session.history[2]["content"]
    assert reply.startswith("The first part is here.") and reply.endswith(" —")
    assert "never gets heard" not in reply
    await client.play_all()
    assert client.session.history[3] == {
        "role": "user",
        "content": "Wait, actually make it shorter.",
    }


async def test_talking_again_before_any_sound_merges_the_turn(client):
    client.llm.delay = 0.05
    await client.say("What's the capital")
    await client.settle(0.01)  # a reply has started but nothing has played
    assert client.session.response is not None
    await client.say("of Australia?")
    await client.settle(0.2)
    assert [e["text"] for e in client.events if e["type"] == "user.final"][-1] == (
        "What's the capital of Australia?"
    )


async def test_stop_goes_quiet_without_a_reply(client):
    client.llm.replies = [[Delta("A very long answer. " * 5)]]
    await client.say("Tell me everything.")
    await client.settle()
    client.session.on_playback(1, "playing", 200)
    await client.say("stop")
    await client.settle()
    assert "assistant.cancel" in client.kinds()
    assert len(client.llm.requests) == 1


async def test_tools_run_with_a_filler_and_their_results_reach_the_model(client):
    client.llm.replies = [
        [
            Delta(
                calls=[
                    ToolCall(
                        "c1", "list_items", '{"action": "add", "list": "shopping", "item": "eggs"}'
                    )
                ]
            )
        ],
        [Delta("Added eggs.")],
    ]
    client.services.phrases["One moment."] = PCM
    client.services.tools["list_items"].filler = "One moment."
    await client.say("Add eggs to my shopping list.")
    await client.settle()
    assert client.services.store.lists() == {"shopping": ["eggs"]}
    assert [e["type"] for e in client.events if e["type"].startswith("tool")] == [
        "tool.call",
        "tool.result",
    ]
    assert client.llm.requests[1][-1] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "Added eggs to shopping.",
    }
    assert client.speech.said == ["Added eggs."]  # the filler came from the cache


async def test_typed_text_can_skip_speech(client):
    await client.session.on_text("hello", speak=False)
    await client.settle()
    assert client.audio == [] and client.speech.said == []
    assert client.session.history[-1] == {"role": "assistant", "content": "Okay."}
