"""Run against a local Atlas with the assistant enabled: python tests/browser_conversation.py [URL].

Install Playwright and Chrome. The test uses a simulated microphone and scripted local
WebSocket events. The browser runs the actual Atlas capture and playback code.
"""

import argparse
import base64
import io
import json
import math
import struct
import wave

from playwright.sync_api import expect, sync_playwright


def audio_segment(media_type, seconds=2):
    samples = b"".join(
        struct.pack("<h", round(1200 * math.sin(2 * math.pi * 400 * n / 24000)))
        for n in range(24000 * seconds)
    )
    if media_type == "audio/wav":
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", ""))
            wav.writeframes(samples)
        samples = output.getvalue()
    return base64.b64encode(samples).decode()


def check_call(browser, address, *, mobile, media_type):
    context = browser.new_context(
        permissions=["microphone"],
        viewport={"width": 390 if mobile else 1280, "height": 800},
        reduced_motion="reduce",
    )
    page = context.new_page()
    page.add_init_script("""
      window.stoppedSources = 0;
      const stopSource = AudioBufferSourceNode.prototype.stop;
      AudioBufferSourceNode.prototype.stop = function(...args) {
        stoppedSources++;
        return stopSource.apply(this, args);
      };
      window.duckTargets = [];
      const setTarget = AudioParam.prototype.setTargetAtTime;
      AudioParam.prototype.setTargetAtTime = function(target, ...args) {
        duckTargets.push(target);
        return setTarget.call(this, target, ...args);
      };
      window.testTracks = [];
      const getMic = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      navigator.mediaDevices.getUserMedia = async (...args) => {
        const stream = await getMic(...args);
        testTracks.push(...stream.getTracks());
        return stream;
      };
    """)
    outbound = []
    sockets = []

    def connect(ws):
        sockets.append(ws)
        def receive(raw):
            event = json.loads(raw)
            if event["type"] != "input_audio_buffer.append":
                outbound.append(event)
            if event.get("turn_mode") == "conversation":
                ws.send(json.dumps({"type": "session.updated", "session": {"turn_mode": "conversation"}}))
        ws.on_message(receive)
        ws.send(json.dumps({"type": "session.created", "session": {"input_audio_vad": {"type": "silero"}}}))

    page.route_web_socket("**/v1/realtime*", connect)
    page.goto(address + "/voice")
    start = page.get_by_role("button", name="Start call")
    start.focus()
    start.press("Enter")
    stage = page.locator("[data-voice-stage]")
    status = page.locator("[data-playback-status]")
    expect(stage).to_have_attribute("data-voice-state", "listening")
    assert len(sockets) == 1
    assert any(msg.get("turn_mode") == "conversation" for msg in outbound)
    ws = sockets[0]

    def send(kind, **fields):
        ws.send(json.dumps({"type": kind, **fields}))

    def playback_event(kind, response_id):
        for _ in range(320):
            if {"type": kind, "response_id": response_id} in outbound:
                return
            page.wait_for_timeout(15)
        raise AssertionError(f"Missing {kind} for {response_id}")

    def reply(response_id):
        send("response.created", response={"id": response_id})
        send("response.text.done", response_id=response_id, text="This is the answer.")
        send("response.audio.delta", response_id=response_id, sequence=0, media_type=media_type,
             sample_rate=24000, delta=audio_segment(media_type))
        send("response.done", response={"id": response_id})
        playback_event("playback.started", response_id)

    reply("r1")
    send("input_audio_buffer.speech_started", overlap_response_id="r1")
    expect(stage).to_have_attribute("data-voice-state", "overlap")
    assert 0 < page.evaluate("duckTargets.at(-1)") < 0.3
    send("input_audio_buffer.acknowledged", response_id="r1", text="Mm-hmm.")
    expect(stage).to_have_attribute("data-voice-state", "speaking")
    assert page.evaluate("duckTargets.at(-1)") == 1
    assert sum(msg.get("type") == "playback.started" for msg in outbound) == 1

    send("input_audio_buffer.speech_started", overlap_response_id="r1")
    send("response.cancelled", response_id="r1", reason="barge_in")
    expect(status).to_have_text("Interrupted")
    playback_event("playback.ended", "r1")
    if media_type == "audio/pcm":
        assert page.evaluate("stoppedSources") == 1
    else:
        assert page.locator("[data-response-audio]").evaluate("audio => audio.paused && !audio.hasAttribute('src')")
    send("input_audio_buffer.continuation", text="I need to", timeout_ms=850)
    expect(stage).to_have_attribute("data-voice-state", "continuation")
    expect(page.locator("[data-live-caption]")).to_have_text("I need to")
    send("input_audio_buffer.speech_started")
    send("conversation.item.input_audio_transcription.done", text="I need to move my meeting.")
    reply("r2")
    send("response.cancelled", response_id="r1")
    expect(stage).to_have_attribute("data-voice-state", "speaking")
    send("response.audio.delta", response_id="r1", sequence=1, media_type=media_type,
         sample_rate=24000, delta=audio_segment(media_type, 1))
    playback_event("playback.ended", "r2")
    assert sum(msg.get("type") == "playback.started" for msg in outbound) == 2

    transcript_tab = page.get_by_role("tab", name="Transcript")
    transcript_tab.focus()
    transcript_tab.press("Enter")
    conversation = page.locator("[data-transcript-messages]")
    expect(conversation.get_by_text("Mm-hmm.", exact=True)).to_have_count(1)
    expect(conversation.get_by_text("I need to move my meeting.", exact=True)).to_have_count(1)
    expect(conversation.get_by_text("I need to", exact=True)).to_have_count(0)
    expect(conversation.get_by_text("Atlas · Interrupted", exact=True)).to_have_count(1)
    page.get_by_role("tab", name="Live call").click()
    send("input_audio_buffer.continuation", text="Please move", timeout_ms=850)
    expect(stage).to_have_attribute("data-voice-state", "continuation")
    page.locator('[data-transport-action="mic"]').click()
    expect(page.locator('[data-transport-action="mic"]')).to_have_attribute("aria-pressed", "false")
    page.wait_for_function("testTracks.every(t => t.readyState === 'ended')")
    assert any(msg["type"] == "input_audio_buffer.clear" for msg in outbound)
    expect(page.locator("#voice-prompt-input")).to_be_enabled()
    page.get_by_role("button", name="Go private").click()
    expect(page.locator("#voice-prompt-input")).to_be_disabled()
    expect(stage).to_have_attribute("data-voice-state", "private")
    page.get_by_role("button", name="End call").click()
    expect(start).to_be_visible()
    context.close()


def check_dashboard(browser, address):
    context = browser.new_context(permissions=["microphone"])
    page = context.new_page()
    sockets = []
    events = []

    def connect(ws):
        sockets.append(ws)
        def receive(raw):
            event = json.loads(raw)
            if event["type"] != "input_audio_buffer.append":
                events.append(event)
            if event.get("turn_mode") == "conversation":
                ws.send(json.dumps({"type": "session.updated", "session": {"turn_mode": "conversation"}}))
        ws.on_message(receive)
        ws.send(json.dumps({"type": "session.created", "session": {}}))

    page.route_web_socket("**/v1/realtime*", connect)
    page.goto(address + "/")
    page.get_by_role("button", name="Start voice input").click()
    expect(page.locator("[data-chat-voice-toggle]")).to_have_attribute("aria-pressed", "true")
    assert any(event.get("turn_mode") == "conversation" for event in events)
    sockets[0].send(json.dumps({"type": "input_audio_buffer.continuation", "text": "Can we", "timeout_ms": 850}))
    expect(page.locator("[data-voice-connection]")).to_have_text("Keep going")
    page.get_by_role("button", name="Stop voice input").click()
    expect(page.locator("[data-chat-voice-toggle]")).to_have_attribute("aria-pressed", "false")
    page.locator("#voice-prompt-input").fill("Type this instead")
    page.get_by_role("button", name="Send message").click()
    assert any(event["type"] == "input_audio_buffer.clear" for event in events)
    expect(page.get_by_text("Type this instead", exact=True)).to_have_count(1)
    context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("address", nargs="?", default="http://127.0.0.1:8787")
    options = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=[
            "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
        ])
        for mobile, media_type in [(False, "audio/pcm"), (True, "audio/wav")]:
            check_call(browser, options.address.rstrip("/"), mobile=mobile, media_type=media_type)
            print(f"{media_type} {'mobile' if mobile else 'desktop'} conversation check passed")
        check_dashboard(browser, options.address.rstrip("/"))
        print("Dashboard microphone and continuation check passed")
        browser.close()
