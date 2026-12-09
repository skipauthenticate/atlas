"""Exercise a real Atlas browser call using only synthetic or provided WAV files.

Install Playwright with `python -m pip install playwright`. On macOS, install
Chrome and run this command after starting Atlas and its chat and speech services.

    python benchmarks/check_call_flow.py --base-url http://127.0.0.1:8787 \
        --fixtures /tmp/atlas-call-audio --output /tmp/atlas-call-results.json

Use --prepare-only to generate the WAV files. On other systems, supply the WAV
files in PROMPTS and use --browser-channel chromium after `playwright install
chromium`. The browser creates one call in Atlas. It uses a synthetic microphone
and mutes its output. Timing measures the browser's audio clock and socket events.
"""
import argparse
import asyncio
import base64
import json
import platform
import shutil
import subprocess
import wave
from pathlib import Path

PROMPTS = {
    "prefix": "What is the capital of",
    "suffix": "Japan?",
    "story": "Tell me a story about a lighthouse in four sentences.",
    "ack": "Mm-hmm.",
    "stop": "Stop.",
    "interrupt": "Actually, what color is grass?",
    "timer": "Stop the timer.",
    "followup": "How many minutes are in an hour?",
}


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, prompt in PROMPTS.items():
        path = directory / f"{name}.wav"
        if not path.exists():
            if platform.system() != "Darwin" or not shutil.which("say"):
                raise ValueError(f"Supply a spoken WAV for {prompt!r} at {path}")
            subprocess.run(
                ["say", "-v", "Samantha", "-r", "170", "-o", str(path),
                 "--file-format=WAVE", "--data-format=LEI16@24000", prompt],
                check=True,
            )
        with wave.open(str(path), "rb") as wav:
            if wav.getnframes() < wav.getframerate() / 10:
                raise ValueError(f"Empty or too short: {path}")


async def check_call(args):
    from playwright.async_api import async_playwright

    timeline = []
    clips = {}
    checks = {}
    report = {"passed": False, "clips": clips, "checks": checks}
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            channel=args.browser_channel, headless=True,
            args=["--autoplay-policy=no-user-gesture-required", "--mute-audio",
                  "--use-fake-device-for-media-stream"],
        )
        page = await browser.new_page()
        await page.add_init_script(path=Path(__file__).with_name("call_audio_probe.js"))
        page.set_default_timeout(15000)

        async def status():
            return await page.evaluate("callProbe.status()")

        async def speak(clip, label=None):
            label = label or clip
            path = args.fixtures / f"{clip}.wav"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            clips[label] = await page.evaluate("audio => callProbe.speak(audio)", encoded)
            return clips[label]

        async def event(kind, since, response_id=None, reason=None, at_least=0):
            match = await page.wait_for_function(
                """({kind, since, id, reason, atLeast}) => callProbe.events.slice(since).find(
                  e => e.type === kind && e.at >= atLeast && (!id || e.id === id) && (!reason || e.reason === reason))""",
                arg={"kind": kind, "since": since, "id": response_id, "reason": reason, "atLeast": at_least},
                polling=15,
            )
            return await match.json_value()

        async def start_story(label):
            story = await speak("story", label)
            source = await event("conversation.item.input_audio_transcription.done", story["event_index"])
            assert "lighthouse" in source["text"].lower(), source
            created = await event("response.created", story["event_index"])
            await event("playback.started", story["event_index"], created["id"])
            await page.wait_for_function("callProbe.status().queued_ms >= 450")
            return story["event_index"], created["id"]

        async def playback_finished(idx, response_id):
            # A temporary gap between packets can emit playback.ended before generation ends.
            await event("response.done", idx, response_id)
            await event("playback.ended", idx, response_id)
            await page.wait_for_function("callProbe.status().queued_ms === 0")

        async def stop_check(label, cue, response_id):
            decision = await event("response.cancelled", cue["event_index"], response_id, label)
            drained = await event("playback.ended", cue["event_index"], response_id, at_least=decision["at"])
            return {"elapsed_from_clip_start_ms": decision["at"] - cue["at"],
                    "elapsed_from_clip_end_ms": decision["at"] - cue["end_at"],
                    "playback_stop_after_decision_ms": drained["at"] - decision["at"],
                    "queued_at_clip_start_ms": cue["queued_ms"],
                    "stopped_sources": (await status())["stopped_sources"]}

        try:
            await page.goto(args.base_url.rstrip("/") + "/voice")
            await page.locator('[data-transport-action="start-call"]').click()
            await page.wait_for_function(
                """() => callProbe.status().microphone_requests === 1
                  && callProbe.events.some(e => e.type === 'session.updated' && e.turn_mode === 'conversation')"""
            )

            prefix = await speak("prefix")
            waiting = await event("input_audio_buffer.continuation", prefix["event_index"])
            assert (await status())["state"] == "continuation", "The browser did not show the pause."
            suffix = await speak("suffix")
            transcript = await event("conversation.item.input_audio_transcription.done", prefix["event_index"])
            assert all(w in transcript["text"].lower() for w in ("capital", "japan")), transcript
            first = await event("playback.started", suffix["event_index"])
            await playback_finished(suffix["event_index"], first["id"])
            between = await page.evaluate("(idx) => callProbe.events.slice(idx)", prefix["event_index"])
            assert sum(e["type"] == "response.created" for e in between) == 1, between
            checks["pause_and_resume"] = {
                "transcript": transcript["text"], "continuation_window_ms": waiting["timeout_ms"],
                "pause_notice_after_clip_end_ms": waiting["at"] - prefix["end_at"],
                "first_playback_after_suffix_ms": first["at"] - suffix["end_at"],
            }

            idx, story_id = await start_story("story_for_ack")
            ack = await speak("ack")
            assert ack["queued_ms"] > 0, "The assistant was not playing when the cue began."
            await event("input_audio_buffer.speech_started", ack["event_index"], story_id)
            received = await event("input_audio_buffer.acknowledged", ack["event_index"], story_id)
            await event("response.done", idx, story_id)
            assert (await status())["queued_ms"] > 1000, "Too little buffered speech for the stop check."
            after_ack = await page.evaluate("(idx) => callProbe.events.slice(idx)", ack["event_index"])
            assert not any(e["type"] in ("response.cancelled", "response.created") for e in after_ack), after_ack
            gain = [e for e in after_ack if e["type"] == "gain.target"]
            assert len(gain) >= 2 and 0 < gain[0]["value"] < 1 and gain[-1]["value"] == 1, gain
            checks["acknowledgement"] = {"transcript": received["text"],
                                         "elapsed_from_clip_end_ms": received["at"] - ack["end_at"],
                                         "queued_after_ack_ms": received["queued_ms"],
                                         "duck_gain": gain[0]["value"],
                                         "duck_after_clip_start_ms": gain[0]["at"] - ack["at"]}

            stopped = await speak("stop")
            checks["spoken_stop_after_generation"] = await stop_check("spoken_stop", stopped, story_id)
            await page.wait_for_timeout(600)
            after_stop = await page.evaluate("(idx) => callProbe.events.slice(idx)", stopped["event_index"])
            assert not any(e["type"] == "response.created" for e in after_stop), after_stop
            assert (await status())["queued_ms"] == 0, "Spoken stop left audio in the queue."

            idx, story_id = await start_story("story_for_interrupt")
            cut = await speak("interrupt")
            interruption = await stop_check("barge_in", cut, story_id)
            answer_input = await event("conversation.item.input_audio_transcription.done", cut["event_index"])
            assert "grass" in answer_input["text"].lower(), answer_input
            replacement = await event("response.created", cut["event_index"])
            answer = await event("playback.started", cut["event_index"], replacement["id"])
            await playback_finished(cut["event_index"], answer["id"])
            interruption["transcript"] = answer_input["text"]
            interruption["first_replacement_playback_after_clip_end_ms"] = answer["at"] - cut["end_at"]
            checks["spoken_interruption"] = interruption

            follow = await speak("followup")
            final_input = await event("conversation.item.input_audio_transcription.done", follow["event_index"])
            final = await event("playback.started", follow["event_index"])
            assert "minutes" in final_input["text"].lower(), final_input
            assert (await status())["microphone_requests"] == 1, "The page reopened the microphone."
            checks["continued_call"] = {"transcript": final_input["text"],
                                        "first_playback_after_clip_end_ms": final["at"] - follow["end_at"]}
            await playback_finished(follow["event_index"], final["id"])

            _, story_id = await start_story("story_for_stop_precision")
            command = await speak("timer")
            precise = await stop_check("barge_in", command, story_id)
            heard = await event("conversation.item.input_audio_transcription.done", command["event_index"])
            assert "timer" in heard["text"].lower(), heard
            await event("response.created", command["event_index"])
            precise["transcript"] = heard["text"]
            checks["substantive_stop_command"] = precise
            report["passed"] = True
        finally:
            if await page.evaluate("Boolean(window.callProbe)"):
                timeline = await page.evaluate("callProbe.events")
                report["final_state"] = await status()
            report["events"] = timeline
            if args.output:
                args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({k: v for k, v in report.items() if k != "events"}, indent=2), flush=True)
            await browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8787")
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--browser-channel", default="chrome")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    prepare(args.fixtures)
    if not args.prepare_only:
        asyncio.run(check_call(args))


if __name__ == "__main__":
    main()
