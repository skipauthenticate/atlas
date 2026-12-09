from atlas_voice.conversation import (
    TURN_MODEL_FILE,
    is_acknowledgement,
    is_stop_request,
    load_turn_detector,
    needs_continuation,
    trim_endpoint_silence,
)


def test_listener_cues_are_whole_utterances():
    for text in ("mm-hmm", "Mhm.", "Uh-huh!", "I see.", "Go on.", "Hmm."):
        assert is_acknowledgement(text), text
    for text in ("yes", "no", "mm-hmm, but wait", "I see a problem", ""):
        assert not is_acknowledgement(text), text


def test_spoken_stop_is_not_a_request_to_do_something_else():
    for text in ("Stop!", "Atlas, stop talking.", "Hold on, please.", "Please pause."):
        assert is_stop_request(text)
    for text in ("stop the timer", "stob", "stock", "Wait, what is the price?", "a bus stop"):
        assert not is_stop_request(text)


def test_waits_for_a_missing_clause_or_confident_acoustic_cue():
    assert needs_continuation("I wanted to ask you about")
    assert needs_continuation("What is the capital of?", 0.98)
    assert not needs_continuation("What is the cup made of?", 0.9)
    assert needs_continuation("And then I thought.", 0.05)
    assert not needs_continuation("What is the capital of Japan?")
    assert not needs_continuation("What are you waiting for?", 0.8)
    assert not needs_continuation("I agree.", 0.5)
    assert not needs_continuation("", 0.0)


def test_absent_or_invalid_local_weights_use_text_cues(tmp_path):
    assert load_turn_detector(tmp_path) is None
    models = tmp_path / "voice"
    models.mkdir()
    (models / TURN_MODEL_FILE).write_bytes(b"invalid")
    assert load_turn_detector(tmp_path) is None


def test_only_the_declared_silence_is_removed():
    pcm = bytes(2 * 16000)
    assert len(trim_endpoint_silence(pcm, 16000, 420)) == 2 * 9280
    assert len(trim_endpoint_silence(pcm, 16000, 420, keep_ms=60)) == 2 * 10240
    assert trim_endpoint_silence(pcm, 16000, 0) == pcm
    assert len(trim_endpoint_silence(pcm, 16000, 2000)) == 2 * 1600
    assert trim_endpoint_silence(b"x", 16000, 420) == b"x"
