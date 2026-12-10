import pytest

from atlas.turns import Turn, classify, wait_ms


@pytest.mark.parametrize(
    ("text", "p", "speaking", "expected"),
    [
        ("What's the weather in Paris?", 0.95, False, Turn.DONE),
        ("What's the weather in Paris?", None, False, Turn.DONE),
        ("I was wondering if you could tell me about the", 0.2, False, Turn.MORE),
        ("Tell me about the", None, False, Turn.MORE),  # dangling word, no model
        ("Set a timer for", 0.9, False, Turn.MORE),  # transcript cue wins over a high score
        ("Book a table", 0.1, False, Turn.MORE),  # a confident model wins over the words
        ("mm-hmm", 0.9, True, Turn.BACKCHANNEL),
        ("yeah", 0.9, True, Turn.BACKCHANNEL),
        ("yeah", 0.9, False, Turn.DONE),  # an answer when we are quiet
        ("Stop.", 0.9, True, Turn.STOP),
        ("Atlas, please stop", 0.9, False, Turn.STOP),
        ("", None, False, Turn.EMPTY),
        ("...", None, True, Turn.EMPTY),
        ("yeah but what about Tuesday", 0.9, True, Turn.DONE),
    ],
)
def test_classify(text, p, speaking, expected):
    assert classify(text, p, assistant_speaking=speaking) is expected


def test_wait_shrinks_as_the_model_grows_sure():
    assert wait_ms(0.0) == 2000
    assert wait_ms(0.3) > wait_ms(0.34) >= 600
    assert wait_ms(None) == 1200
