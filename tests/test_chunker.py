from atlas.chunker import Chunker, speakable


def feed(text: str, step: int = 3) -> list[str]:
    c = Chunker()
    out = []
    for i in range(0, len(text), step):
        out += c.push(text[i : i + step])
    return out + c.flush()


def test_first_piece_is_short_and_later_pieces_are_sentences():
    pieces = feed(
        "Sure thing. Paris is sunny today, with a high of twenty two degrees. "
        "Tomorrow brings light rain in the afternoon, so take an umbrella. Anything else?"
    )
    assert pieces[0] == "Sure thing."
    assert pieces[1] == "Paris is sunny today, with a high of twenty two degrees."
    assert "".join(pieces).replace(" ", "") == (
        "Surething.Parisissunnytoday,withahighoftwentytwodegrees.Tomorrowbringslightrain"
        "intheafternoon,sotakeanumbrella.Anythingelse?"
    )


def test_long_text_without_punctuation_is_cut_at_a_space():
    pieces = feed("word " * 100)
    assert all(len(p) <= 220 for p in pieces) and len(pieces) > 1


def test_markdown_is_not_read_aloud():
    assert (
        speakable("**Bold** and `code`, see [the docs](http://x).")
        == "Bold and code, see the docs."
    )
    assert speakable("- one\n- two") == "one two"
    assert feed("***") == []


def test_decimal_points_do_not_split():
    assert feed("It costs 3.50 dollars today, plus tax.") == [
        "It costs 3.50 dollars today,",
        "plus tax.",
    ]
