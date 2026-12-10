"""Decide what a stretch of the user's speech means. Pure functions; no I/O."""

from __future__ import annotations

import re
from enum import Enum


class Turn(Enum):
    DONE = "done"  # the user finished a thought: reply now
    MORE = "more"  # a pause mid-thought: keep listening a little longer
    BACKCHANNEL = "backchannel"  # "mm-hmm" while we talk: keep talking
    STOP = "stop"  # "stop", "wait": go quiet, no reply
    EMPTY = "empty"  # noise, a cough: nothing was said


# Below this end-of-turn probability a pause counts as mid-thought.
UNSURE = 0.35

_BACKCHANNELS = {
    "yeah",
    "yep",
    "yes",
    "ok",
    "okay",
    "right",
    "sure",
    "uh huh",
    "mm hmm",
    "mhm",
    "i see",
    "got it",
    "go on",
    "keep going",
    "i'm listening",
    "cool",
    "nice",
    "true",
    "yeah yeah",
    "okay okay",
    "right right",
    "oh",
    "ah",
    "wow",
    "huh",
}
_STOPS = {
    "stop",
    "stop talking",
    "stop speaking",
    "pause",
    "hold on",
    "hang on",
    "wait",
    "wait wait",
    "one moment",
    "one second",
    "that's enough",
    "that is enough",
    "quiet",
    "be quiet",
    "shush",
    "shh",
    "never mind",
    "nevermind",
    "cancel",
}
_FILLERS = {"um", "uh", "hmm", "erm", "er", "let me think", "give me a second", "so"}
_DANGLING = {
    "and",
    "or",
    "but",
    "because",
    "so",
    "the",
    "a",
    "an",
    "my",
    "your",
    "our",
    "their",
    "to",
    "of",
    "with",
    "for",
    "if",
    "that",
    "is",
    "was",
    "like",
    "about",
    "in",
    "on",
}
_OPEN_ENDINGS = (
    "i want to",
    "i'd like to",
    "i need to",
    "can you",
    "could you",
    "tell me about",
    "what is the",
    "i mean",
    "such as",
    "for example",
    "i was wondering",
)


def words(text: str) -> str:
    return " ".join(re.findall(r"[\w']+", text.casefold().replace("’", "'")))


def is_backchannel(text: str) -> bool:
    w = words(text)
    return w in _BACKCHANNELS or bool(re.fullmatch(r"(m+|hm+|m+h+m+|uh+ ?huh)", w))


def is_stop(text: str) -> bool:
    w = words(text).removeprefix("hey atlas ").removeprefix("atlas ").removeprefix("okay ")
    return w.removeprefix("please ").removesuffix(" please") in _STOPS


def sounds_unfinished(text: str) -> bool:
    w = words(text)
    if not w:
        return False
    if w in _FILLERS or w.rsplit(" ", 1)[-1] in _DANGLING:
        return True
    return any(w == end or w.endswith(" " + end) for end in _OPEN_ENDINGS)


def classify(text: str, probability: float | None, *, assistant_speaking: bool) -> Turn:
    """What one finished stretch of speech means, given the turn model's probability.

    While the assistant speaks only a real request takes the floor; when it is quiet a
    "yeah" is an answer, so backchannels count only over our own speech.
    """
    if not words(text):
        return Turn.EMPTY
    if is_stop(text):
        return Turn.STOP
    if assistant_speaking and is_backchannel(text):
        return Turn.BACKCHANNEL
    if sounds_unfinished(text):
        return Turn.MORE
    # A wrong "more" costs a whole wait, so it needs a confident model.
    if probability is not None and probability < UNSURE:
        return Turn.MORE
    return Turn.DONE


def wait_ms(probability: float | None) -> int:
    """How long to keep listening after a mid-thought pause before replying anyway."""
    if probability is None:
        return 1200
    return int(600 + 1400 * (1 - min(max(probability, 0.0), 1.0)))  # 600..2000 ms
