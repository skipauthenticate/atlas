"""Cut a streaming reply into pieces the speech service can say as soon as they arrive."""

from __future__ import annotations

import re

# The first piece is short so audio starts early; later pieces are longer for prosody.
FIRST_MIN, LATER_MIN, HARD_MAX = 12, 40, 220
_SENTENCE = re.compile(r"[.!?…:;]+[\"')\]]*\s|\n+")
_CLAUSE = re.compile(r"[,—–]\s")
_MARKUP = re.compile(r"[*_`#>|]+|\[(.*?)\]\(.*?\)")


def speakable(text: str) -> str:
    """Drop markdown that a voice would read aloud."""
    text = _MARKUP.sub(lambda m: m.group(1) or "", text)
    text = re.sub(r"^\s*(?:[-•]|\d+\.)\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


class Chunker:
    def __init__(self) -> None:
        self.buffer = ""
        self.first = True

    def push(self, delta: str) -> list[str]:
        self.buffer += delta
        out = []
        while piece := self._cut():
            out.append(piece)
        return out

    def flush(self) -> list[str]:
        piece, self.buffer = speakable(self.buffer), ""
        return [piece] if any(c.isalnum() for c in piece) else []

    def _cut(self) -> str | None:
        minimum = FIRST_MIN if self.first else LATER_MIN
        end = None
        for match in _SENTENCE.finditer(self.buffer):
            if match.end() >= minimum:
                end = match.end()
                break
        if end is None and self.first:
            # A comma is a fine place to start talking, not to stop mid-reply.
            for match in _CLAUSE.finditer(self.buffer):
                if match.end() >= minimum + 8:
                    end = match.end()
                    break
        if end is None and len(self.buffer) > HARD_MAX:
            end = self.buffer.rfind(" ", 0, HARD_MAX) + 1 or HARD_MAX
        if end is None:
            return None
        piece, self.buffer = speakable(self.buffer[:end]), self.buffer[end:]
        if not any(c.isalnum() for c in piece):
            return self._cut()
        self.first = False
        return piece
