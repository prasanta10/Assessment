"""Turns a token stream into speakable chunks.

The first chunk is cut as early as prosody allows (first clause, or a few words) because
it alone determines time-to-first-audio. Later chunks follow sentence boundaries, which
sound more natural and give the TTS more context.
"""

from __future__ import annotations

import re

_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "approx", "no", "fig"}
_SENT_END = re.compile(r"[.!?]+[\"')\]]*(?=\s)")
_CLAUSE_END = re.compile(r"[,;:—–]+(?=\s)|\s[-—]\s")
_EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿️]")
_URL = re.compile(r"https?://\S+")


def sanitize(text: str) -> str:
    """Strip markdown and other things that should never be read aloud."""
    text = _URL.sub("a link", text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"[*_`#>|]+", "", text)
    text = re.sub(r"^\s*(?:[-•]|\d+\.)\s+", "", text, flags=re.M)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class SpeechChunker:
    def __init__(self, first_max_words: int = 7, max_words: int = 24, min_first_words: int = 2):
        self.first_max_words = first_max_words
        self.max_words = max_words
        self.min_first_words = min_first_words
        self.buf = ""
        self.emitted = 0

    def _is_abbrev(self, upto: int) -> bool:
        m = re.search(r"(\S+)\.$", self.buf[:upto].rstrip("!?"))
        if not m:
            return False
        word = m.group(1).lower().rstrip(".")
        if word in _ABBREV:
            return True
        return bool(re.fullmatch(r"\d+", word)) and upto < len(self.buf) and self.buf[upto : upto + 2].strip()[:1].isdigit()

    def _cut(self, idx: int) -> str:
        chunk, self.buf = self.buf[:idx], self.buf[idx:].lstrip()
        chunk = sanitize(chunk)
        if chunk:
            self.emitted += 1
        return chunk

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            chunk = self._next()
            if chunk is None:
                break
            if chunk:
                out.append(chunk)
        return out

    def _next(self) -> str | None:
        words = len(self.buf.split())
        first = self.emitted == 0
        for m in _SENT_END.finditer(self.buf):
            if not self._is_abbrev(m.end()) and len(self.buf[: m.end()].split()) >= (1 if first else 3):
                return self._cut(m.end())
        if first and words > self.min_first_words:
            m = next(iter(_CLAUSE_END.finditer(self.buf)), None)
            if m and len(self.buf[: m.start()].split()) >= self.min_first_words:
                return self._cut(m.end())
            if words > self.first_max_words:
                # cut after the Nth complete word (the trailing word may still be growing)
                idx = [m.end() for m in re.finditer(r"\S+\s", self.buf)][self.first_max_words - 1]
                return self._cut(idx)
        if not first and words > self.max_words:
            clauses = [m.end() for m in _CLAUSE_END.finditer(self.buf) if len(self.buf[: m.start()].split()) >= 6]
            if clauses:
                return self._cut(clauses[-1])
            idx = [m.end() for m in re.finditer(r"\S+\s", self.buf)][self.max_words - 1]
            return self._cut(idx)
        return None

    def flush(self) -> list[str]:
        rest = sanitize(self.buf)
        self.buf = ""
        return [rest] if rest else []
