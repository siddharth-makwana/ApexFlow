"""Text handling for speech: incremental sentence splitting and cleaning a sentence so it can be read aloud."""
from __future__ import annotations

import re
from typing import List

# Periods inside these do not end a sentence ("10:00 a.m. Eastern", "e.g. Slack", "Dr. Lee", "No. 5").
ABBREVIATIONS = {
    "a.m.", "p.m.", "e.g.", "i.e.", "etc.", "vs.", "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "no.", "inc.", "ltd.", "u.s.",
    "approx.", "min.", "max.", "fig.", "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
}
MIN_SENTENCE_CHARS = 12  # shorter pieces wait for the next sentence ("Yes." + "Tier 2 is 6 hours.")
MAX_SENTENCE_CHARS = 280  # no end mark by here: cut at a comma/semicolon/space so audio can start

_END = re.compile(r"[.!?]+[\"')\]]*\s+")
CITATION = re.compile(r"\s*\[(?:Document|Doc)\s*[\d,\s]+\]", re.I)


def _is_abbreviation(buf: str, end_index: int) -> bool:
    """True when the period that ends at buf[end_index] belongs to an abbreviation or an initial."""
    words = buf[:end_index].split()
    if not words:
        return False
    last = words[-1].lower().lstrip("([\"'")
    if last in ABBREVIATIONS:
        return True
    return bool(re.fullmatch(r"[a-z]\.", last))  # single initial: "J. Smith"


class SentenceSplitter:
    """Feed streamed text, get complete sentences. A boundary needs whitespace after the end mark, so decimals ("$150.00"),
    times ("10:00") and abbreviations never split; the last piece is held until more text arrives or `flush()`."""

    def __init__(self) -> None:
        self.buf = ""

    def feed(self, text: str) -> List[str]:
        self.buf += text
        out: List[str] = []
        pos = 0
        while True:
            m = _END.search(self.buf, pos)
            if not m:
                break
            cut = m.end()
            mark_end = m.start() + len(m.group().rstrip().rstrip("\"')]"))
            if self.buf[m.start()] == "." and _is_abbreviation(self.buf, mark_end):
                pos = cut
                continue
            sentence = self.buf[:cut].strip()
            if len(sentence) < MIN_SENTENCE_CHARS and len(self.buf) > cut:
                pos = cut  # too short on its own: keep it with the next sentence
                continue
            out.append(sentence)
            self.buf = self.buf[cut:]
            pos = 0
        if len(self.buf) > MAX_SENTENCE_CHARS:
            window = self.buf[:MAX_SENTENCE_CHARS]
            cut = max(window.rfind(", "), window.rfind("; "), window.rfind(" "))
            if cut > 40:
                out.append(self.buf[:cut + 1].strip())
                self.buf = self.buf[cut + 1:]
        return out

    def flush(self) -> List[str]:
        rest, self.buf = self.buf.strip(), ""
        return [rest] if rest else []


_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)


def speakable(sentence: str) -> str:
    """Strip what a voice must not read: citation tags, markdown marks, bullets, links, runs of whitespace."""
    s = CITATION.sub("", sentence)
    s = _MD_LINK.sub(r"\1", s)
    s = _BULLET.sub("", s)
    s = re.sub(r"[*_`#>|~]+", "", s)
    s = s.replace(" ", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


VOICE_RULES = (
    "\n\nVOICE MODE: this answer will be spoken aloud. Use short, plain sentences (at most 3 unless the question needs more). "
    "No markdown, no lists, no bullet points, no tables and no citation tags such as [Document 1]. "
    "Write times, money and numbers the way they are said, for example \"10 a.m. to 3 p.m.\" or \"150 dollars\"."
)
