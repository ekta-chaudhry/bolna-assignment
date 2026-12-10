"""Expressive delivery: turn the LLM's tone tags into clean text plus a note on how to say it.

The LLM may write a few tags in its reply:

    [pause] [empathetic]I'm really sorry to hear that. [pause] There's no pressure.[neutral] ...

DeliveryFilter removes them as the reply streams in and returns Pieces: clean text, each with a
Delivery note. Only the synthesizer reads the note. History, marks and transcripts see only the
clean text, so nothing about tone is ever spoken or written down.

Chunks can split anywhere, so the filter holds back two things and releases everything else at once
(the first word is never delayed):
- an unfinished tag ("[empa") until its "]" arrives;
- a trailing token that may be part of an amount or ID ("₹1,2", "BK7Q", "Rs") until it is complete,
  so the synthesizer always gets a whole number in one piece.
"""

import re
from dataclasses import dataclass
from typing import Optional

PAUSE_MS = 400
MAX_TAG_LEN = 24  # "[" + name + "]"; longer bracketed text is not one of our tags
STYLE_TAGS = {"empathetic": "empathetic", "neutral": None}
CURRENCY_WORDS = {"₹", "rs", "rs.", "inr"}
_TRAILING_TOKEN = re.compile(r"\S+$")


@dataclass(frozen=True)
class Delivery:
    style: Optional[str] = None  # e.g. "empathetic"; None is the voice's normal style
    pause_before_ms: int = 0  # silence before this piece


@dataclass(frozen=True)
class Piece:
    text: str  # clean, written form
    delivery: Delivery


def _may_continue(token):
    """True if a trailing token could be the first part of an amount or ID the chunker split."""
    if token.lower() in CURRENCY_WORDS or "₹" in token:
        return True
    if any(ch.isdigit() for ch in token):
        return True
    letters = [ch for ch in token if ch.isalpha()]
    return bool(letters) and all(ch.isupper() for ch in letters)  # "BK7Q", "UPI"


def _split_holdback(text):
    """(text to release now, trailing token to hold until the next chunk)."""
    match = _TRAILING_TOKEN.search(text)
    if match and _may_continue(match.group()):
        return text[: match.start()], match.group()
    return text, ""


class DeliveryFilter:
    """One per reply: feed() each chunk as it arrives; pass final=True with the reply's last chunk."""

    def __init__(self):
        self._buf = ""  # received but not yet released
        self._style = None  # current mood; lasts until [neutral] or the end of the reply
        self._pending_pause = 0  # a [pause] waiting for the next words
        self._at_space = True  # last released character was a space (or nothing released yet)
        self._eat_space = False  # a removed tag takes one following space with it

    def feed(self, chunk, final=False):
        """Clean pieces ready to speak. final=True releases everything held, in the same pieces."""
        self._buf += chunk
        return self._drain(final)

    def _drain(self, final):
        pieces = []
        while self._buf:
            start = self._buf.find("[")
            if start == -1:
                ready, self._buf = self._buf, ""
                if not final:
                    ready, self._buf = _split_holdback(ready)
                self._release(ready, pieces)
                break

            self._release(self._buf[:start], pieces)
            self._buf = self._buf[start:]
            end = self._buf.find("]")
            if end == -1 and len(self._buf) <= MAX_TAG_LEN:
                if final:
                    self._buf = ""  # a tag cut off by the end of the reply is dropped
                break  # wait for the rest of the tag
            if end == -1 or end + 1 > MAX_TAG_LEN:
                self._buf = self._buf[1:]  # not a tag: drop the "[" and read on
                continue

            self._apply_tag(self._buf[1:end].strip().lower())
            self._buf = self._buf[end + 1 :]
            self._eat_space = self._at_space  # "that. [pause] There's" -> "that. There's"
        return pieces

    def _apply_tag(self, name):
        if name == "pause":
            self._pending_pause = PAUSE_MS  # back-to-back pauses merge, never add up
        elif name in STYLE_TAGS:
            self._style = STYLE_TAGS[name]
        # Anything else is not ours: dropped, never spoken.

    def _release(self, text, pieces):
        if self._eat_space and text:
            self._eat_space = False
            if text[0] == " ":
                text = text[1:]
        if not text:
            return

        pause = 0
        if text.strip():  # a pause waits for real words, not a stray space
            pause, self._pending_pause = self._pending_pause, 0
        delivery = Delivery(self._style, pause)

        previous = pieces[-1] if pieces else None
        if previous and pause == 0 and previous.delivery.style == self._style:
            pieces[-1] = Piece(previous.text + text, previous.delivery)
        else:
            pieces.append(Piece(text, delivery))
        self._at_space = text[-1].isspace()


def strip_tags(text):
    """The clean text of a whole reply, for places that store it without speaking it."""
    return "".join(piece.text for piece in DeliveryFilter().feed(text, final=True))


DELIVERY_INSTRUCTIONS = """\
Voice delivery tags. Your reply is spoken aloud. You may add these tags; they change how you sound and \
are never spoken or shown:
- [pause] a short pause. At most one at a time.
- [empathetic] speak softer and slower from here on. [neutral] return to your normal voice.
Use them only when the caller shares something hard (lost a job, illness, a death in the family, cannot \
pay) or when you must give bad news. Then begin with [pause] [empathetic], acknowledge it in one short \
sentence, add [pause], offer help without pressure, and stop to let them answer. Stay [empathetic] while \
the conversation is about that hardship. In every other reply write no tags at all. Never write any other \
tag, and write amounts and IDs as digits, for example ₹1,24,500 or BK7Q92XZ."""


def with_delivery_instructions(messages):
    """The messages for one LLM call, with the tag instructions added to the system prompt.

    Returns a new list: the history passed in is never changed.
    """
    if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        system = {**messages[0], "content": f"{messages[0]['content']}\n\n{DELIVERY_INSTRUCTIONS}"}
        return [system, *messages[1:]]
    return [{"role": "system", "content": DELIVERY_INSTRUCTIONS}, *messages]
