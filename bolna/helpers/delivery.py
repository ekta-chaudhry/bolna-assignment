"""Expressive delivery: turn the LLM's tone tags into clean text plus a note on how to say it.

The LLM may write a few tags in its reply:

    [pause] [empathetic]I'm really sorry to hear that. [pause] There's no pressure.[neutral] ...

DeliveryFilter removes them as the reply streams in and returns Pieces: clean text, each with a
Delivery note. Only the synthesizer reads the note. History, marks and transcripts see only the
clean text, so nothing about tone is ever spoken or written down.

Chunks can split anywhere, so the filter holds back:
- an unfinished tag ("[empa") until its "]" arrives;
- a trailing token that may be part of an amount or ID ("₹1,2", "BK7Q", "Rs") until it is complete,
  so the synthesizer always gets a whole number in one piece.

After the first piece, pieces are whole sentences. Each piece becomes one synthesizer request, and
bolna synthesizes them one after another, so short pieces leave the caller waiting for the next one
mid-phrase. A [pause] therefore sits inside its piece as a break (Delivery.pauses) instead of starting a
new piece. The first piece goes out at the end of the first LLM chunk with words in it, exactly when
bolna would send that chunk without this filter, with one exception that costs no time: when the reply
opens with a [pause], the caller hears silence first anyway, so the first words wait for the end of
their sentence for up to that pause's length, and the pause is shortened by the time waited. The first
word is heard at the same moment, and the first sentence is one request instead of two halves with a
seam ("I'm really sorry to" | "hear that."). If the LLM is slower than that, the caller must not wait for
the next chunk: hold_remaining() says how long the words may still wait, release_held() sends them.
"""

import re
import time
from dataclasses import dataclass
from typing import Optional, Tuple

PAUSE_MS = 400
MAX_TAG_LEN = 24  # "[" + name + "]"; longer bracketed text is not one of our tags
STYLE_TAGS = {"empathetic": "empathetic", "neutral": None}
CURRENCY_WORDS = {"₹", "rs", "rs.", "inr"}
MAX_PIECE_CHARS = 200  # a sentence longer than this is sent in parts
ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "no.", "st.", "rs."}
_TRAILING_TOKEN = re.compile(r"\S+$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+")  # "₹1,24,500," has no space inside the number


@dataclass(frozen=True)
class Delivery:
    style: Optional[str] = None  # e.g. "empathetic"; None is the voice's normal style
    pauses: Tuple[Tuple[int, int], ...] = ()  # (character offset in the piece's text, milliseconds)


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


def _last_sentence_end(text):
    """Index just after the last sentence end in text (its trailing space included), or 0."""
    end = 0
    for match in _SENTENCE_END.finditer(text):
        word = text[: match.start()].rsplit(None, 1)[-1].lower()
        if word not in ABBREVIATIONS:  # "Rs. 500" and "Dr. Rao" are not sentence ends
            end = match.end()
    return end


def _ends_sentence(text):
    """True if text ends a sentence: the next chunk starts with a space, so a final "." is complete."""
    stripped = text.rstrip()
    return stripped.endswith((".", "!", "?")) and stripped.rsplit(None, 1)[-1].lower() not in ABBREVIATIONS


def _split_holdback(text):
    """(text to release now, trailing token to hold until the next chunk)."""
    match = _TRAILING_TOKEN.search(text)
    if match and _may_continue(match.group()):
        return text[: match.start()], match.group()
    return text, ""


class DeliveryFilter:
    """One per reply: feed() each chunk as it arrives; pass final=True with the reply's last chunk."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._held_since = None  # when the opening words started waiting for their sentence end
        self.sent_text = ""  # every piece's text so far: what history stores
        self._buf = ""  # received but not yet released
        self._style = None  # current mood; lasts until [neutral] or the end of the reply
        self._pending_pause = 0  # a [pause] waiting for the next words
        self._at_space = True  # last released character was a space (or nothing released yet)
        self._eat_space = False  # a removed tag takes one following space with it
        self._text = ""  # released but not yet sent: the sentence being built
        self._text_style = None
        self._text_pauses = []
        self._sent_any = False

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
        if final:
            self._send(len(self._text), pieces)
        elif not self._sent_any and self._text.strip():
            # The first words go out with the chunk that brought them, never later than without this filter,
            # unless an opening pause gives them time to wait for the end of their sentence.
            if self.hold_remaining() and not _ends_sentence(self._text):
                if self._held_since is None:
                    self._held_since = self._clock()
            else:
                self._send(len(self._text), pieces)
        return pieces

    def hold_remaining(self):
        """Seconds the opening words may still wait for their sentence end; None when nothing is waiting."""
        if self._sent_any or not self._text.strip() or not self._opens_with_pause():
            return None
        waited = 0 if self._held_since is None else self._clock() - self._held_since
        return max(0.0, self._text_pauses[0][1] / 1000 - waited)

    def release_held(self):
        """The opening words, now: their pause has run out before the sentence ended."""
        if self._sent_any:
            return []
        pieces = []
        self._send(len(self._text), pieces)
        return pieces

    def _opens_with_pause(self):
        leading = len(self._text) - len(self._text.lstrip())
        return bool(self._text_pauses) and self._text_pauses[0][0] == leading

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

        if self._text.strip() and self._text_style != self._style:
            self._send(len(self._text), pieces)  # a new tone starts a new request
        if not self._text.strip():
            self._text_style = self._style  # only whitespace so far: it takes the new tone
        if text.strip() and self._pending_pause:  # a pause waits for real words, not a stray space
            offset = len(self._text) + len(text) - len(text.lstrip())
            self._text_pauses.append((offset, self._pending_pause))
            self._pending_pause = 0
        self._text += text
        self._at_space = text[-1].isspace()

        end = _last_sentence_end(self._text)
        if end:
            self._send(end, pieces)
        if len(self._text) >= MAX_PIECE_CHARS:
            # Too long to wait: cut at the last clause break, else the last space (never inside a word).
            clause = [m.end() for m in _CLAUSE_END.finditer(self._text)]
            space = len(self._text) - len(self._text.split(" ")[-1])
            self._send(clause[-1] if clause else space, pieces)

    def _send(self, end, pieces):
        """Send the first `end` characters of the sentence being built as one piece."""
        if not end or not self._text[:end].strip():
            return
        text, self._text = self._text[:end], self._text[end:]
        if self._held_since is not None and not self._sent_any and self._text_pauses:
            # The time the opening words waited comes out of the pause before them.
            waited_ms = int((self._clock() - self._held_since) * 1000)
            at, ms = self._text_pauses[0]
            self._text_pauses[0] = (at, max(0, ms - waited_ms))
        pauses = tuple((at, ms) for at, ms in self._text_pauses if at < end and ms > 0)
        self._text_pauses = [(at - end, ms) for at, ms in self._text_pauses if at >= end]
        pieces.append(Piece(text, Delivery(self._text_style, pauses)))
        self.sent_text += text
        self._sent_any = True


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

