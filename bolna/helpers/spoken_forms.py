"""Spoken forms for amounts and IDs, rendered as SSML fragments for the synthesizer only.

History, marks and transcripts keep the written form ("₹1,24,500", "BK7Q92XZ"). Only the text sent to
the voice is rewritten: amounts in Indian numbering ("one lakh twenty-four thousand five hundred
rupees") a little slower, IDs read character by character in short groups with pauses between them.
"""

import re
import xml.sax.saxutils as sax

AMOUNT_RATE = "-10%"
ID_RATE = "-15%"
ID_GROUP_BREAK_MS = 300

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

# An amount: ₹ / Rs / Rs. / INR, then digits with Indian or Western commas, then optional paise.
_AMOUNT = r"(?:₹\s?|\b(?:Rs\.?|INR)\s?)(?P<rupees>\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(?P<paise>\d{1,2}))?(?!\d)"
# An ID: 6+ capitals and digits with at least one of each (BK7Q92XZ), or 7+ digits with no commas.
_ID = r"\b(?:(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6,}|\d{7,})\b"
_SPOKEN = re.compile(f"(?P<amount>{_AMOUNT})|(?P<id>{_ID})")


def _below_hundred(n):
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def _below_thousand(n):
    hundreds, rest = divmod(n, 100)
    words = [f"{_ONES[hundreds]} hundred"] if hundreds else []
    if rest:
        words.append(_below_hundred(rest))
    return " ".join(words)


def indian_number_words(n):
    """1,24,500 -> 'one lakh twenty-four thousand five hundred' (crore, lakh, thousand, hundred)."""
    if n == 0:
        return "zero"
    words = []
    for value, name in ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand")):
        if n >= value:
            count, n = divmod(n, value)
            words.append(f"{indian_number_words(count)} {name}")
    if n:
        words.append(_below_thousand(n))
    return " ".join(words)


def amount_words(rupees, paise=0):
    words = f"{indian_number_words(rupees)} {'rupee' if rupees == 1 else 'rupees'}"
    if paise:
        words += f" and {indian_number_words(paise)} paise"
    return words


def id_groups(token):
    """Groups of three; a lone last character joins the group before it (BK7Q92X -> BK7, Q92X)."""
    groups = [token[i : i + 3] for i in range(0, len(token), 3)]
    if len(groups) > 1 and len(groups[-1]) == 1:
        last = groups.pop()
        groups[-1] += last
    return groups


def _amount_ssml(match):
    rupees = int(match.group("rupees").replace(",", ""))
    paise_text = match.group("paise") or ""
    paise = int(paise_text.ljust(2, "0")) if paise_text else 0
    return f'<prosody rate="{AMOUNT_RATE}">{amount_words(rupees, paise)}</prosody>'


def _id_ssml(token):
    pause = f'<break time="{ID_GROUP_BREAK_MS}ms"/>'
    groups = pause.join(f'<say-as interpret-as="characters">{group}</say-as>' for group in id_groups(token))
    return f'<prosody rate="{ID_RATE}">{groups}</prosody>'


def ssml_with_spoken_forms(text):
    """Escape text for SSML and replace each amount and ID with its spoken form."""
    out, last = [], 0
    for match in _SPOKEN.finditer(text):
        out.append(sax.escape(text[last : match.start()]))
        out.append(_amount_ssml(match) if match.group("amount") else _id_ssml(match.group("id")))
        last = match.end()
    out.append(sax.escape(text[last:]))
    return "".join(out)
