"""Expressive delivery: the LLM's tone tags become delivery notes and never reach speech text.

Chunks can split anywhere, so every test that matters is run over every possible split.
"""

import re

from bolna.helpers.delivery import PAUSE_MS, Delivery, DeliveryFilter, Piece

EMPATHETIC = "empathetic"

LOAN_REPLY = (
    "[pause] [empathetic]I'm really sorry to hear that. [pause] There's no pressure to sort it out today."
    "[neutral] Your EMI of ₹1,24,500 for booking BK7Q92XZ can wait."
)
CLEAN = (
    "I'm really sorry to hear that. There's no pressure to sort it out today."
    " Your EMI of ₹1,24,500 for booking BK7Q92XZ can wait."
)

# One request per sentence; each [pause] is a break inside its sentence, at the start here.
LOAN_PIECES = [
    Piece("I'm really sorry to hear that. ", Delivery(EMPATHETIC, ((0, PAUSE_MS),))),
    Piece("There's no pressure to sort it out today.", Delivery(EMPATHETIC, ((0, PAUSE_MS),))),
    Piece(" Your EMI of ₹1,24,500 for booking BK7Q92XZ can wait.", Delivery(None)),
]


def _run(*chunks):
    stream = DeliveryFilter()
    pieces = []
    for chunk in chunks[:-1]:
        pieces += stream.feed(chunk)
    return pieces + stream.feed(chunks[-1], final=True)


def _how_it_sounds(pieces):
    """(clean text, absolute pause positions, tone of every character): what the caller hears."""
    text, pauses, tones = "", [], []
    for piece in pieces:
        pauses += [(len(text) + at, ms) for at, ms in piece.delivery.pauses]
        tones += [piece.delivery.style] * len(piece.text)
        text += piece.text
    return text, pauses, tones


def _all_splits(text):
    """Every way to cut the text into three chunks."""
    for i in range(len(text) + 1):
        for j in range(i, len(text) + 1):
            yield text[:i], text[i:j], text[j:]


def test_plain_reply_is_one_piece_per_sentence():
    reply = "Your EMI of 8,500 rupees is due on the 15th. Would you like to pay by UPI?"
    assert _run(reply) == [
        Piece("Your EMI of 8,500 rupees is due on the 15th. ", Delivery()),
        Piece("Would you like to pay by UPI?", Delivery()),
    ]


def test_loan_reply_becomes_clean_sentences_with_delivery_notes():
    assert _run(LOAN_REPLY) == LOAN_PIECES


def test_every_split_sounds_the_same():
    expected = _how_it_sounds(LOAN_PIECES)
    assert expected[0] == CLEAN
    for chunks in _all_splits(LOAN_REPLY):
        assert _how_it_sounds(_run(*chunks)) == expected, chunks


def test_after_the_first_piece_no_piece_is_cut_inside_a_word():
    # The first piece goes out with its chunk (see below), so only a provider that splits mid-word could
    # split its last word, and bolna's " " + chunk join would garble that word today anyway.
    for chunks in _all_splits(LOAN_REPLY):
        pieces = _run(*chunks)
        for left, right in zip(pieces[1:], pieces[2:]):
            assert left.text[-1] in " .!?,;:" or right.text[0] == " ", (chunks, left.text, right.text)


def test_no_tag_fragment_ever_reaches_the_text():
    for chunks in _all_splits(LOAN_REPLY):
        for piece in _run(*chunks):
            assert "[" not in piece.text and "]" not in piece.text, (chunks, piece)
            assert "pause" not in piece.text and "neutral" not in piece.text, (chunks, piece)


def test_amounts_and_ids_are_never_split_across_pieces():
    for chunks in _all_splits(LOAN_REPLY):
        texts = [piece.text for piece in _run(*chunks)]
        assert any("₹1,24,500" in text for text in texts), chunks
        assert any("BK7Q92XZ" in text for text in texts), chunks


def test_currency_word_stays_with_its_amount():
    texts = [piece.text for piece in _run("Please pay Rs", " 8,500 today.")]
    assert any("Rs 8,500" in text for text in texts)


def test_abbreviation_before_an_amount_is_not_a_sentence_end():
    assert _run("Your EMI is Rs. 8,500 today.") == [Piece("Your EMI is Rs. 8,500 today.", Delivery())]


def test_first_words_go_out_with_the_chunk_that_brought_them():
    # Without the filter bolna sends each LLM chunk at once, so the first words may not wait for more.
    stream = DeliveryFilter()
    assert stream.feed("[empathetic] I'm really sorry") == [Piece("I'm really sorry", Delivery(EMPATHETIC))]
    assert stream.feed(" to hear that,") == []  # later words wait for their sentence to end
    assert stream.feed(" Rohan. Would you") == [Piece(" to hear that, Rohan. ", Delivery(EMPATHETIC))]
    assert stream.feed(" like that?", final=True) == [Piece("Would you like that?", Delivery(EMPATHETIC))]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_opening_pause_pays_for_waiting_until_the_first_sentence_is_whole():
    clock = Clock()
    stream = DeliveryFilter(clock=clock)
    assert stream.feed("[pause] [empathetic] I'm really sorry to") == []  # the caller hears silence anyway
    assert stream.hold_remaining() == PAUSE_MS / 1000
    clock.now = 0.15
    assert stream.feed(" hear that, Rohan.") == [
        # 150 ms were spent waiting, so the pause before the words is 150 ms shorter.
        Piece("I'm really sorry to hear that, Rohan.", Delivery(EMPATHETIC, ((0, PAUSE_MS - 150),)))
    ]
    assert stream.hold_remaining() is None


def test_first_word_is_heard_at_the_same_moment_however_long_the_words_waited():
    for waited in (0.0, 0.1, 0.25, 0.39):
        clock = Clock()
        stream = DeliveryFilter(clock=clock)
        stream.feed("[pause] I'm really sorry to")
        clock.now = waited
        (piece,) = stream.feed(" hear that.")
        pause_ms = dict(piece.delivery.pauses).get(0, 0)
        assert round(waited * 1000 + pause_ms) == PAUSE_MS, waited  # sent later by exactly the pause it lost


def test_held_words_go_out_when_their_pause_runs_out():
    clock = Clock()
    stream = DeliveryFilter(clock=clock)
    stream.feed("[pause] [empathetic] I'm really sorry to")
    clock.now = 0.5  # the LLM stalled longer than the pause
    assert stream.hold_remaining() == 0
    assert stream.release_held() == [Piece("I'm really sorry to", Delivery(EMPATHETIC))]  # no pause left
    assert stream.hold_remaining() is None and stream.release_held() == []
    assert stream.feed(" hear that.", final=True) == [Piece(" hear that.", Delivery(EMPATHETIC))]
    assert stream.sent_text == "I'm really sorry to hear that."


def test_later_pieces_wait_for_the_sentence_end():
    stream = DeliveryFilter()
    assert stream.feed("Your total outstanding amount is") == [Piece("Your total outstanding amount is", Delivery())]
    assert stream.feed(" ₹1,24,500, and your loan reference") == []
    assert stream.feed(" number is LN7Q92XZ.", final=True) == [
        Piece(" ₹1,24,500, and your loan reference number is LN7Q92XZ.", Delivery())
    ]


def test_very_long_sentence_is_cut_at_a_clause_break():
    pieces = _run("Okay. ", "Rohan, we have " + "several options " * 12, "and one more thing.")
    assert pieces[1].text == "Rohan, " and "".join(p.text for p in pieces).endswith("one more thing.")


def test_pause_inside_a_sentence_stays_in_the_same_piece():
    assert _run("Okay, [pause] let me check.") == [Piece("Okay, let me check.", Delivery(None, ((6, PAUSE_MS),)))]


def test_unfinished_tag_is_held_until_it_completes():
    stream = DeliveryFilter()
    assert stream.feed("Okay. [empa") == [Piece("Okay. ", Delivery())]
    assert stream.feed("thetic]Sorry.", final=True) == [Piece("Sorry.", Delivery(EMPATHETIC))]


def test_unknown_and_cut_off_tags_are_dropped_not_spoken():
    assert _run("[laughs] Sure, I can help.") == [Piece("Sure, I can help.", Delivery())]
    assert _run("Sure. [empath") == [Piece("Sure. ", Delivery())]


def test_back_to_back_pauses_do_not_add_up():
    assert _run("[pause][pause] [pause] Hello.") == [Piece("Hello.", Delivery(None, ((0, PAUSE_MS),)))]


def test_pause_at_the_end_of_a_reply_is_dropped():
    assert _run("Take your time. [pause]") == [Piece("Take your time. ", Delivery())]


def test_long_bracketed_text_is_not_treated_as_a_tag():
    text = "".join(piece.text for piece in _run("See [this part of the agreement for details] please."))
    assert text == "See this part of the agreement for details] please."


def test_removing_a_tag_between_words_keeps_one_space():
    assert "".join(p.text for p in _run("Okay.[neutral] Next.")) == "Okay. Next."
    assert "".join(p.text for p in _run("Okay. [neutral] Next.")) == "Okay. Next."
    assert not any(re.search(r"\s{2}", p.text) for p in _run("Okay. [neutral] Next."))
