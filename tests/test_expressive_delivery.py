"""Expressive delivery: the LLM's tone tags become delivery notes and never reach speech text.

Chunks can split anywhere, so every test that matters is run over every possible split.
"""

from bolna.helpers.delivery import PAUSE_MS, Delivery, DeliveryFilter, Piece

EMPATHETIC = "empathetic"

LOAN_REPLY = (
    "[pause] [empathetic]I'm really sorry to hear that. [pause] There's no pressure to sort it out today."
    "[neutral] Your EMI of ₹1,24,500 for booking BK7Q92XZ can wait."
)

LOAN_PIECES = [
    Piece("I'm really sorry to hear that. ", Delivery(EMPATHETIC, PAUSE_MS)),
    Piece("There's no pressure to sort it out today.", Delivery(EMPATHETIC, PAUSE_MS)),
    Piece(" Your EMI of ₹1,24,500 for booking BK7Q92XZ can wait.", Delivery(None, 0)),
]


def _run(*chunks):
    stream = DeliveryFilter()
    pieces = []
    for chunk in chunks[:-1]:
        pieces += stream.feed(chunk)
    return pieces + stream.feed(chunks[-1], final=True)


def _merged(pieces):
    """Join neighbours that sound the same, so results from different splits compare equal."""
    merged = []
    for piece in pieces:
        if merged and piece.delivery == Delivery(merged[-1].delivery.style, 0):
            merged[-1] = Piece(merged[-1].text + piece.text, merged[-1].delivery)
        else:
            merged.append(piece)
    return merged


def _all_splits(text):
    """Every way to cut the text into three chunks."""
    for i in range(len(text) + 1):
        for j in range(i, len(text) + 1):
            yield text[:i], text[i:j], text[j:]


def test_plain_reply_passes_through_unchanged():
    reply = "Your EMI of 8,500 rupees is due on the 15th. Would you like to pay by UPI?"
    assert _run(reply) == [Piece(reply, Delivery())]


def test_loan_reply_becomes_clean_text_with_delivery_notes():
    assert _run(LOAN_REPLY) == LOAN_PIECES


def test_every_split_gives_the_same_speech_and_delivery():
    for chunks in _all_splits(LOAN_REPLY):
        assert _merged(_run(*chunks)) == LOAN_PIECES, chunks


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


def test_ordinary_words_are_released_at_once():
    stream = DeliveryFilter()
    assert stream.feed("I'm really sorry to hear that") == [Piece("I'm really sorry to hear that", Delivery())]


def test_unfinished_tag_is_held_until_it_completes():
    stream = DeliveryFilter()
    assert stream.feed("Okay. [empa") == [Piece("Okay. ", Delivery())]
    assert stream.feed("thetic]Sorry.") == [Piece("Sorry.", Delivery(EMPATHETIC, 0))]


def test_unknown_and_cut_off_tags_are_dropped_not_spoken():
    assert _run("[laughs] Sure, I can help.") == [Piece("Sure, I can help.", Delivery())]
    assert _run("Sure. [empath") == [Piece("Sure. ", Delivery())]


def test_back_to_back_pauses_do_not_add_up():
    assert _run("[pause][pause] [pause] Hello.") == [Piece("Hello.", Delivery(None, PAUSE_MS))]


def test_pause_at_the_end_of_a_reply_is_dropped():
    assert _run("Take your time. [pause]") == [Piece("Take your time. ", Delivery())]


def test_long_bracketed_text_is_not_treated_as_a_tag():
    assert _run("See [this part of the agreement for details] please.") == [
        Piece("See this part of the agreement for details] please.", Delivery())
    ]


def test_removing_a_tag_between_words_keeps_one_space():
    assert _merged(_run("Okay.[neutral] Next.")) == [Piece("Okay. Next.", Delivery())]
    assert _merged(_run("Okay. [neutral] Next.")) == [Piece("Okay. Next.", Delivery())]
