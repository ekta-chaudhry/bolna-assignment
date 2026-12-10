"""Azure renders a piece's delivery note as SSML, and is unchanged when there is no note."""

import xml.etree.ElementTree as ET

from bolna.synthesizer.azure_synthesizer import build_ssml

VOICE, LANG = "en-IN-NeerjaNeural", "en-IN"


def _parse(ssml):
    return ET.fromstring(ssml)  # raises if the SSML is not well-formed


def test_no_note_and_normal_speed_sends_plain_text_as_before():
    assert build_ssml("Your EMI of ₹1,24,500 is due.", VOICE, LANG) is None


def test_no_note_with_speed_is_byte_identical_to_before():
    assert build_ssml("Hi & bye", VOICE, LANG, speed=1.2) == (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-IN">'
        '<voice name="en-IN-NeerjaNeural"><prosody rate="1.2">Hi &amp; bye</prosody></voice></speak>'
    )


def test_empathetic_piece_gets_style_pause_and_softer_slower_prosody():
    ssml = build_ssml("I'm really sorry to hear that.", VOICE, LANG, delivery={"style": "empathetic", "pauses": ((0, 400),)})
    _parse(ssml)
    assert '<mstts:express-as style="empathetic"><prosody rate="-10%" volume="-10%" pitch="-3%">' in ssml
    assert '<break time="400ms"/>I\'m really sorry to hear that.</prosody>' in ssml


def test_pause_inside_a_piece_is_a_break_at_that_spot_in_one_request():
    text = "Sorry to hear that. There's no pressure, your ₹8,500 can wait."
    ssml = build_ssml(text, VOICE, LANG, delivery={"style": "empathetic", "pauses": ((0, 400), (20, 400))})
    _parse(ssml)
    assert ssml.count('<break time="400ms"/>') == 2
    assert "Sorry to hear that. <break time=\"400ms\"/>There's no pressure" in ssml
    assert "eight thousand five hundred rupees" in ssml


def test_plain_note_still_speaks_amounts_and_ids():
    ssml = build_ssml("Your EMI of ₹1,24,500 for BK7Q92XZ.", VOICE, LANG, delivery={"style": None, "pauses": ()})
    _parse(ssml)
    assert "one lakh twenty-four thousand five hundred rupees" in ssml
    assert '<say-as interpret-as="characters">BK7</say-as>' in ssml
    assert "express-as" not in ssml and "<break time=\"400ms\"" not in ssml


def test_pause_is_capped_and_unknown_style_ignored():
    ssml = build_ssml("Okay.", VOICE, LANG, delivery={"style": "whispering", "pauses": ((0, 5000),)})
    _parse(ssml)
    assert '<break time="1000ms"/>' in ssml and "express-as" not in ssml


def test_speed_still_applies_around_an_expressive_piece():
    ssml = build_ssml("Sorry.", VOICE, LANG, speed=1.1, delivery={"style": "empathetic", "pauses": ()})
    _parse(ssml)
    assert ssml.count('<prosody rate="1.1">') == 1


def test_expressive_pieces_drop_azures_padding_mid_sentence_and_keep_a_breath_after_a_sentence():
    # Azure adds ~0.2 s before and ~0.9 s after each request; at every piece boundary that was dead air.
    mid = build_ssml("I'm really sorry to", VOICE, LANG, delivery={"style": "empathetic", "pauses": ((0, 400),)})
    end = build_ssml(" hear that, Rohan. ", VOICE, LANG, delivery={"style": "empathetic", "pauses": ()})
    for ssml in (mid, end):
        _parse(ssml)
        assert '<voice name="en-IN-NeerjaNeural"><mstts:silence type="Leading-exact" value="0ms"/>' in ssml
    assert '<mstts:silence type="Tailing-exact" value="0ms"/>' in mid
    assert '<mstts:silence type="Tailing-exact" value="200ms"/>' in end
    assert '<break time="400ms"/>' in mid  # an intended pause is still there


def test_without_a_delivery_note_azure_keeps_its_own_padding():
    assert build_ssml("Hello.", VOICE, LANG) is None
    assert "mstts:silence" not in build_ssml("Hello.", VOICE, LANG, speed=1.2)


def test_empathetic_yes_no_question_rises_at_the_end_instead_of_falling():
    ssml = build_ssml(
        "I'm sorry to hear that. Would you like to move your EMI date?", VOICE, LANG, delivery={"style": "empathetic", "pauses": ()}
    )
    _parse(ssml)
    # The statement keeps the softer, lower pitch; the question loses it and rises over its last quarter.
    assert '<prosody rate="-10%" volume="-10%" pitch="-3%">I\'m sorry to hear that. </prosody>' in ssml
    assert (
        '<prosody rate="-10%" volume="-10%" contour="(0%,+0%) (75%,+0%) (100%,+20%)">'
        "Would you like to move your EMI date?</prosody>"
    ) in ssml


def test_question_rise_keeps_pauses_and_spoken_amounts():
    text = " Would you like to pay ₹8,500 now?"
    ssml = build_ssml(text, VOICE, LANG, delivery={"style": "empathetic", "pauses": ((1, 250),)})
    _parse(ssml)
    assert 'contour="(0%,+0%) (75%,+0%) (100%,+20%)"><break time="250ms"/>Would you like to pay' in ssml
    assert "eight thousand five hundred rupees" in ssml and "pitch=" not in ssml


def test_wh_questions_and_neutral_questions_keep_their_natural_tone():
    for text, style in (("What date suits you?", "empathetic"), ("Would you like to pay by UPI?", None)):
        ssml = build_ssml(text, VOICE, LANG, delivery={"style": style, "pauses": ()})
        _parse(ssml)
        assert "contour" not in ssml, text
