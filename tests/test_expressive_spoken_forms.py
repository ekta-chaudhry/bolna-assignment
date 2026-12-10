"""Amounts in Indian numbering and IDs in short groups, for the voice only."""

import pytest

from bolna.helpers.spoken_forms import amount_words, id_groups, indian_number_words, ssml_with_spoken_forms


@pytest.mark.parametrize(
    "number, words",
    [
        (0, "zero"),
        (15, "fifteen"),
        (8500, "eight thousand five hundred"),
        (124500, "one lakh twenty-four thousand five hundred"),
        (100000, "one lakh"),
        (2550000, "twenty-five lakh fifty thousand"),
        (120000000, "twelve crore"),
        (1500000000, "one hundred fifty crore"),
        (99999, "ninety-nine thousand nine hundred ninety-nine"),
    ],
)
def test_indian_number_words(number, words):
    assert indian_number_words(number) == words


def test_amount_words_with_paise_and_singular():
    assert amount_words(1) == "one rupee"
    assert amount_words(8500, 50) == "eight thousand five hundred rupees and fifty paise"


@pytest.mark.parametrize(
    "token, groups",
    [("BK7Q92XZ", ["BK7", "Q92", "XZ"]), ("BK7Q92X", ["BK7", "Q92X"]), ("482193", ["482", "193"])],
)
def test_id_groups(token, groups):
    assert id_groups(token) == groups


@pytest.mark.parametrize(
    "written",
    ["₹1,24,500", "₹ 1,24,500", "Rs 1,24,500", "Rs. 1,24,500", "INR 124500", "₹124,500"],
)
def test_every_way_of_writing_an_amount_is_spoken_in_lakh(written):
    ssml = ssml_with_spoken_forms(f"Your EMI of {written} is due.")
    assert "one lakh twenty-four thousand five hundred rupees" in ssml
    assert ssml.startswith("Your EMI of ") and ssml.endswith(" is due.")


def test_paise_are_spoken():
    assert "eight thousand five hundred rupees and five paise" not in ssml_with_spoken_forms("₹8,500.5")
    assert "eight thousand five hundred rupees and fifty paise" in ssml_with_spoken_forms("₹8,500.5")


def test_id_is_read_in_groups_with_pauses():
    ssml = ssml_with_spoken_forms("Booking BK7Q92XZ is confirmed.")
    assert (
        '<say-as interpret-as="characters">BK7</say-as><break time="300ms"/>'
        '<say-as interpret-as="characters">Q92</say-as><break time="300ms"/>'
        '<say-as interpret-as="characters">XZ</say-as>'
    ) in ssml


@pytest.mark.parametrize("text", ["Pay on the 15th of March 2025.", "Call UPI support.", "Plan B12 is fine."])
def test_ordinary_text_is_left_alone(text):
    assert ssml_with_spoken_forms(text) == text


def test_text_is_escaped_for_ssml():
    assert ssml_with_spoken_forms("Tom & Jerry <3") == "Tom &amp; Jerry &lt;3"
