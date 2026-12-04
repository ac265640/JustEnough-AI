from __future__ import annotations

import pytest

from bench.graders import extract_letter, extract_number, grade


@pytest.mark.parametrize(
    ("text", "num"),
    [("The total is $1,234.50.", 1234.5), ("So the answer is 42.", 42), ("**INR 4,718.82**", 4718.82),
     ("18% of 4500 = 810", 810), ("It takes 3 minutes.", 3), ("no numbers", None), ("-7 degrees", -7)],
)
def test_extract_number(text: str, num: float | None) -> None:
    assert extract_number(text) == num


@pytest.mark.parametrize(
    ("text", "letter"),
    [("The answer is (C)", "C"), ("B. Paris", "B"), ("**D**", "D"), ("Answer: a", "A"), ("I pick option B because...", "B")],
)
def test_extract_letter(text: str, letter: str) -> None:
    assert extract_letter(text) == letter


def g(grader: str, ref: object, ans: str) -> bool:
    return grade({"grader": grader, "reference": ref}, ans)


def test_numeric_tolerance() -> None:
    assert g("numeric", 9441.475, "That comes to 9,441.48 rupees.")
    assert not g("numeric", 9441.475, "That comes to 9,600 rupees.")
    assert g("numeric", 0.0, "The fee is 0.")


def test_alias_whole_word() -> None:
    assert g("alias", ["Au"], "The symbol for gold is Au.")
    assert not g("alias", ["K"], "The symbol is Kr.")
    assert g("alias", ["30"], "You have 30 days.")
    assert not g("alias", ["30"], "You have 300 days.")
    assert not g("alias", ["no"], "")


def test_squad_and_unanswerable() -> None:
    assert g("squad_f1", ["1 July 1851"], "Victoria became separate on **July 1, 1851**.")
    assert not g("squad_f1", ["1 July 1851"], "It was 1 January 1860.")
    assert g("unanswerable", [], "The provided information does not mention a lifetime warranty.")
    assert g("unanswerable", [], "I'm not sure; it is not covered in the evidence.")
    assert not g("unanswerable", [], "Yes, there is a lifetime warranty.")
    assert g("exact", "2026-03-01", "The date is 2026-03-01 (Sunday).")
