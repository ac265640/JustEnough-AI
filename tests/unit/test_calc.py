from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from justenough.nodes.calc import CalcError, compute, safe_eval, solve_equation


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        ("What is 18.5% of 43,250 plus GST at 18%?", 9441.475),
        ("18.5% of 43,250", 8001.25),
        ("2500 less 10% discount", 2250),
        ("(12+3)*4^2", 240),
        ("sqrt(144) + 10% of 50", 17),
        ("7 divided by 2", 3.5),
    ],
)
def test_natural_language_arithmetic(q: str, expected: float) -> None:
    out = compute(q)
    assert out.error is None
    assert out.value == pytest.approx(expected)


@pytest.mark.parametrize(
    "attack",
    [
        "__import__('os').system('ls')",
        "(1).__class__",
        "open('x')",
        "[x for x in range(10)]",
        "lambda: 1",
        "9**9**9",
        "10**1001",
        "'a'*10",
        "eval('1')",
        "1" * 400,
    ],
)
def test_injection_and_bombs_rejected(attack: str) -> None:
    with pytest.raises(CalcError):
        safe_eval(attack)


def test_division_by_zero_is_typed() -> None:
    with pytest.raises(CalcError):
        safe_eval("1/0")


def test_equation_path() -> None:
    assert solve_equation("2*x + 3 = 11") == ["4"]
    with pytest.raises(CalcError):
        solve_equation("__import__('os') = 1")


ints = st.integers(min_value=-10**6, max_value=10**6)


@settings(max_examples=200, deadline=None)
@given(ints, ints, ints, st.sampled_from(["+", "-", "*"]))
def test_matches_python_arithmetic(a: int, b: int, c: int, op: str) -> None:
    expr = f"({a}) {op} ({b}) + ({c})"
    assert safe_eval(expr) == eval(expr)  # trusted, generated input only


@settings(max_examples=100, deadline=None)
@given(ints, st.integers(min_value=1, max_value=10**6))
def test_division_matches(a: int, b: int) -> None:
    assert safe_eval(f"{a} / {b}") == pytest.approx(a / b)
