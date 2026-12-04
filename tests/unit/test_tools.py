from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from justenough.nodes.datetime_units import DateUnitsError, solve
from justenough.nodes.mock_db import MockDB, MockDBError, build_mock_db, parse_call, rule_extract

TODAY = date(2026, 12, 5)


@pytest.mark.parametrize(
    ("q", "value"),
    [
        ("How many days between 2026-01-15 and 2026-03-01?", 45),
        ("What date is 45 days after 2026-11-20?", "2027-01-04"),
        ("What date is 2 weeks before 2026-03-01?", "2026-02-15"),
        ("what weekday is 2027-02-14", "Sunday"),
        ("how many days from today until 2026-12-25", 20),
    ],
)
def test_dates(q: str, value: object) -> None:
    assert solve(q, TODAY).value == value


def test_units_and_tz() -> None:
    assert solve("convert 5 miles to km", TODAY).value == pytest.approx(8.04672)
    assert solve("72 fahrenheit in celsius", TODAY).value == pytest.approx(22.2222, rel=1e-4)
    assert solve("convert 14:30 from asia/kolkata to america/new_york", TODAY).value.startswith("2026-12-05T04:00")


def test_unrecognised_raises() -> None:
    with pytest.raises(DateUnitsError):
        solve("tell me a joke", TODAY)


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> MockDB:
    return MockDB(build_mock_db(Path(tmp_path_factory.mktemp("db")) / "m.sqlite"))


def test_db_is_deterministic(tmp_path: Path, db: MockDB) -> None:
    other = MockDB(build_mock_db(tmp_path / "b.sqlite"))
    assert other.call("get_order_status", {"order_id": "ORD-50007"}) == db.call("get_order_status", {"order_id": "ORD-50007"})


def test_typed_calls(db: MockDB) -> None:
    assert db.call(*rule_extract("where is ORD-50001"))["order_id"] == "ORD-50001"
    assert len(db.call(*rule_extract("list your kettles"))) == 4
    assert "balance_inr" in db.call(*rule_extract("balance for C1005"))


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        ("drop_table", {"x": "1"}),
        ("get_order_status", {"order_id": "ORD-1; DROP TABLE orders"}),
        ("get_order_status", {"order_id": "ORD-50001", "extra": "1"}),
        ("list_products", {"category": "weapons"}),
    ],
)
def test_validation_blocks_bad_calls(db: MockDB, fn: str, args: dict[str, str]) -> None:
    with pytest.raises(MockDBError):
        db.call(fn, args)


def test_parse_llm_call() -> None:
    assert parse_call('sure: {"function": "list_products", "args": {"category": "phones"}}') == (
        "list_products",
        {"category": "phones"},
    )
    assert parse_call('{"function": null}') is None
