"""``mock_db``: a mock enterprise API backed by SQLite.

Demonstrates external tool invocation safely and offline. The model never
writes SQL: it picks one of a few typed functions and fills its arguments
as JSON, which are validated against the function's schema before a fixed,
parameterised query runs.

Functions
    get_order_status(order_id: str)
    get_account_balance(customer_id: str)
    list_products(category: str)
    get_customer_orders(customer_id: str)

The database is generated deterministically by ``build_mock_db`` so every
benchmark question has a fixed ground truth.
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from justenough.core.config import REPO_ROOT
from justenough.core.types import Msg, NodeSpec
from justenough.nodes.base import Node, NodeContext

DEFAULT_DB = REPO_ROOT / "data" / "mock_db.sqlite"

CATEGORIES = ["blenders", "headphones", "kettles", "laptops", "monitors", "phones"]
STATUSES = ["processing", "shipped", "in_transit", "delivered", "cancelled", "returned"]
FIRST = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Meera", "Kabir", "Isha", "Arjun", "Diya"]
LAST = ["Sharma", "Iyer", "Patel", "Reddy", "Gupta", "Nair", "Singh", "Das", "Rao", "Mehta"]


class MockDBError(ValueError):
    pass


def build_mock_db(path: Path = DEFAULT_DB, seed: int = 26) -> Path:
    """(Re)create the mock database with deterministic contents."""
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customers(customer_id TEXT PRIMARY KEY, name TEXT, tier TEXT, balance_inr REAL);
        CREATE TABLE products(sku TEXT PRIMARY KEY, name TEXT, category TEXT, price_inr REAL, in_stock INTEGER);
        CREATE TABLE orders(order_id TEXT PRIMARY KEY, customer_id TEXT, sku TEXT, qty INTEGER,
                            status TEXT, order_date TEXT, eta TEXT);
        """
    )
    for i in range(1, 41):
        con.execute(
            "INSERT INTO customers VALUES (?,?,?,?)",
            (f"C{1000 + i}", f"{rng.choice(FIRST)} {rng.choice(LAST)}", rng.choice(["basic", "plus", "pro"]),
             round(rng.uniform(0, 25000), 2)),
        )
    skus = []
    for cat in CATEGORIES:
        for j in range(1, 5):
            sku = f"{cat[:3].upper()}-{j:02d}"
            skus.append(sku)
            con.execute(
                "INSERT INTO products VALUES (?,?,?,?,?)",
                (sku, f"{cat[:-1].title()} Model {j}", cat, float(rng.choice([999, 1499, 2499, 3999, 7999, 14999, 49999])),
                 rng.randint(0, 1)),
            )
    for k in range(1, 121):
        d = f"2026-{rng.randint(8, 11):02d}-{rng.randint(1, 28):02d}"
        con.execute(
            "INSERT INTO orders VALUES (?,?,?,?,?,?,?)",
            (f"ORD-{50000 + k}", f"C{1000 + rng.randint(1, 40)}", rng.choice(skus), rng.randint(1, 3),
             rng.choice(STATUSES), d, f"2026-12-{rng.randint(1, 20):02d}"),
        )
    con.commit()
    con.close()
    return path


@dataclass(frozen=True, slots=True)
class ToolFn:
    name: str
    arg: str
    pattern: str  # validation regex for the single argument
    sql: str
    many: bool = False


FUNCTIONS: dict[str, ToolFn] = {
    f.name: f
    for f in (
        ToolFn("get_order_status", "order_id", r"ORD-\d{5}",
               "SELECT o.order_id, o.status, o.order_date, o.eta, o.qty, p.name AS product "
               "FROM orders o JOIN products p ON p.sku = o.sku WHERE o.order_id = ?"),
        ToolFn("get_account_balance", "customer_id", r"C\d{4}",
               "SELECT customer_id, name, tier, balance_inr FROM customers WHERE customer_id = ?"),
        ToolFn("list_products", "category", "|".join(CATEGORIES),
               "SELECT sku, name, price_inr, in_stock FROM products WHERE category = ? ORDER BY price_inr", many=True),
        ToolFn("get_customer_orders", "customer_id", r"C\d{4}",
               "SELECT order_id, status, order_date FROM orders WHERE customer_id = ? ORDER BY order_date", many=True),
    )
}

SCHEMA_PROMPT = (
    "You map a user question to exactly one function call. Functions:\n"
    + "\n".join(f"- {f.name}({f.arg}: string matching /{f.pattern}/)" for f in FUNCTIONS.values())
    + '\nReply with JSON only: {"function": "<name>", "args": {"<arg>": "<value>"}}. '
    'If none applies reply {"function": null}.'
)


class MockDB:
    def __init__(self, path: Path = DEFAULT_DB) -> None:
        if not path.exists():
            build_mock_db(path)
        self.path = path

    def call(self, function: str, args: dict[str, Any]) -> Any:
        fn = FUNCTIONS.get(function)
        if fn is None:
            raise MockDBError(f"unknown function {function!r}")
        if set(args) != {fn.arg}:
            raise MockDBError(f"{function} expects exactly {{{fn.arg!r}}}, got {sorted(args)}")
        val = str(args[fn.arg]).strip()
        if fn.arg == "category":
            val = val.lower()
        if not re.fullmatch(fn.pattern, val):
            raise MockDBError(f"invalid {fn.arg} {val!r}")
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            rows = [dict(r) for r in con.execute(fn.sql, (val,)).fetchall()]
        finally:
            con.close()
        if not fn.many:
            if not rows:
                raise MockDBError(f"no record for {fn.arg}={val}")
            return rows[0]
        return rows


def rule_extract(text: str) -> tuple[str, dict[str, str]] | None:
    """Deterministic argument extraction for unambiguous ids; LLM fallback otherwise."""
    if m := re.search(r"ORD-\d{5}", text, re.I):
        return "get_order_status", {"order_id": m.group(0).upper()}
    if m := re.search(r"\bC\d{4}\b", text, re.I):
        fn = "get_customer_orders" if re.search(r"\borders?\b", text, re.I) else "get_account_balance"
        return fn, {"customer_id": m.group(0).upper()}
    for cat in CATEGORIES:
        if re.search(rf"\b{cat[:-1]}s?\b", text, re.I):
            return "list_products", {"category": cat}
    return None


def parse_call(raw: str) -> tuple[str, dict[str, Any]] | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise MockDBError("extractor returned no JSON")
    obj = json.loads(m.group(0))
    if not obj.get("function"):
        return None
    return str(obj["function"]), dict(obj.get("args") or {})


class MockDBNode(Node):
    """Inputs: optional ``call`` = (function, args); else rules, else the S model."""

    def __init__(self, router: Any = None, db: MockDB | None = None, spec: NodeSpec | None = None) -> None:
        super().__init__(spec or NodeSpec(name="mock_db", kind="tool", outputs=("tool_result",)))
        self.db = db or MockDB()
        self.router = router
        self.extract_role = "S"

    async def _extract(self, text: str) -> tuple[str, dict[str, Any]] | None:
        if self.router is None:
            return None
        gen = await self.router.call(
            self.extract_role, [Msg("system", SCHEMA_PROMPT), Msg("user", text)], json_mode=True, max_tokens=96
        )
        return parse_call(gen.text)

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        call: tuple[str, dict[str, Any]] | None = ctx.inp("call") or rule_extract(ctx.request.text)
        source = "rules"
        if call is None:
            call, source = await self._extract(ctx.request.text), "llm"
        if call is None:
            raise MockDBError("no applicable function")
        fn, args = call
        rows = self.db.call(fn, args)
        m.record({"function": fn, "args": args, "result": rows, "extracted_by": source}, tool_check=1.0)


ToolCallable = Callable[[str, dict[str, Any]], Any]

if __name__ == "__main__":  # pragma: no cover
    import sys

    db = MockDB()
    c = rule_extract(" ".join(sys.argv[1:]))
    print(c, db.call(*c) if c else "no call")
