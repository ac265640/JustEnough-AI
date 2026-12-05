"""``calc``: safe arithmetic and algebra, never ``eval``.

Expressions are parsed with ``ast.parse(mode="eval")`` and walked against a
strict whitelist (numbers, + - * / // % **, unary +/-, and a few named
functions). Anything else, including attribute access, names, subscripts,
lambdas and comprehensions, is rejected before evaluation. Exponents and
result magnitude are bounded so ``9**9**9`` cannot hang the worker.

Natural-language percent phrases are rewritten first:
``"18.5% of 43,250"`` -> ``(18.5/100)*43250``; ``"x plus 18%"`` -> ``x*(1+18/100)``.

Algebra (``solve`` / ``simplify``) goes through SymPy on a parsed expression
with a fixed symbol table, never ``sympify`` on raw user text.

Run standalone: ``python -m justenough.nodes.calc "18.5% of 43,250 plus 18%"``.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from justenough.core.types import NodeSpec
from justenough.nodes.base import Node, NodeContext

MAX_EXPR_LEN = 300
MAX_EXPONENT = 1000
MAX_MAGNITUDE = 1e100

_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "ceil": math.ceil,
    "floor": math.floor,
}
_CONSTS = {"pi": math.pi, "e": math.e}


class CalcError(ValueError):
    pass


def normalise(text: str) -> str:
    """Rewrite common natural-language arithmetic into a plain expression."""
    s = text.strip().rstrip("?.").lower()
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 43,250 -> 43250
    s = re.sub(r"[$₹€£]", "", s)
    s = re.sub(r"\b(?:rupees?|rs\.?|inr|dollars?|usd|euros?|eur|pounds?|gbp)(?=\W|$)", "", s)  # units of money
    s = s.replace("×", "*").replace("÷", "/").replace("^", "**")  # noqa: RUF001
    s = re.sub(r"^(what is|what's|calculate|compute|evaluate)\s+", "", s)
    # "A plus/minus N%" -> "A*(1 ± N/100)", applied to everything to its left
    s = re.sub(
        r"^(.*?)\s*(plus|\+|add|with|including|minus|-|less)\s*(?:[a-z]+\s+){0,2}?(?:at\s+|of\s+)?"
        r"(\d+(?:\.\d+)?)\s*%\s*(?:[a-z]+)?$",
        lambda mt: f"({mt.group(1)})*(1{'-' if mt.group(2) in ('minus', '-', 'less') else '+'}{mt.group(3)}/100)",
        s,
    )
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*(?:[a-z]+\s+){0,2}?(?:of|on)\s*", r"(\1/100)*", s)  # "18% gst on 4500"
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    s = re.sub(r"\btimes\b|\bmultiplied by\b", "*", s)
    s = re.sub(r"\bdivided by\b|\bover\b", "/", s)
    s = re.sub(r"\bplus\b", "+", s)
    s = re.sub(r"\bminus\b", "-", s)
    s = re.sub(r"\bsquared\b", "**2", s)
    return s.strip()


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise CalcError(f"unsupported constant {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise CalcError(f"unknown name {node.id!r}")
    if isinstance(node, ast.BinOp):
        op = _BINOPS.get(type(node.op))
        if op is None:
            raise CalcError(f"operator {type(node.op).__name__} not allowed")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalcError("exponent too large")
        if isinstance(node.op, ast.Pow) and abs(left) > 1 and abs(right) * math.log10(abs(left)) > 100:
            raise CalcError("result too large")
        try:
            out = op(left, right)
        except ZeroDivisionError as exc:
            raise CalcError("division by zero") from exc
        return _bounded(out)
    if isinstance(node, ast.UnaryOp):
        uop = _UNARY.get(type(node.op))
        if uop is None:
            raise CalcError(f"unary {type(node.op).__name__} not allowed")
        return uop(_eval(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS or node.keywords:
            raise CalcError("function not allowed")
        args = [_eval(a) for a in node.args]
        try:
            return _bounded(_FUNCS[node.func.id](*args))
        except (ValueError, TypeError, OverflowError) as exc:
            raise CalcError(f"{node.func.id}: {exc}") from exc
    raise CalcError(f"syntax {type(node).__name__} not allowed")


def _bounded(x: Any) -> Any:
    if isinstance(x, complex) or (isinstance(x, float) and not math.isfinite(x)):
        raise CalcError("non-finite or complex result")
    if abs(x) > MAX_MAGNITUDE:
        raise CalcError("result too large")
    return x


def safe_eval(expr: str) -> float | int:
    """Evaluate a whitelisted arithmetic expression. Raises ``CalcError``."""
    if len(expr) > MAX_EXPR_LEN:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"cannot parse: {exc.msg}") from exc
    result = _eval(tree)
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        return int(result)
    return result


def solve_equation(equation: str, var: str = "x") -> list[str]:
    """Solve a single-variable equation like ``2*x + 3 = 11`` with SymPy.

    The text is checked by the same AST whitelist (with ``var`` allowed as a
    name) before SymPy sees it.
    """
    import sympy as sp

    if len(equation) > MAX_EXPR_LEN or equation.count("=") != 1:
        raise CalcError("expected one equation of the form lhs = rhs")
    lhs, rhs = equation.split("=")
    sym = sp.Symbol(var)
    exprs = []
    for side in (lhs, rhs):
        tree = ast.parse(side.strip(), mode="eval")
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id not in (var, *_CONSTS):
                raise CalcError(f"unknown name {n.id!r}")
            if isinstance(n, ast.Attribute | ast.Subscript | ast.Lambda | ast.Call):
                raise CalcError("only arithmetic is allowed in equations")
        exprs.append(sp.parse_expr(side.strip(), local_dict={var: sym, "pi": sp.pi, "e": sp.E}, evaluate=True))
    sols = sp.solve(sp.Eq(exprs[0], exprs[1]), sym)
    return [str(sp.nsimplify(s)) for s in sols]


def format_number(x: float | int) -> str:
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:,.6f}".rstrip("0").rstrip(".")


@dataclass(slots=True)
class CalcOutput:
    expression: str
    value: float | int | None
    text: str
    error: str | None = None


def compute(text: str) -> CalcOutput:
    """Normalise and evaluate; equations go to the SymPy path."""
    if "=" in text and re.search(r"\b[a-z]\b", text.lower()):
        try:
            sols = solve_equation(text.replace("==", "="))
            return CalcOutput(text, None, ", ".join(sols) or "no solution")
        except (CalcError, SyntaxError, Exception) as exc:  # sympy raises many types
            return CalcOutput(text, None, "", error=str(exc))
    expr = normalise(text)
    try:
        val = safe_eval(expr)
    except CalcError as exc:
        return CalcOutput(expr, None, "", error=str(exc))
    return CalcOutput(expr, val, format_number(val))


class CalcNode(Node):
    """Inputs: ``expression`` (preferred, e.g. from an extractor) or the request text."""

    def __init__(self, spec: NodeSpec | None = None) -> None:
        super().__init__(spec or NodeSpec(name="calc", kind="tool", inputs=("text",), outputs=("tool_result",)))

    async def _run(self, ctx: NodeContext, m: Any) -> None:
        src = ctx.inp("expression") or ctx.request.text
        out = compute(src)
        if out.error:
            m.record(out, tool_check=0.0)
            raise CalcError(out.error)
        # tool_check: re-evaluating the normalised expression reproduces the value
        recheck = 1.0 if out.value is None or safe_eval(out.expression) == out.value else 0.0
        m.record(out, tool_check=recheck)


if __name__ == "__main__":  # pragma: no cover
    import sys

    res = compute(" ".join(sys.argv[1:]))
    print(f"expression: {res.expression}\nresult:     {res.text or res.error}")
