"""Draws docs/assets/architecture.svg: the request flow as a hand-drawn notebook page.

Every box and arrow is a jittered path, so the page looks drawn by hand but is fully reproducible
(fixed seed). The README shows architecture.jpg, rendered by headless Chrome so the handwriting fonts
(Caveat, Patrick Hand from Google Fonts) load:
    python docs/assets/src/draw_architecture.py && node docs/assets/src/render.mjs
"""

from __future__ import annotations

import math
import random
from pathlib import Path

R = random.Random(26)
W, H = 1600, 1240
OUT = Path(__file__).resolve().parents[1] / "architecture.svg"

INK = "#2b2a33"
BLUE = "#2f5fa8"
RUST = "#c0532d"
GREEN = "#2f7d5b"
MINT = "#7fe0bf"
SKY = "#9fd3ef"
LILAC = "#cbb8f2"
AMBER = "#ffc56b"
CORAL = "#ff9d84"
YELLOW = "#ffe37a"

parts: list[str] = []


def j(a: float = 1.6) -> float:
    return R.uniform(-a, a)


def rough_line(x1, y1, x2, y2, stroke=INK, w=2.2, passes=2, dash="", opacity=1.0):
    out = []
    for p in range(passes):
        mx, my = (x1 + x2) / 2 + j(2.5), (y1 + y2) / 2 + j(2.5)
        o = 1.2 if p else 0
        out.append(
            f'<path d="M{x1 + j(o):.1f} {y1 + j(o):.1f} Q{mx:.1f} {my:.1f} {x2 + j(o):.1f} {y2 + j(o):.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{w if not p else w * 0.6:.1f}" stroke-linecap="round" '
            f'opacity="{opacity if not p else opacity * 0.55:.2f}"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/>'
        )
    return "".join(out)


def rough_rect(x, y, w, h, stroke=INK, fill=None, sw=2.3, r=10):
    s = ""
    if fill:
        # a slightly offset marker wash, like colour laid down before the ink
        s += (f'<path d="{_blob(x + 4, y + 5, w - 4, h - 6, r)}" fill="{fill}" opacity=".55"/>')
    for p in range(2):
        s += f'<path d="{_blob(x, y, w, h, r, 1.8 if p else 1.0)}" fill="none" stroke="{stroke}" ' \
             f'stroke-width="{sw if not p else sw * 0.55:.1f}" stroke-linejoin="round" stroke-linecap="round" ' \
             f'opacity="{1 if not p else .6}"/>'
    return s


def _blob(x, y, w, h, r, k=1.0):
    pts = [(x + r, y), (x + w - r, y), (x + w, y + r), (x + w, y + h - r), (x + w - r, y + h), (x + r, y + h),
           (x, y + h - r), (x, y + r)]
    pts = [(px + j(k), py + j(k)) for px, py in pts]
    d = f"M{pts[0][0]:.1f} {pts[0][1]:.1f}"
    corners = [(x + w, y), (x + w, y + h), (x, y + h), (x, y)]
    for i in range(4):
        a, b = pts[2 * i], pts[2 * i + 1]
        c = corners[i]
        nxt = pts[(2 * i + 2) % 8]
        mid = ((a[0] + b[0]) / 2 + j(k * 1.4), (a[1] + b[1]) / 2 + j(k * 1.4))
        d += f" Q{mid[0]:.1f} {mid[1]:.1f} {b[0]:.1f} {b[1]:.1f} Q{c[0] + j(k):.1f} {c[1] + j(k):.1f} {nxt[0]:.1f} {nxt[1]:.1f}"
    return d + " Z"


def rough_diamond(cx, cy, w, h, fill=None):
    pts = [(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)]
    s = ""
    if fill:
        q = [(px + 4, py + 4) for px, py in pts]
        s += '<path d="M' + " L".join(f"{a:.1f} {b:.1f}" for a, b in q) + f' Z" fill="{fill}" opacity=".55"/>'
    for p in range(2):
        q = [(px + j(1.5), py + j(1.5)) for px, py in pts]
        s += '<path d="M' + " L".join(f"{a:.1f} {b:.1f}" for a, b in q) + \
             f' Z" fill="none" stroke="{INK}" stroke-width="{2.3 if not p else 1.3}" stroke-linejoin="round" opacity="{1 if not p else .6}"/>'
    return s


def arrow(points, stroke=INK, w=2.3, dash="", head=13):
    """A hand-drawn arrow through the given points (smoothed), with an open V head."""
    d = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        mx, my = (x1 + x2) / 2 + j(3), (y1 + y2) / 2 + j(3)
        d += f" Q{mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}"
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    s = f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'
    (x1, y1), (x2, y2) = points[-2], points[-1]
    a = math.atan2(y2 - y1, x2 - x1)
    for side in (-1, 1):
        ang = a + math.pi + side * 0.45 + j(0.06)
        hx, hy = x2 + head * math.cos(ang), y2 + head * math.sin(ang)
        s += f'<path d="M{x2:.1f} {y2:.1f} L{hx:.1f} {hy:.1f}" stroke="{stroke}" stroke-width="{w}" stroke-linecap="round"/>'
    return s


def text(x, y, t, size=26, cls="hand", fill=INK, anchor="start", weight=None, rot=0.0):
    tr = f' transform="rotate({rot} {x} {y})"' if rot else ""
    fw = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x}" y="{y}" class="{cls}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{fw}{tr}>{t}</text>'


def circled(cx, cy, n, color=RUST):
    s = f'<path d="{_blob(cx - 17, cy - 17, 34, 34, 15, 1.2)}" fill="none" stroke="{color}" stroke-width="2.2"/>'
    return s + text(cx, cy + 8, str(n), 24, "hand", color, "middle", 700)


def tape(x, y, w=110, rot=-4):
    return (f'<g transform="rotate({rot} {x + w / 2} {y + 14})"><rect x="{x}" y="{y}" width="{w}" height="28" '
            f'fill="#f3e6c4" opacity=".82"/><path d="M{x} {y} l4 4 l-4 4 l4 4 l-4 4 l4 4 l-4 4 M{x + w} {y} l-4 4 l4 4 l-4 4 l4 4 l-4 4 l4 4" '
            f'stroke="#e7d7ae" stroke-width="1.5" fill="none"/></g>')


def highlight(x, y, w, color, h=16):
    return f'<path d="M{x} {y + j(1)} Q{x + w / 2} {y - 3 + j(2)} {x + w} {y + j(1)} L{x + w + j(2)} {y + h} Q{x + w / 2} {y + h + 3} {x} {y + h + j(1)} Z" fill="{color}" opacity=".6"/>'


def box(x, y, w, h, title, lines, n=None, fill=None, title_size=30):
    s = rough_rect(x, y, w, h, fill=fill)
    tx = x + 22
    if n is not None:
        s += circled(x + 30, y + 34, n)
        tx = x + 58
    s += text(tx, y + 44, title, title_size, "hand", INK, weight=700)
    for i, ln in enumerate(lines):
        s += text(x + 22, y + 78 + i * 26, ln, 21, "note", "#3d3c46")
    return s


# ── the desk and the page ───────────────────────────────────────────────
parts.append(f'<rect width="{W}" height="{H}" fill="#a9cfc6"/>')
parts.append(f'<rect width="{W}" height="{H}" fill="url(#desk)"/>')
px0, py0, px1, py1 = 54, 46, W - 54, H - 40
parts.append(f'<g filter="url(#shadow)"><rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" rx="6" fill="#fbf7ec"/></g>')
parts.append(f'<rect x="{px0}" y="{py0}" width="{px1 - px0}" height="{py1 - py0}" rx="6" fill="url(#paper)"/>')
for yy in range(py0 + 120, py1 - 10, 36):
    parts.append(f'<line x1="{px0}" y1="{yy}" x2="{px1}" y2="{yy}" stroke="#a9c6e8" stroke-width="1" opacity=".55"/>')
parts.append(f'<line x1="150" y1="{py0}" x2="150" y2="{py1}" stroke="#e58f8f" stroke-width="1.6" opacity=".8"/>')
for hy in (230, 620, 1010):
    parts.append(f'<circle cx="100" cy="{hy}" r="17" fill="#a9cfc6"/><circle cx="100" cy="{hy}" r="17" fill="none" stroke="#d9d2bf" stroke-width="2"/>')
parts.append(tape(700, 30, 150, -2))
parts.append(tape(1380, 34, 120, 5))

# ── title ───────────────────────────────────────────────────────────────
parts.append(highlight(176, 104, 560, YELLOW, 22))
parts.append(text(180, 120, "How JustEnough answers one request", 52, "hand", INK, weight=700))
parts.append(text(182, 158, "plan first, check the answer, fix only what is weak, keep learning", 24, "note", BLUE))

# ── row 1: in through the gateway, plan before spending ─────────────────
Y1, H1 = 196, 140
parts.append(box(180, Y1, 175, H1, "Your app", ["any OpenAI client;", "change base_url"]))
parts.append(box(392, Y1, 262, H1, "Gateway", ["/v1/chat/completions", "+ a policy: $ cap, time cap,", "error target α, privacy"], fill=MINT))
parts.append(box(690, Y1, 232, H1, "Privacy guard", ["spots card, Aadhaar, PAN;", "can only tighten the", "policy"], n=1))
parts.append(box(958, Y1, 242, H1, "Need estimator", ["P(success) for every", "route, from similar", "past questions"], n=2))
parts.append(box(1236, Y1, 250, H1, "Planner", ["cheapest route whose", "odds clear the policy,", "under hard caps"], n=3))
for x1, x2 in ((355, 388), (654, 686), (922, 954), (1200, 1232)):
    parts.append(arrow([(x1 + 2, Y1 + 70), (x2, Y1 + 70 + j(2))]))

# planner -> decision diamond
DX, DY = 800, 420
parts.append(arrow([(1360, Y1 + H1 + 4), (1340, 400), (DX + 175, DY)]))
parts.append(rough_diamond(DX, DY, 330, 104, fill=YELLOW))
parts.append(text(DX, DY - 6, "which route is", 25, "hand", INK, "middle", 700))
parts.append(text(DX, DY + 22, "just enough?", 25, "hand", INK, "middle", 700))
parts.append(text(1010, 470, "decided in about 0.1 ms,", 23, "note", BLUE, rot=-2))
parts.append(text(1012, 496, "before a single token is bought", 23, "note", BLUE, rot=-2))

# ── row 2: the five routes ──────────────────────────────────────────────
Y2, H2, BW = 540, 150, 238
routes = [
    ("Tools", ["calculator, dates,", "typed database API"], "$0", "28", MINT),
    ("Small model", ["Qwen3 1.7B, on the", "laptop (Ollama)"], "$0", "40", SKY),
    ("RAG + mid model", ["hybrid search +", "Gemma 4 26B"], "$", "2", LILAC),
    ("Strong model", ["GPT-OSS 120B", "on Groq"], "$$", "56", AMBER),
    ("Full pipeline", ["RAG + 120B + Cohere", "verifier + NLI check"], "$$$$", "24", CORAL),
]
xs = [180 + i * (BW + 24) for i in range(5)]
for (title, lines, cost, n, col), x in zip(routes, xs):
    parts.append(rough_rect(x, Y2, BW, H2, fill=col))
    parts.append(text(x + 18, Y2 + 40, title, 28, "hand", INK, weight=700))
    for i, ln in enumerate(lines):
        parts.append(text(x + 18, Y2 + 72 + i * 25, ln, 20, "note", "#3d3c46"))
    parts.append(text(x + 18, Y2 + 136, cost, 24, "note", RUST, weight=700))
    parts.append(text(x + BW - 16, Y2 + 136, f"{n} / 150", 22, "note", GREEN, "end", 700))
    parts.append(arrow([(DX + (x + BW / 2 - DX) * 0.12, DY + 52), (x + BW / 2, Y2 - 6)], w=1.9, head=11))
parts.append(text(186, 470, "← cheap and fast", 24, "note", GREEN, rot=-3))
parts.append(text(1468, 470, "slow and costly →", 24, "note", RUST, "end", rot=3))
# brace under tools + small model
bx0, bx1, by = xs[0] + 8, xs[1] + BW - 8, Y2 + H2 + 14
parts.append(f'<path d="M{bx0} {by} q8 14 40 14 H{(bx0 + bx1) / 2 - 14} q14 0 14 14 q0 -14 14 -14 H{bx1 - 40} q32 0 40 -14" '
             f'fill="none" stroke="{GREEN}" stroke-width="2.2" stroke-linecap="round"/>')
parts.append(text((bx0 + bx1) / 2, by + 50, "68 of 150 never needed the cloud", 23, "note", GREEN, "middle"))

# ── row 3: score, gate, release or repair ───────────────────────────────
Y3 = 800
parts.append(box(180, Y3, 300, 140, "Reliability fusion", ["logprobs, verifier, NLI", "claim support, agreement", "→ one calibrated P(correct)"], n=5))
# all routes -> fusion
parts.append(rough_line(xs[2] + BW / 2, Y2 + H2 + 6, xs[4] + BW / 2, Y2 + H2 + 6, INK, 1.8, dash="2 7"))
parts.append(arrow([(xs[2] + BW / 2, Y2 + H2 + 6), (700, 790), (486, 826)], w=2))
parts.append(text(836, 742, "every route lands here", 22, "note", BLUE, rot=-3))

GX, GY = 690, 870
parts.append(arrow([(482, GY), (GX - 150, GY)]))
parts.append(rough_diamond(GX, GY, 290, 124, fill=MINT))
parts.append(circled(GX - 108, GY - 46, 6))
parts.append(text(GX, GY - 4, "P(correct) ≥ τ(α) ?", 25, "hand", INK, "middle", 700))
parts.append(text(GX, GY + 24, "Learn-then-Test gate", 20, "note", "#3d3c46", "middle"))

# yes -> released
parts.append(arrow([(GX, GY + 64), (GX + j(3), 1000)], stroke=GREEN, w=2.6))
parts.append(text(GX + 14, 975, "yes", 26, "hand", GREEN, weight=700))
parts.append(rough_rect(560, 1004, 270, 120, fill=MINT))
parts.append(text(582, 1046, "Answer released ✓", 29, "hand", GREEN, weight=700))
parts.append(text(582, 1078, "with its route, P(correct),", 20, "note", "#3d3c46"))
parts.append(text(582, 1102, "cost and a trace id", 20, "note", "#3d3c46"))

# no -> repair -> back to the routes
parts.append(arrow([(GX + 146, GY), (912, GY)], stroke=RUST, w=2.6))
parts.append(text(852, GY - 14, "no", 26, "hand", RUST, weight=700))
parts.append(box(916, 800, 290, 150, "Diagnose + repair", ["name what is weak, buy the", "cheapest fix: re-retrieve,", "redo claims, step up a tier"], n=7, fill="#ffd9c9", title_size=28))
parts.append(arrow([(1060, 798), (1080, 750), (xs[3] + BW / 2 + 30, Y2 + H2 + 4)], stroke=RUST, w=2.4, dash="9 8"))
parts.append(text(1112, 768, "rerun only what is weak", 22, "note", RUST, rot=-4))
parts.append(text(GX - 140, GY + 98, "τ is certified on data it never saw", 21, "note", BLUE, "end", rot=-2))

# ── learning loop ───────────────────────────────────────────────────────
parts.append(box(916, 1000, 290, 136, "Keeps learning", ["bandit, kNN memory, drift", "alarm, shadow audits,", "certified answer cache"], n=8, fill=SKY, title_size=28))
parts.append(arrow([(832, 1070), (912, 1070)], stroke=BLUE, w=2.2, dash="3 7"))
parts.append(arrow([(1208, 1066), (1221, 1000), (1222, 800), (1500, 770), (1512, 400), (1490, Y1 + H1 - 10)], stroke=BLUE, w=2.2, dash="3 7"))
parts.append(text(1536, 590, "outcomes update the estimator and the planner", 22, "note", BLUE, "middle", rot=-90))

# circled step 4 next to the routes heading
parts.append(circled(166 + 0, Y2 - 30, 4))
parts.append(text(196, Y2 - 22, "run it as a parallel graph", 22, "note", "#3d3c46"))

# ── sticky note with the measured result ────────────────────────────────
sx, sy = 1232, 924
parts.append(f'<g transform="rotate(3 {sx + 130} {sy + 130})"><rect x="{sx}" y="{sy}" width="0" height="0"/></g>')
parts.append(f'<g transform="rotate(3.5 1370 1060)" filter="url(#shadow)"><rect x="1236" y="948" width="250" height="200" fill="#fff1a1"/></g>')
parts.append(tape(1300, 930, 110, -6))
parts.append(f'<g transform="rotate(3.5 1370 1060)">'
             + text(1254, 996, "measured, 150 test Qs", 22, "note", "#5b5232")
             + text(1254, 1040, "87.3% right", 34, "hand", GREEN, weight=700)
             + text(1254, 1068, "vs 77.3% for the max", 21, "note", "#3d3c46")
             + text(1254, 1104, "at 32% of the cost", 30, "hand", RUST, weight=700)
             + text(1254, 1132, "real bill: $0", 22, "note", "#3d3c46")
             + "</g>")

defs = f"""<defs>
<style>
@import url('https://fonts.googleapis.com/css2?family=Caveat:wght@500;700&amp;family=Patrick+Hand&amp;display=block');
.hand {{ font-family: 'Caveat', 'Bradley Hand', 'Segoe Print', cursive; }}
.note {{ font-family: 'Patrick Hand', 'Caveat', 'Bradley Hand', 'Segoe Print', cursive; }}
</style>
<filter id="shadow" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="6" stdDeviation="8" flood-color="#2b4a44" flood-opacity=".28"/></filter>
<filter id="grain"><feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="2" seed="7"/><feColorMatrix values="0 0 0 0 .45  0 0 0 0 .40  0 0 0 0 .30  0 0 0 .09 0"/></filter>
<pattern id="paper" width="{W}" height="{H}" patternUnits="userSpaceOnUse"><rect width="{W}" height="{H}" filter="url(#grain)"/></pattern>
<pattern id="desk" width="{W}" height="{H}" patternUnits="userSpaceOnUse"><rect width="{W}" height="{H}" filter="url(#grain)" opacity=".8"/></pattern>
</defs>"""

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
       f'aria-label="JustEnough AI architecture drawn as a notebook flowchart">{defs}' + "".join(parts) + "</svg>\n")
OUT.write_text(svg, encoding="utf-8")
print(OUT)
