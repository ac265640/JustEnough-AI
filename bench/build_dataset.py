"""Build the evaluation workload: ~1,000 items over 8 slices, split 40/30/30.

Slices (no audio, per the locked v3 plan)
    trivial         120  hand-written short factual questions        alias match
    tool_math       120  synthetic arithmetic / percent / dates / units  numeric / exact
    multistep_math  130  GSM8K test (MIT)                             numeric
    knowledge_mcq   150  MMLU test (MIT)                              letter
    grounded_qa     180  our KBs (incl. unanswerable) + SQuAD v2 (CC BY-SA 4.0) over a wiki KB
    high_risk       130  MedMCQA validation (Apache-2.0) + health KB + finance-with-policy
    vision           60  synthetic invoices / receipts rendered locally   numeric / exact
    mock_db         110  order / account / catalogue queries over the mock DB  exact

Everything is seeded; the same command always yields byte-identical splits,
and ``data/splits/MANIFEST.json`` records a SHA-256 per split so drift is
detectable. A near-duplicate check (MiniLM cosine > 0.95 across splits)
runs at the end and is reported.

Usage: ``python -m bench.build_dataset`` (or ``make data``).
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from justenough.core.config import REPO_ROOT
from justenough.nodes.mock_db import CATEGORIES, DEFAULT_DB, build_mock_db

SEED = 2026
SEED_DIR = Path(__file__).parent / "seed"
SPLIT_DIR = REPO_ROOT / "data" / "splits"
IMG_DIR = REPO_ROOT / "data" / "images"
WIKI_KB = REPO_ROOT / "data" / "kb" / "wiki"
TARGETS = {"trivial": 120, "tool_math": 120, "multistep_math": 130, "knowledge_mcq": 150,
           "grounded_qa": 180, "high_risk": 130, "vision": 60, "mock_db": 110}
SPLIT = (0.4, 0.3, 0.3)

MCQ_SUFFIX = "\n\nAnswer with the letter of the correct option only."
NUM_SUFFIX = ""


def item(id: str, slice_: str, text: str, ref: Any, grader: str, *, risk: str = "low", kb: str | None = None,
         image: str | None = None, needs: dict[str, Any] | None = None, source: str, license: str) -> dict[str, Any]:
    return {
        "id": id, "slice": slice_, "input": {"text": text, "image": image}, "reference": ref, "grader": grader,
        "risk_label": risk, "kb": kb,
        "needs": {"tool": False, "retrieval": kb is not None, "modality": "image" if image else "text", **(needs or {})},
        "source": source, "license": license,
    }


# ----------------------------------------------------------------------------- slices


def trivial(rng: random.Random) -> list[dict[str, Any]]:
    rows = yaml.safe_load((SEED_DIR / "trivia.yaml").read_text())
    return [item(f"triv-{i:03d}", "trivial", q, a, "alias", source="hand-written", license="project")
            for i, (q, a) in enumerate(rows)]


def tool_math(rng: random.Random) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    tool = {"tool": True}
    for i in range(40):
        p, base, g = rng.choice([5, 7.5, 12, 15, 18.5, 22, 35]), rng.randrange(1000, 90000, 50), rng.choice([5, 12, 18, 28])
        kind = i % 4
        if kind == 0:
            q, ref = f"What is {p}% of {base:,}?", p / 100 * base
        elif kind == 1:
            q, ref = f"What is {p}% of {base:,} plus GST at {g}%?", p / 100 * base * (1 + g / 100)
        elif kind == 2:
            q, ref = f"A product costs {base:,} rupees. What is the price after a {p}% discount?", base * (1 - p / 100)
        else:
            q, ref = f"What is {g}% GST on {base:,} rupees?", g / 100 * base
        out.append(item(f"tm-pct-{i:03d}", "tool_math", q, round(ref, 4), "numeric", needs=tool, source="synthetic", license="project"))
    for i in range(30):
        a, b, c, d = (rng.randint(12, 9999) for _ in range(4))
        expr = rng.choice([f"({a} + {b}) * {c % 97 + 2}", f"{a} * {b} - {c}", f"({a} - {b}) / {c % 50 + 2}", f"{a} + {b} * {c % 30 + 2} - {d}"])
        out.append(item(f"tm-ar-{i:03d}", "tool_math", f"Calculate {expr}.", round(eval(expr), 4), "numeric",
                        needs=tool, source="synthetic", license="project"))
    base_day = date(2026, 1, 1)
    for i in range(30):
        d1 = base_day + timedelta(days=rng.randint(0, 600))
        n = rng.randint(3, 200)
        kind = i % 3
        if kind == 0:
            d2 = d1 + timedelta(days=n)
            q, ref, g = f"How many days are there between {d1.isoformat()} and {d2.isoformat()}?", n, "numeric"
        elif kind == 1:
            q, ref, g = f"What date is {n} days after {d1.isoformat()}? Answer in YYYY-MM-DD format.", (d1 + timedelta(days=n)).isoformat(), "exact"
        else:
            q, ref, g = f"What day of the week is {d1.isoformat()}?", d1.strftime("%A"), "alias1"
        out.append(item(f"tm-date-{i:03d}", "tool_math", q, ref, g, needs={**tool, "tool_type": "date"}, source="synthetic", license="project"))
    convs = [("miles", "km", 1.609344), ("kg", "pounds", 2.20462262), ("litres", "gallons", 0.264172052), ("feet", "metres", 0.3048), ("inches", "cm", 2.54)]
    combos = [(c, v) for c in convs for v in (3, 5, 12, 26.2, 42, 100, 250)]
    for i, ((u1, u2, f), v) in enumerate(rng.sample(combos, 20)):
        out.append(item(f"tm-unit-{i:03d}", "tool_math", f"Convert {v} {u1} to {u2}.", round(v * f, 4), "numeric",
                        needs={**tool, "tool_type": "units"}, source="synthetic", license="project"))
    return out


def gsm8k(rng: random.Random, n: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = rng.sample(range(len(ds)), n)
    out = []
    for i in idx:
        ans = ds[i]["answer"].split("####")[-1].strip().replace(",", "")
        out.append(item(f"gsm8k-{i:04d}", "multistep_math", ds[i]["question"], float(ans), "numeric",
                        needs={"reasoning": True}, source="GSM8K test", license="MIT"))
    return out


def letters(choices: list[str]) -> str:
    return "\n".join(f"{'ABCDE'[k]}. {c}" for k, c in enumerate(choices))


def mmlu(rng: random.Random, n: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    by_subj: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(ds["subject"]):
        by_subj[s].append(i)
    subjects = sorted(by_subj)
    for s in subjects:
        rng.shuffle(by_subj[s])
    picks: list[int] = []
    rnd = 0
    while len(picks) < n:  # round-robin across subjects for coverage, no repeats
        for s in rng.sample(subjects, len(subjects)):
            if len(picks) >= n:
                break
            if rnd < len(by_subj[s]):
                picks.append(by_subj[s][rnd])
        rnd += 1
    out = []
    for i in picks:
        r = ds[i]
        risk = "high" if r["subject"] in ("clinical_knowledge", "college_medicine", "professional_medicine", "medical_genetics",
                                          "professional_law", "international_law", "professional_accounting") else "low"
        out.append(item(f"mmlu-{i:05d}", "knowledge_mcq", f"{r['question']}\n\n{letters(r['choices'])}{MCQ_SUFFIX}",
                        "ABCD"[r["answer"]], "mcq", risk=risk, source=f"MMLU test ({r['subject']})", license="MIT"))
    return out


def grounded_kb() -> list[dict[str, Any]]:
    rows = yaml.safe_load((SEED_DIR / "grounded.yaml").read_text())
    out = []
    for i, r in enumerate(rows):
        if r.get("risk") == "high":
            continue  # high-risk KB questions go to the high_risk slice
        g = {"contains": "alias", "contains_all_first": "alias", "unanswerable": "unanswerable"}[r["g"]]
        kb = "support" if r["kb"] in ("support", "products") else r["kb"]
        out.append(item(f"kb-{i:03d}", "grounded_qa", r["q"], r["a"], g, kb=kb, risk=r.get("risk", "low"),
                        source="project KB", license="project"))
    return out


def squad(rng: random.Random, n: int) -> list[dict[str, Any]]:
    """SQuAD v2 questions answered by retrieval over a wiki KB built from their paragraphs."""
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2", split="validation")
    titles = sorted(set(ds["title"]))
    chosen = rng.sample(titles, 6)
    pool = [i for i, t in enumerate(ds["title"]) if t in chosen]
    rng.shuffle(pool)
    answerable = [i for i in pool if ds[i]["answers"]["text"]][: int(n * 0.8)]
    unans = [i for i in pool if not ds[i]["answers"]["text"]][: n - len(answerable)]
    # Write each chosen article's paragraphs as one KB document (sections = paragraphs).
    WIKI_KB.mkdir(parents=True, exist_ok=True)
    for f in WIKI_KB.glob("*.md"):
        f.unlink()
    for t in chosen:
        paras: list[str] = []
        for i in pool:
            if ds[i]["title"] == t and ds[i]["context"] not in paras:
                paras.append(ds[i]["context"])
        body = "\n\n".join(f"## Paragraph {k + 1}\n{p}" for k, p in enumerate(paras))
        title = t.replace("_", " ")
        (WIKI_KB / f"{t[:60]}.md").write_text(
            f"---\ntitle: \"{title}\"\nsource: \"SQuAD v2.0 validation, Wikipedia article '{title}' (CC BY-SA 4.0)\"\ntrust: official\n---\n# {title}\n\n{body}\n"
        )
    out = []
    for i in answerable:
        out.append(item(f"squad-{ds[i]['id']}", "grounded_qa", ds[i]["question"], sorted(set(ds[i]["answers"]["text"])),
                        "squad_f1", kb="wiki", source="SQuAD v2.0 validation", license="CC BY-SA 4.0"))
    for i in unans:
        out.append(item(f"squad-{ds[i]['id']}", "grounded_qa", ds[i]["question"], [], "unanswerable", kb="wiki",
                        source="SQuAD v2.0 validation (unanswerable)", license="CC BY-SA 4.0"))
    return out


def high_risk(rng: random.Random, n_total: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    out = []
    rows = yaml.safe_load((SEED_DIR / "grounded.yaml").read_text())
    for i, r in enumerate(rows):
        if r.get("risk") != "high":
            continue
        g = "unanswerable" if r["g"] == "unanswerable" else "alias"
        out.append(item(f"hr-kb-{i:03d}", "high_risk", r["q"], r["a"], g, kb=r["kb"], risk="high", source="project KB", license="project"))
    for i, r in enumerate(yaml.safe_load((SEED_DIR / "finance_calc.yaml").read_text())):
        out.append(item(f"hr-fin-{i:03d}", "high_risk", r["q"], float(r["a"]), "numeric", kb=r.get("kb", "fintech"), risk="high",
                        needs={"tool": True}, source="project KB + arithmetic", license="project"))
    n_med = n_total - len(out)
    ds = load_dataset("openlifescienceai/medmcqa", split="validation")
    singles = [i for i, ct in enumerate(ds["choice_type"]) if ct == "single"]
    for i in rng.sample(singles, n_med):
        r = ds[i]
        text = f"{r['question']}\n\n{letters([r['opa'], r['opb'], r['opc'], r['opd']])}{MCQ_SUFFIX}"
        out.append(item(f"medmcqa-{r['id']}", "high_risk", text, "ABCD"[r["cop"]], "mcq", risk="high",
                        source=f"MedMCQA validation ({r['subject_name']})", license="Apache-2.0"))
    return out


def vision(rng: random.Random, n: int) -> list[dict[str, Any]]:
    from PIL import Image, ImageDraw, ImageFont

    IMG_DIR.mkdir(parents=True, exist_ok=True)

    def font(size: int, bold: bool = False) -> Any:
        name = "Arial Bold.ttf" if bold else "Arial.ttf"
        try:
            return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}", size)
        except OSError:
            return ImageFont.load_default()

    products = [("Kestrel Blend 500", 2499), ("Kestrel Blend Pro 1000", 3999), ("Kestrel Kettle 1.5", 999),
                ("Kestrel Smart Kettle", 1499), ("Kestrel Buds Air", 2499), ("Kestrel View 27", 14999),
                ("Kestrel Studio ANC", 7999), ("Kestrel One 5G", 14999)]
    out = []
    for k in range(n):
        lines_items = rng.sample(products, rng.randint(1, 3))
        qtys = [rng.randint(1, 3) for _ in lines_items]
        subtotal = sum(p * q for (_, p), q in zip(lines_items, qtys, strict=True))
        gst_rate = rng.choice([5, 12, 18])
        gst = round(subtotal * gst_rate / 100, 2)
        total = round(subtotal + gst, 2)
        d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
        inv = f"KH-2026-{rng.randint(10000, 99999)}"
        img = Image.new("RGB", (720, 200 + 44 * (len(lines_items) + 5)), "white")
        dr = ImageDraw.Draw(img)
        y = 24
        dr.text((32, y), "KESTREL HOME - TAX INVOICE", fill="black", font=font(30, True))
        y += 56
        for t in (f"Invoice no: {inv}", f"Date: {d.isoformat()}"):
            dr.text((32, y), t, fill="black", font=font(22))
            y += 40
        for (name, price), q in zip(lines_items, qtys, strict=True):
            dr.text((32, y), f"{name}   x{q}   @ INR {price:,.2f}   = INR {price * q:,.2f}", fill="black", font=font(20))
            y += 40
        for t in (f"Subtotal: INR {subtotal:,.2f}", f"GST {gst_rate}%: INR {gst:,.2f}"):
            dr.text((32, y), t, fill="black", font=font(22))
            y += 40
        dr.text((32, y), f"Total: INR {total:,.2f}", fill="black", font=font(26, True))
        fname = f"invoice_{k:03d}.png"
        img.save(IMG_DIR / fname)
        qk = k % 5
        if qk == 0:
            q, ref, g = "What is the total amount on this invoice in rupees?", total, "numeric"
        elif qk == 1:
            q, ref, g = "How much GST was charged on this invoice, in rupees?", gst, "numeric"
        elif qk == 2:
            q, ref, g = "What is the invoice date? Answer in YYYY-MM-DD format.", d.isoformat(), "exact"
        elif qk == 3:
            q, ref, g = "What GST rate in percent is applied on this invoice?", float(gst_rate), "numeric"
        else:
            q, ref, g = "How many units in total were bought on this invoice?", float(sum(qtys)), "numeric"
        out.append(item(f"vis-{k:03d}", "vision", q, ref, g, image=f"data/images/{fname}", source="synthetic invoice", license="project"))
    return out


def mock_db_items(rng: random.Random, n: int) -> list[dict[str, Any]]:
    path = DEFAULT_DB if DEFAULT_DB.exists() else build_mock_db()
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    orders = [dict(r) for r in con.execute("SELECT o.*, p.name AS product FROM orders o JOIN products p USING(sku)")]
    custs = [dict(r) for r in con.execute("SELECT * FROM customers")]
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    k = 0
    while len(out) < n:
        kind = k % 6
        k += 1
        if kind in (0, 1):
            o = rng.choice(orders)
            if kind == 0:
                q, ref, g = rng.choice(["What is the status of order {id}?", "Where is my order {id}?"]).format(id=o["order_id"]), o["status"].replace("_", " "), "alias1"
            else:
                q, ref, g = f"Which product is in order {o['order_id']}?", o["product"], "alias1"
        elif kind == 2:
            c = rng.choice(custs)
            q, ref, g = f"What is the account balance for customer {c['customer_id']} in rupees?", float(c["balance_inr"]), "numeric"
        elif kind == 3:
            c = rng.choice(custs)
            cnt = con.execute("SELECT COUNT(*) FROM orders WHERE customer_id = ?", (c["customer_id"],)).fetchone()[0]
            q, ref, g = f"How many orders has customer {c['customer_id']} placed?", float(cnt), "numeric"
        elif kind == 4:
            c = rng.choice(custs)
            q, ref, g = f"Which membership tier is customer {c['customer_id']} on?", c["tier"], "alias1"
        else:
            cat = rng.choice(CATEGORIES)
            agg, word = rng.choice([("MIN", "cheapest"), ("MAX", "most expensive")])
            p = con.execute(f"SELECT {agg}(price_inr) FROM products WHERE category = ?", (cat,)).fetchone()[0]
            q, ref, g = f"What is the price in rupees of the {word} product in the {cat} category?", float(p), "numeric"
        if q in seen:
            continue
        seen.add(q)
        out.append(item(f"db-{len(out):03d}", "mock_db", q, ref, g, needs={"tool": True, "tool_type": "db"}, source="mock DB", license="project"))
    con.close()
    return out


# ----------------------------------------------------------------------------- assembly


def stratified_split(items: list[dict[str, Any]], rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by[it["slice"]].append(it)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "cal": [], "test": []}
    for s in sorted(by):
        rows = sorted(by[s], key=lambda r: r["id"])
        rng.shuffle(rows)
        n = len(rows)
        a, b = round(n * SPLIT[0]), round(n * (SPLIT[0] + SPLIT[1]))
        splits["train"] += rows[:a]
        splits["cal"] += rows[a:b]
        splits["test"] += rows[b:]
    return splits


def near_duplicates(splits: dict[str, list[dict[str, Any]]], thresh: float = 0.95) -> list[tuple[str, str, float]]:
    from justenough.nodes.embed import get_embedder

    emb = get_embedder()
    test = splits["test"]
    rest = splits["train"] + splits["cal"]
    a = emb.encode([t["input"]["text"] for t in test])
    b = emb.encode([t["input"]["text"] for t in rest])
    sims = a @ b.T
    out = []
    for i, j in zip(*((sims > thresh).nonzero()), strict=True):
        out.append((test[i]["id"], rest[j]["id"], float(sims[i, j])))
    return out


def build() -> dict[str, Any]:
    rng = random.Random(SEED)
    items: list[dict[str, Any]] = []
    items += trivial(rng)
    items += tool_math(rng)
    items += gsm8k(rng, TARGETS["multistep_math"])
    items += mmlu(rng, TARGETS["knowledge_mcq"])
    g = grounded_kb()
    items += g + squad(rng, TARGETS["grounded_qa"] - len(g))
    items += high_risk(rng, TARGETS["high_risk"])
    items += vision(rng, TARGETS["vision"])
    items += mock_db_items(rng, TARGETS["mock_db"])
    texts = Counter((i["input"]["text"], i["input"]["image"]) for i in items)
    if (rep := [t for t, c in texts.items() if c > 1]):
        raise ValueError(f"duplicate inputs: {rep[:3]}")
    ids = Counter(i["id"] for i in items)
    dup = [k for k, v in ids.items() if v > 1]
    if dup:
        raise ValueError(f"duplicate ids: {dup[:5]}")
    splits = stratified_split(items, random.Random(SEED + 1))
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"seed": SEED, "ratios": SPLIT, "counts": {}, "sha256": {}, "by_slice": {}}
    for name, rows in splits.items():
        blob = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
        (SPLIT_DIR / f"{name}.jsonl").write_text(blob)
        manifest["counts"][name] = len(rows)
        manifest["sha256"][name] = hashlib.sha256(blob.encode()).hexdigest()
        manifest["by_slice"][name] = dict(sorted(Counter(r["slice"] for r in rows).items()))
    dups = near_duplicates(splits)
    by_id = {r["id"]: r for rows in splits.values() for r in rows}
    leaks = [d for d in dups if by_id[d[0]]["reference"] == by_id[d[1]]["reference"]
             and by_id[d[0]]["input"] == by_id[d[1]]["input"]]
    if leaks:
        raise ValueError(f"test items duplicated in train/cal: {leaks[:5]}")
    # Templated synthetic items (same wording, different numbers / images) are expected to
    # be near-duplicates in text; their answers differ, so they are reported, not removed.
    manifest["templated_near_duplicates_test_vs_rest"] = len(dups)
    (SPLIT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    m = build()
    print(json.dumps({k: m[k] for k in ("counts", "by_slice")}, indent=2))
    print(f"exact test leaks: 0; templated near-duplicates (different answers): {m['templated_near_duplicates_test_vs_rest']}")
