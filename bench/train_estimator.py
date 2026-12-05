"""Train the need estimator on train-split oracle labels; evaluate on cal.

Reports per template: number of cal labels, base success rate, AUC of the
calibrated head, AUC of the kNN rate alone (ablation), Brier score and
expected calibration error. Also reports estimator latency (p50 / p95, with
and without the shared MiniLM embedding).

Outputs
* ``artifacts/estimator.pkl``           the fitted estimator
* ``runs/estimator_report.md`` / .json  the evaluation tables

Usage: ``python -m bench.train_estimator``
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from bench.harness import RUNS, load_split
from justenough.core.config import REPO_ROOT
from justenough.estimator.features import RequestView
from justenough.estimator.model import NeedEstimator
from justenough.nodes.embed import get_embedder

ORACLE = REPO_ROOT / "data" / "oracle"
ARTIFACT = REPO_ROOT / "artifacts" / "estimator.pkl"
TEMPLATES = ["T1", "T1d", "T1db", "T2", "T3", "T4", "T5", "T7", "T8", "T11"]


def load_oracle(split: str) -> pd.DataFrame:
    """All oracle parquet files for a split; provider errors are not labels. Later files win on duplicates."""
    files = sorted(ORACLE.glob(f"oracle_{split}*.parquet"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"no oracle tables for {split} in {ORACLE}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[~df["status"].isin(["provider_error", "not_labelled"])]
    return df.drop_duplicates(["item_id", "template"], keep="last")


def labels_of(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in df.itertuples():
        out.setdefault(r.item_id, {})[r.template] = float(r.success)
    return out


def view_of(item: dict[str, Any]) -> RequestView:
    return RequestView(item["input"]["text"], bool(item["input"].get("image")), item.get("kb"))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def auc(p: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def main() -> None:
    train, cal = load_split("train"), load_split("cal")
    lab_tr, lab_cal = labels_of(load_oracle("train")), labels_of(load_oracle("cal"))
    templates = [t for t in TEMPLATES if any(t in v for v in lab_tr.values())]
    emb = get_embedder()
    vtr = emb.encode([it["input"]["text"] for it in train])
    vcal = emb.encode([it["input"]["text"] for it in cal])

    est = NeedEstimator.fit([it["id"] for it in train], [view_of(it) for it in train], vtr, lab_tr, templates)
    est.save(ARTIFACT)

    preds = [est.estimate(view_of(it), vcal[i], explain=False) for i, it in enumerate(cal)]
    knn = [est.memory.query(vcal[i], n_explain=0) for i in range(len(cal))]
    rows = []
    for t in templates:
        ix = [i for i, it in enumerate(cal) if t in lab_cal.get(it["id"], {})]
        if not ix:
            continue
        y = np.array([lab_cal[cal[i]["id"]][t] for i in ix])
        p = np.array([preds[i].p_success[t] for i in ix])
        pk = np.array([knn[i].rate[t] for i in ix])
        rows.append({"template": t, "n_cal": len(ix), "base_rate": float(y.mean()), "auc": auc(p, y), "auc_knn_only": auc(pk, y),
                     "brier": float(np.mean((p - y) ** 2)), "ece": ece(p, y), "learned_head": est.heads[t].learned})

    # Latency: estimator alone (embedding given) and end to end with a fresh embedding.
    sample = cal[:200]
    t_est, t_full = [], []
    for i, it in enumerate(sample):
        t0 = time.perf_counter()
        est.estimate(view_of(it), vcal[i])
        t_est.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        est.estimate(view_of(it), emb.encode(it["input"]["text"]))
        t_full.append((time.perf_counter() - t0) * 1000)
    lat = {"estimator_p50_ms": float(np.percentile(t_est, 50)), "estimator_p95_ms": float(np.percentile(t_est, 95)),
           "with_embedding_p50_ms": float(np.percentile(t_full, 50)), "with_embedding_p95_ms": float(np.percentile(t_full, 95))}

    df = pd.DataFrame(rows)
    md = ["| Template | n (cal) | Base rate | AUC | AUC kNN only | Brier | ECE | Head |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['template']} | {r['n_cal']} | {r['base_rate']:.2f} | {r['auc']:.3f} | {r['auc_knn_only']:.3f} | "
                  f"{r['brier']:.3f} | {r['ece']:.3f} | {'LightGBM + isotonic' if r['learned_head'] else 'kNN rate'} |")
    md += ["", f"Weighted mean AUC: {np.average(df['auc'].fillna(0.5), weights=df['n_cal']):.3f}", "",
           "| Latency | p50 (ms) | p95 (ms) |", "|---|---:|---:|",
           f"| Estimator (embedding given) | {lat['estimator_p50_ms']:.2f} | {lat['estimator_p95_ms']:.2f} |",
           f"| Estimator + MiniLM embedding | {lat['with_embedding_p50_ms']:.2f} | {lat['with_embedding_p95_ms']:.2f} |"]
    RUNS.mkdir(exist_ok=True)
    (RUNS / "estimator_report.md").write_text("\n".join(md) + "\n")
    (RUNS / "estimator_report.json").write_text(json.dumps({"templates": rows, "latency": lat}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
