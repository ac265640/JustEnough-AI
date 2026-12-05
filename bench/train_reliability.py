"""Fit the reliability engine on train-split oracle rows; evaluate on cal.

The estimator prior is one of the fused signals. For train rows it must not
come from an estimator that saw the row's own label, so train priors are
**cross-fitted**: five estimators, each trained on four fifths of train,
predict the held-out fifth. Cal rows use the estimator trained on all of
train (``artifacts/estimator.pkl``), exactly as production does.

Reports AUC, Brier and ECE on cal for: the calibrated fusion, the fusion
before isotonic calibration, the estimator prior alone, and the best single
raw signal; plus the reliability-diagram bins and the fused weights.

Outputs ``artifacts/reliability.pkl``, ``runs/reliability_report.{md,json}``.
Usage: ``python -m bench.train_reliability``
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from bench.harness import RUNS, load_split
from bench.train_estimator import ARTIFACT as EST_ARTIFACT
from bench.train_estimator import TEMPLATES, labels_of, load_oracle, view_of
from justenough.core.config import REPO_ROOT
from justenough.estimator.model import NeedEstimator
from justenough.nodes.embed import get_embedder
from justenough.reliability.fusion import FusionModel, brier, ece, reliability_curve, signal_vector

ARTIFACT = REPO_ROOT / "artifacts" / "reliability.pkl"


def crossfit_priors(train: list[dict[str, Any]], vecs: np.ndarray, labels: dict[str, dict[str, float]],
                    templates: list[str]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for tr, va in KFold(5, shuffle=True, random_state=2026).split(train):
        ids = [train[i]["id"] for i in tr]
        est = NeedEstimator.fit(ids, [view_of(train[i]) for i in tr], vecs[tr], {k: labels[k] for k in ids if k in labels},
                                templates)
        for i in va:
            p = est.estimate(view_of(train[i]), vecs[i], explain=False).p_success
            for t, v in p.items():
                out[(train[i]["id"], t)] = v
    return out


def design(df: pd.DataFrame, priors: dict[tuple[str, str], float]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs, ys, tpl = [], [], []
    for r in df.itertuples():
        sig = json.loads(r.signals) if isinstance(r.signals, str) else dict(r.signals)
        xs.append(signal_vector(sig, r.template, priors.get((r.item_id, r.template), 0.5)))
        ys.append(float(r.success))
        tpl.append(r.template)
    return np.stack(xs), np.array(ys), tpl


def score(name: str, p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    return {"scorer": name, "auc": float(roc_auc_score(y, p)), "brier": brier(p, y), "ece": ece(p, y)}


def main() -> None:
    train, cal = load_split("train"), load_split("cal")
    dtr, dcal = load_oracle("train"), load_oracle("cal")
    dtr, dcal = dtr[dtr["status"] != "infeasible"], dcal[dcal["status"] != "infeasible"]
    lab_tr = labels_of(dtr)
    templates = [t for t in TEMPLATES if t in set(dtr["template"])]
    emb = get_embedder()
    vtr = emb.encode([it["input"]["text"] for it in train])
    vcal = emb.encode([it["input"]["text"] for it in cal])

    pri_tr = crossfit_priors(train, vtr, lab_tr, templates)
    est = NeedEstimator.load(EST_ARTIFACT)
    pri_cal: dict[tuple[str, str], float] = {}
    for i, it in enumerate(cal):
        for t, v in est.estimate(view_of(it), vcal[i], explain=False).p_success.items():
            pri_cal[(it["id"], t)] = v

    xtr, ytr, _ = design(dtr, pri_tr)
    xcal, ycal, tcal = design(dcal, pri_cal)
    model = FusionModel.fit(xtr, ytr)
    model.save(ARTIFACT)

    p_cal = model.predict(xcal)
    rows = [score("Fusion + isotonic (ours)", p_cal, ycal), score("Fusion, uncalibrated", model.raw(xcal), ycal),
            score("Estimator prior alone", xcal[:, 0], ycal)]
    names = ["prob_mean", "verifier_score", "claim_support_ratio", "top1_score"]
    from justenough.reliability.fusion import feature_names

    fn = feature_names()
    for n in names:
        j, h = fn.index(n), fn.index(f"has_{n}")
        m = xcal[:, h] == 1.0
        if m.sum() >= 30 and 0 < ycal[m].sum() < m.sum():
            r = score(f"Raw {n} alone (where present)", xcal[m, j], ycal[m])
            r["n"] = int(m.sum())
            rows.append(r)
    per_tpl = []
    for t in sorted(set(tcal)):
        m = np.array([x == t for x in tcal])
        if 0 < ycal[m].sum() < m.sum():
            per_tpl.append({"template": t, "n": int(m.sum()), "base_rate": float(ycal[m].mean()),
                            "auc": float(roc_auc_score(ycal[m], p_cal[m])), "ece": ece(p_cal[m], ycal[m])})

    md = [f"Train rows: {len(ytr)}; cal rows: {len(ycal)} (base rate {ycal.mean():.2f}).", "",
          "| Scorer | AUC | Brier | ECE |", "|---|---:|---:|---:|"]
    md += [f"| {r['scorer']}{' (n=' + str(r['n']) + ')' if 'n' in r else ''} | {r['auc']:.3f} | {r['brier']:.3f} | {r['ece']:.3f} |"
           for r in rows]
    md += ["", "| Template | n | Base rate | AUC | ECE |", "|---|---:|---:|---:|---:|"]
    md += [f"| {r['template']} | {r['n']} | {r['base_rate']:.2f} | {r['auc']:.3f} | {r['ece']:.3f} |" for r in per_tpl]
    md += ["", "Largest fused weights (standardised): " + ", ".join(f"{n} {w:+.2f}" for n, w in model.weights()[:8])]
    RUNS.mkdir(exist_ok=True)
    (RUNS / "reliability_report.md").write_text("\n".join(md) + "\n")
    (RUNS / "reliability_report.json").write_text(json.dumps(
        {"scorers": rows, "per_template": per_tpl, "curve": reliability_curve(p_cal, ycal), "weights": model.weights()}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
