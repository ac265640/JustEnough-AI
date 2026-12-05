"""Latency and cost priors for the cloud model nodes, from the oracle tables.

``python -m justenough.cli.priors`` times a node on a few fixed prompts. On
free tiers that measurement is dominated by queueing behind rate-limit
pacing and by retried 503s, so for the cloud LLM nodes the priors are taken
instead from the benchmark's own single-node templates (T3 = medium model
alone, T7 = strong model alone) on the train and cal splits. Latency here is
the service time of the successful call as recorded by the provider
adapter, which is what a request sees when the endpoint is not throttled.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import yaml

from bench.train_estimator import load_oracle
from justenough.nodes.catalogue import CATALOGUE_FILE

NODES = {"llm_M": "T3", "llm_L": "T7"}


def main() -> None:
    import pandas as pd

    df = pd.concat([load_oracle("train"), load_oracle("cal")])
    doc = yaml.safe_load(CATALOGUE_FILE.read_text())
    for node, tpl in NODES.items():
        g = df[(df["template"] == tpl) & (df["status"] == "ok") & (df["slice"] != "vision")]
        lat, cost = g["latency_ms"].to_numpy(), g["cost_usd"].to_numpy()
        doc["nodes"][node] = {
            "p50_ms": round(float(np.percentile(lat, 50)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1),
            "mean_cost_usd": round(float(cost.mean()), 8), "mean_shadow_cost_usd": 0.0, "runs": len(g), "failures": 0,
            "source": f"oracle {tpl} rows, train + cal",
        }
        print(f"{node}: p50 {doc['nodes'][node]['p50_ms']} ms, p95 {doc['nodes'][node]['p95_ms']} ms, "
              f"mean cost ${doc['nodes'][node]['mean_cost_usd']:.6f} over {len(g)} runs")
    doc["measured_on"] = dt.date.today().isoformat()
    doc["method"] = ("local and tool nodes: python -m justenough.cli.priors (first run discarded); "
                     "cloud LLM nodes: python -m bench.priors_from_oracle")
    CATALOGUE_FILE.write_text(yaml.safe_dump(doc, sort_keys=False))


if __name__ == "__main__":
    main()
