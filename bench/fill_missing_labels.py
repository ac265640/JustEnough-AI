"""Label only the (item, template) pairs that Groq left as provider_error.

Run with the L role pointed at Gemma 4 31B::

    JE_TEST_SUBSET=150 JE_CONFIG=configs/labelling_L_gemma.yaml python -m bench.fill_missing_labels

Writes ``data/oracle/oracle_test_T7-T8_gemma.parquet`` (merged over the Groq table by
``load_oracle``, later file wins) and ``data/oracle/labeller_test_gemma.json``, the list of rows
Gemma labelled, for the disclosure.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from bench.harness import Harness, load_split, write_rows
from bench.run_oracle import OUT, _Progress
from justenough.core.logging import configure_logging
from justenough.runtime import Runtime


async def main(concurrency: int) -> None:
    groq = pd.read_parquet(OUT / "oracle_test_T7-T8.parquet")
    miss = set(map(tuple, groq[groq.status == "provider_error"][["item_id", "template"]].values))
    items = {it["id"]: it for it in load_split("test")}
    jobs = [(items[i], t) for i, t in sorted(miss) if i in items]
    print(f"{len(miss)} missing, {len(jobs)} in the evaluated test items", flush=True)
    rt = Runtime.from_settings()
    configure_logging("ERROR", json=False)
    await rt.start()
    h = Harness(rt, labelling=True, concurrency=concurrency)
    p = _Progress("test", len(jobs), h)
    rows = await asyncio.gather(*(p.track(h.run_template(it, "test", t)) for it, t in jobs))
    write_rows(list(rows), OUT / "oracle_test_T7-T8_gemma.parquet")
    listing = [{"item_id": r.item_id, "template": r.template, "labeller": "gemini/gemma-4-31b-it", "status": r.status} for r in rows]
    Path(OUT / "labeller_test_gemma.json").write_text(json.dumps(listing, indent=1))
    print("statuses", dict(Counter(r.status for r in rows)), flush=True)
    await rt.close()


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
