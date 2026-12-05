"""Label only the (item, template) pairs that Groq left as provider_error, with the L role
pointed at Gemma 4 31B (JE_CONFIG=configs/labelling_L_gemma.yaml). Writes a separate parquet so
load_oracle merges it over the Groq table, and a list of which rows Gemma labelled."""
import asyncio, json, sys
from collections import Counter
import pandas as pd

from bench.harness import Harness, load_split, write_rows
from bench.run_oracle import OUT, _Progress
from justenough.core.logging import configure_logging
from justenough.runtime import Runtime

async def main():
    groq = pd.read_parquet("data/oracle/oracle_test_T7-T8.parquet")
    miss = set(map(tuple, groq[groq.status == "provider_error"][["item_id", "template"]].values))
    items = {it["id"]: it for it in load_split("test")}
    jobs = [(items[i], t) for i, t in sorted(miss) if i in items]
    print(f"{len(miss)} missing, {len(jobs)} in the evaluated test items", flush=True)
    rt = Runtime.from_settings(); configure_logging("ERROR", json=False); await rt.start()
    h = Harness(rt, labelling=True, concurrency=int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    p = _Progress("test", len(jobs), h)
    rows = await asyncio.gather(*(p.track(h.run_template(it, "test", t)) for it, t in jobs))
    write_rows(list(rows), OUT / "oracle_test_T7-T8_gemma.parquet")
    json.dump([{"item_id": r.item_id, "template": r.template, "labeller": "gemini/gemma-4-31b-it", "status": r.status} for r in rows],
              open("data/oracle/labeller_test_gemma.json", "w"), indent=1)
    print("statuses", dict(Counter(r.status for r in rows)), flush=True)
    await rt.close()
asyncio.run(main())
