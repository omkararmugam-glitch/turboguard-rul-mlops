"""Simulated live traffic. C-MAPSS has no timestamps, so each engine is replayed cycle by cycle: at every cycle
the API gets the engine's recent history, and the request plus answer are stored. When an engine reaches its last
cycle it has failed, so its true RUL at every earlier cycle becomes known.

    python -m rul.replay --subset FD001 --batch fd001-reference --holdout-only
    python -m rul.replay --subset FD002 --batch fd002-live
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd

from rul import store
from rul.config import ROOT, load_config
from rul.data import SENSORS, SETTINGS, load_split
from rul.features import is_holdout

INPUTS = ["cycle", *SETTINGS, *SENSORS]


def replay_engine(client: httpx.Client, url: str, eng: pd.DataFrame, batch: str, history: int) -> pd.DataFrame:
    rows = []
    unit = eng["unit"].iloc[0]
    for i in range(len(eng)):
        window = eng.iloc[max(0, i - history + 1): i + 1]
        r = client.post(f"{url}/predict", json={"unit": unit, "cycles": window[INPUTS].to_dict("records")})
        r.raise_for_status()
        out = r.json()
        rows.append({"batch": batch, "unit": unit, "ts": time.time(), **eng.iloc[i][INPUTS].to_dict(),
                     "rul": out["rul"], "risk_level": out["risk_level"], "model_version": out["model_version"]})
    preds = pd.DataFrame(rows)
    store.append("predictions", preds)
    # The engine has now failed: its last cycle is known, so its earlier predictions can be scored.
    store.append("failures", pd.DataFrame([{"batch": batch, "unit": unit, "last_cycle": int(eng["cycle"].max())}]))
    return preds


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subset", required=True)
    ap.add_argument("--batch", required=True, help="name for this replay in the store")
    ap.add_argument("--holdout-only", action="store_true", help="only engines held out from training")
    ap.add_argument("--limit", type=int, help="replay at most this many engines")
    ap.add_argument("--workers", type=int, default=8, help="engines replayed in parallel")
    ap.add_argument("--url", default="http://localhost:8000")
    a = ap.parse_args(argv)

    df = load_split(ROOT / cfg["data"]["raw_dir"], a.subset, "train")  # train files run every engine to failure
    units = list(df["unit"].unique())
    if a.holdout_only:
        units = [u for u in units if is_holdout(u, cfg["split"]["val_fraction"], cfg["split"]["seed"])]
    units = units[: a.limit]
    done = set(store.read("failures", a.batch).get("unit", []))
    units = [u for u in units if u not in done]  # rerunning a batch resumes it
    print(f"replaying {len(units)} {a.subset} engines into batch '{a.batch}' ({len(done)} already done)")
    start, n = time.time(), 0
    with httpx.Client(timeout=30) as client, ThreadPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(replay_engine, client, a.url, df[df.unit == u], a.batch,
                            cfg["monitoring"]["history_cycles"]) for u in units]
        for j in jobs:
            n += len(j.result())
    secs = time.time() - start
    print(f"sent {n} requests in {secs:.0f}s ({n / max(secs, 1e-9):.0f} req/s)")


if __name__ == "__main__":
    main()
