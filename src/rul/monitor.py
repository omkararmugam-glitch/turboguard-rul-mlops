"""Drift and live-accuracy report for one replay batch against a reference batch.

    python -m rul.monitor --reference fd001-reference --current fd002-live
"""
import argparse
import json

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from rul import store
from rul.config import ROOT, load_config
from rul.data import SENSORS, SETTINGS
from rul.metrics import evaluate

MONITORED = [*SETTINGS, *SENSORS, "rul"]  # model inputs, plus the prediction itself


def live_accuracy(preds: pd.DataFrame, failures: pd.DataFrame, cap: int) -> dict | None:
    """Accuracy only where the truth exists: engines that have already failed."""
    if preds.empty or failures.empty:
        return None
    done = preds.merge(failures[["unit", "last_cycle"]], on="unit")
    if done.empty:
        return None
    true = np.minimum(done["last_cycle"] - done["cycle"], cap)  # the model is trained to predict capped RUL
    return {**evaluate(true, done["rul"]), "finished_engines": int(done["unit"].nunique()),
            "unfinished_engines": int(preds["unit"].nunique() - done["unit"].nunique())}


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[dict, object]:
    snap = Report([DataDriftPreset(columns=MONITORED)]).run(current_data=current[MONITORED],
                                                           reference_data=reference[MONITORED])
    columns, share = {}, None
    for m in snap.dict()["metrics"]:
        c = m["config"]
        if c["type"].endswith("DriftedColumnsCount"):
            share = m["value"]["share"]
        elif c["type"].endswith("ValueDrift"):
            # p-value methods drift when the value is below the threshold; distance methods when above it.
            v, t = float(m["value"]), c["threshold"]
            columns[c["column"]] = {"method": c["method"], "value": round(v, 4),
                                    "drifted": bool(v < t if "p_value" in c["method"] else v >= t)}
    inputs = [k for k in columns if k != "rul"]
    return {"input_drift_share": round(sum(columns[k]["drifted"] for k in inputs) / len(inputs), 4),
            "evidently_drift_share": share, "prediction_drift": columns["rul"]["drifted"],
            "drifted_inputs": [k for k in inputs if columns[k]["drifted"]], "columns": columns}, snap


def build_report(reference_batch: str, current_batch: str, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    ref, cur = store.read("predictions", reference_batch), store.read("predictions", current_batch)
    if ref.empty or cur.empty:
        raise SystemExit(f"no stored predictions for batch '{reference_batch if ref.empty else current_batch}'")
    summary, snap = drift(ref, cur)
    summary = {"reference": reference_batch, "current": current_batch, "rows": {"reference": len(ref), "current": len(cur)},
               **summary,
               "live_accuracy": live_accuracy(cur, store.read("failures", current_batch), cfg["features"]["rul_cap"]),
               "reference_live_accuracy": live_accuracy(ref, store.read("failures", reference_batch),
                                                        cfg["features"]["rul_cap"]),
               "model_versions": sorted(cur["model_version"].astype(str).unique())}
    out = ROOT / cfg["monitoring"]["reports_dir"]
    out.mkdir(exist_ok=True)
    snap.save_html(str(out / f"drift_{current_batch}.html"))
    (out / f"drift_{current_batch}.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--current", required=True)
    a = ap.parse_args()
    s = build_report(a.reference, a.current)
    print(json.dumps({k: v for k, v in s.items() if k != "columns"}, indent=2))
