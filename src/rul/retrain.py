"""Drift-triggered retraining. Checks drift of a live batch against the reference; if it passes the threshold,
runs the training flow with the batch's finished engines added. Promotion still waits for approval.

    python -m rul.retrain --reference fd001-reference --current fd002-live
"""
import argparse
import json

from rul.config import load_config
from rul.monitor import build_report
from rul.pipeline import training_flow


def check_and_retrain(reference: str, current: str, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    report = build_report(reference, current, cfg)
    threshold = cfg["retrain"]["drift_threshold"]
    triggered = report["input_drift_share"] >= threshold
    print(f"input drift share {report['input_drift_share']} (threshold {threshold}): "
          + ("retraining" if triggered else "no retraining needed"))
    result = training_flow(cfg, live_batches=[current]) if triggered else None
    return {"drift_share": report["input_drift_share"], "triggered": triggered, "training": result}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--current", required=True)
    a = ap.parse_args()
    print(json.dumps(check_and_retrain(a.reference, a.current), indent=2, default=str))
