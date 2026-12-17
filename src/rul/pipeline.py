"""One-command training pipeline: ingest -> validate -> features -> train -> evaluate -> register.

Run:  python -m rul.pipeline
Retraining with live data (normally started by `python -m rul.retrain` when drift is high):
      python -m rul.pipeline --live-batch fd002-live
"""
import argparse

import mlflow
import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from rul import data as rdata
from rul import registry, store
from rul.config import ROOT, load_config
from rul.experiments import setup_mlflow, train_candidate
from rul.features import add_rul, split_units
from rul.metrics import evaluate as score
from rul.train import predict_rul, test_report

# DataFrames are passed between tasks in memory; hashing them for Prefect's cache would only cost time.
step = task(cache_policy=NO_CACHE)


def subset_of(units: pd.Series) -> pd.Series:
    return units.str.split("/").str[0]


@step
def ingest(cfg: dict, subsets: list[str], live_batches: list[str]) -> pd.DataFrame:
    """Training files of the base subsets, plus finished engines from replayed live traffic."""
    raw = ROOT / cfg["data"]["raw_dir"]
    frames = [rdata.read_split(raw, s, "train") for s in subsets]
    frames += [store.finished_engine_rows(b) for b in live_batches]
    df = pd.concat(frames, ignore_index=True)
    dupes = df.duplicated(["unit", "cycle"]).sum()
    if dupes:
        raise ValueError(f"{dupes} rows appear twice (same engine and cycle in two sources)")
    get_run_logger().info(f"ingested {len(df)} rows, {df.unit.nunique()} engines: "
                          f"{subset_of(df.unit.drop_duplicates()).value_counts().to_dict()}")
    return df


@step
def validate(df: pd.DataFrame) -> pd.DataFrame:
    return rdata.validate(df)


@step
def features(df: pd.DataFrame, cfg: dict):
    """Labels and the engine split. Rolling features are fitted inside each model pipeline (see features.py)."""
    tr, va = split_units(df, cfg["split"]["val_fraction"], cfg["split"]["seed"])
    cap = cfg["features"]["rul_cap"]
    return tr, add_rul(tr, cap), va, add_rul(va, cap)


@step
def train(name: str, params: dict, cfg: dict, data, label: str) -> dict:
    return train_candidate(name, params, cfg, data, label)


def per_subset_rmse(model, Xva: pd.DataFrame, yva: pd.Series, cap: int) -> dict:
    """RMSE on all held-out engines, and separately on each subset's held-out engines."""
    pred = pd.Series(predict_rul(model, Xva, cap), index=Xva.index)
    out = {"all": score(yva, pred)["rmse"]}
    for s, idx in Xva.groupby(subset_of(Xva.unit)).groups.items():
        out[s] = score(yva[idx], pred[idx])["rmse"]
    return out


@step
def evaluate(results: list[dict], cfg: dict, data) -> dict:
    """Pick the best candidate on validation, then score it and the champion on the same held-out engines."""
    log = get_run_logger()
    best = min(results, key=lambda r: r["rmse"])
    _, _, Xva, yva = data
    name, cap = cfg["registry"]["model_name"], cfg["features"]["rul_cap"]
    champ = registry.version_by_alias(name, "champion")
    chal_scores = per_subset_rmse(best["model"], Xva, yva, cap)
    champ_scores = per_subset_rmse(registry.load_alias(name, "champion"), Xva, yva, cap) if champ else None
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("selected", "true")
        mlflow.log_metrics({f"val_rmse_{k}": v for k, v in chal_scores.items()})
        if champ_scores:
            mlflow.log_metrics({f"champion_val_rmse_{k}": v for k, v in champ_scores.items()})
        for s in sorted(set(subset_of(Xva.unit))):  # official test sets: reported, never used to choose
            mlflow.log_metrics({f"test_{s}_{k}": v for k, v in test_report(best["model"], cfg, s).items()})
    fmt = lambda d: ", ".join(f"{k} {v:.2f}" for k, v in d.items())
    log.info(f"best candidate {best['name']} val RMSE: {fmt(chal_scores)}")
    log.info(f"champion {'v' + str(champ.version) + ' val RMSE: ' + fmt(champ_scores) if champ else 'none'}")
    return {**best, "champion_version": str(champ.version) if champ else None,
            "champion_rmse": champ_scores["all"] if champ else None,
            "scores": chal_scores, "champion_scores": champ_scores}


@step
def register(best: dict, cfg: dict) -> dict:
    log = get_run_logger()
    reg = cfg["registry"]
    name = reg["model_name"]
    mv = mlflow.register_model(best["model_uri"], name)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(name, "challenger", mv.version)
    eligible = registry.should_promote(best["rmse"], best["champion_rmse"], reg["promotion_margin"])
    tags = {"model": best["name"], "eligible": str(eligible).lower(),
            **{f"val_rmse_{k}": f"{v:.2f}" for k, v in best["scores"].items()},
            **{f"champion_val_rmse_{k}": f"{v:.2f}" for k, v in (best["champion_scores"] or {}).items()}}
    for k, v in tags.items():
        client.set_model_version_tag(name, mv.version, k, v)
    # With nothing served yet there is nothing to approve against, so the first model goes live directly.
    promoted = eligible and (best["champion_version"] is None or not reg["require_approval"])
    if promoted:
        registry.promote(name, mv.version)
    log.info(f"registered {name} v{mv.version}; eligible: {eligible}; promoted: {promoted}"
             + ("; waiting for approval: python -m rul.registry approve" if eligible and not promoted else ""))
    return {"version": str(mv.version), "eligible": eligible, "promoted": promoted, "val_rmse": best["rmse"],
            "scores": best["scores"], "champion_version": best["champion_version"],
            "champion_rmse": best["champion_rmse"], "champion_scores": best["champion_scores"]}


@flow(name="rul-training")
def training_flow(cfg: dict | None = None, subsets: list[str] | None = None,
                  live_batches: list[str] | None = None) -> dict:
    cfg = cfg or load_config()
    subsets = subsets or cfg["pipeline"]["train_subsets"]
    live_batches = live_batches or []
    setup_mlflow(cfg)
    data = features(validate(ingest(cfg, subsets, live_batches)), cfg)
    label = "+".join(subsets + [f"live:{b}" for b in live_batches])
    results = [train(n, p or {}, cfg, data, label) for n, p in cfg["models"].items()]
    return register(evaluate(results, cfg, data), cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the training flow")
    ap.add_argument("--live-batch", action="append", default=[], help="replay batch whose finished engines to add")
    print(training_flow(live_batches=ap.parse_args().live_batch))
