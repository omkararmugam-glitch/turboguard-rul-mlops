"""One-command training pipeline: ingest -> validate -> features -> train -> evaluate -> register.

Run:  python -m rul.pipeline
"""
import mlflow
import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from rul import data as rdata
from rul import registry
from rul.config import ROOT, load_config
from rul.experiments import setup_mlflow, train_candidate
from rul.features import add_rul, split_units
from rul.metrics import evaluate as score
from rul.train import predict_rul, test_report

# DataFrames are passed between tasks in memory; hashing them for Prefect's cache would only cost time.
step = task(cache_policy=NO_CACHE)


@step
def ingest(cfg: dict, subsets: list[str]) -> pd.DataFrame:
    raw = ROOT / cfg["data"]["raw_dir"]
    return pd.concat([rdata.read_split(raw, s, "train") for s in subsets], ignore_index=True)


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


@step
def evaluate(results: list[dict], cfg: dict, data, subsets: list[str]) -> dict:
    """Pick the best candidate on validation, then score the current champion on the same engines."""
    log = get_run_logger()
    best = min(results, key=lambda r: r["rmse"])
    _, _, Xva, yva = data
    name, cap = cfg["registry"]["model_name"], cfg["features"]["rul_cap"]
    champ = registry.version_by_alias(name, "champion")
    champ_rmse = None
    if champ:
        champ_rmse = score(yva, predict_rul(registry.load_alias(name, "champion"), Xva, cap))["rmse"]
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("selected", "true")
        if champ_rmse is not None:
            mlflow.log_metric("champion_val_rmse", champ_rmse)
        for s in subsets:  # official test sets: reported, never used to choose
            mlflow.log_metrics({f"test_{s}_{k}": v for k, v in test_report(best["model"], cfg, s).items()})
    champ_version = str(champ.version) if champ else None
    log.info(f"best candidate {best['name']}: val RMSE {best['rmse']:.2f}; champion: "
             + (f"v{champ_version} val RMSE {champ_rmse:.2f}" if champ else "none"))
    return {**best, "champion_version": champ_version, "champion_rmse": champ_rmse}


@step
def register(best: dict, cfg: dict) -> dict:
    log = get_run_logger()
    name, margin = cfg["registry"]["model_name"], cfg["registry"]["promotion_margin"]
    mv = mlflow.register_model(best["model_uri"], name)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(name, "challenger", mv.version)
    client.set_model_version_tag(name, mv.version, "val_rmse", f"{best['rmse']:.4f}")
    promoted = registry.should_promote(best["rmse"], best["champion_rmse"], margin)
    if promoted:
        registry.promote(name, mv.version)
    log.info(f"registered {name} v{mv.version}; promoted to champion: {promoted}")
    return {"version": str(mv.version), "promoted": promoted, "val_rmse": best["rmse"],
            "champion_version": best["champion_version"], "champion_rmse": best["champion_rmse"]}


@flow(name="rul-training")
def training_flow(cfg: dict | None = None, subsets: list[str] | None = None) -> dict:
    cfg = cfg or load_config()
    subsets = subsets or cfg["pipeline"]["train_subsets"]
    setup_mlflow(cfg)
    data = features(validate(ingest(cfg, subsets)), cfg)
    label = "+".join(subsets)
    results = [train(n, p or {}, cfg, data, label) for n, p in cfg["models"].items()]
    return register(evaluate(results, cfg, data, subsets), cfg)


if __name__ == "__main__":
    print(training_flow())
