"""Train every candidate model, log each to MLflow, select on validation engines, test only the winner."""
import os
import sys

import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from rul.config import ROOT, load_config
from rul.metrics import evaluate
from rul.train import make_pipeline, predict_rul, prepare, test_report

# MLflow saves sklearn models with skops (no arbitrary pickle code on load); our own classes must be listed.
TRUSTED_TYPES = ["rul.features.RollingFeatures", "sklearn.tree._tree.Tree",
                 "xgboost.sklearn.XGBRegressor", "xgboost.core.Booster"]
ESTIMATORS = {"linear": LinearRegression, "random_forest": RandomForestRegressor, "xgboost": XGBRegressor}


def data_version() -> str:
    """The DVC hash of data/raw: changes whenever any raw file changes."""
    p = ROOT / "data" / "raw.dvc"
    return yaml.safe_load(p.read_text())["outs"][0]["md5"] if p.exists() else "untracked"


def setup_mlflow(cfg: dict) -> None:
    # MLflow prints an emoji after each run; Windows' default cp1252 console encoding crashes on it.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])


def train_candidate(name: str, params: dict, cfg: dict, data, subset: str) -> dict:
    Xtr, ytr, Xva, yva = data
    f = cfg["features"]
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({"model": name, **params, "window": f["window"], "rul_cap": f["rul_cap"],
                           "subset": subset, "data_version": data_version(),
                           "val_fraction": cfg["split"]["val_fraction"], "split_seed": cfg["split"]["seed"],
                           "n_train_engines": Xtr.unit.nunique(), "n_val_engines": Xva.unit.nunique()})
        model = make_pipeline(ESTIMATORS[name](**params), f["window"]).fit(Xtr, ytr)
        metrics = evaluate(yva, predict_rul(model, Xva, f["rul_cap"]))
        mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
        info = mlflow.sklearn.log_model(model, name="model", input_example=Xva.head(5),
                                        skops_trusted_types=TRUSTED_TYPES)
        return {"name": name, "run_id": run.info.run_id, "model_uri": info.model_uri, "model": model, **metrics}


def run_experiments(cfg: dict, subset: str) -> tuple[list[dict], dict]:
    setup_mlflow(cfg)
    data = prepare(cfg, subset)
    results = [train_candidate(n, p or {}, cfg, data, subset) for n, p in cfg["models"].items()]
    best = min(results, key=lambda r: r["rmse"])
    # The official test set is touched once, by the selected model only.
    test = test_report(best["model"], cfg, subset)
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
        mlflow.set_tag("selected", "true")
    return results, test


if __name__ == "__main__":
    cfg = load_config()
    subset = cfg["data"]["baseline_subset"]
    results, test = run_experiments(cfg, subset)
    print(f"\nValidation on held-out {subset} engines (every cycle), data version {data_version()}")
    print(f"{'model':<15}{'RMSE':>8}{'MAE':>8}{'NASA':>12}")
    for r in results:
        print(f"{r['name']:<15}{r['rmse']:>8.2f}{r['mae']:>8.2f}{r['nasa_score']:>12.0f}")
    best = min(results, key=lambda r: r["rmse"])
    print(f"\nSelected: {best['name']} (run {best['run_id']})")
    print(f"Official {subset} test set, last cycle of each of {test['n']} engines: "
          f"RMSE {test['rmse']:.2f}  MAE {test['mae']:.2f}  NASA score {test['nasa_score']:.1f}")
