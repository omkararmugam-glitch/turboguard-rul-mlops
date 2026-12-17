"""Build, fit and evaluate RUL models."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rul.config import ROOT, load_config
from rul.data import load_split, load_test_rul
from rul.features import RollingFeatures, add_rul, split_units
from rul.metrics import evaluate


def make_pipeline(estimator, window: int) -> Pipeline:
    # Features and scaler live inside the pipeline, so they are fitted on training engines only
    # and the saved model carries them to serving.
    return Pipeline([("features", RollingFeatures(window)), ("scale", StandardScaler()), ("model", estimator)])


def predict_rul(model, X: pd.DataFrame, cap: int) -> np.ndarray:
    return np.clip(model.predict(X), 0, cap)


def last_cycle_predictions(model, X: pd.DataFrame, cap: int) -> pd.Series:
    """One prediction per engine, at its latest cycle (how the official test set is scored)."""
    pred = pd.Series(predict_rul(model, X, cap), index=X.index)
    return pred.groupby(X["unit"], sort=False).last()


def prepare(cfg: dict, subset: str):
    raw = ROOT / cfg["data"]["raw_dir"]
    train = load_split(raw, subset, "train")
    tr, va = split_units(train, cfg["split"]["val_fraction"], cfg["split"]["seed"])
    cap = cfg["features"]["rul_cap"]
    return tr, add_rul(tr, cap), va, add_rul(va, cap)


def test_report(model, cfg: dict, subset: str) -> dict:
    raw = ROOT / cfg["data"]["raw_dir"]
    pred = last_cycle_predictions(model, load_split(raw, subset, "test"), cfg["features"]["rul_cap"])
    true = load_test_rul(raw, subset)
    return evaluate(true.loc[pred.index], pred)


if __name__ == "__main__":
    cfg = load_config()
    subset = cfg["data"]["baseline_subset"]
    Xtr, ytr, Xva, yva = prepare(cfg, subset)
    model = make_pipeline(LinearRegression(), cfg["features"]["window"]).fit(Xtr, ytr)
    print(f"{subset}: {Xtr.unit.nunique()} train engines, {Xva.unit.nunique()} validation engines")
    print("kept sensors:", model.named_steps["features"].sensors_)
    print("validation (all cycles):", evaluate(yva, predict_rul(model, Xva, cfg["features"]["rul_cap"])))
