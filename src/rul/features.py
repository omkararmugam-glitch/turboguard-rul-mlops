"""Labels, engine-level split and the feature transformer shared by training and serving."""
import zlib

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from rul.data import SENSORS, SETTINGS


def add_rul(df: pd.DataFrame, cap: int) -> pd.Series:
    """Training label: cycles left until this engine's last cycle, clipped at cap."""
    last = df.groupby("unit", sort=False)["cycle"].transform("max")
    return (last - df["cycle"]).clip(upper=cap).rename("rul")


def is_holdout(unit: str, val_fraction: float, seed: int) -> bool:
    # A hash of the engine key, not a shuffle: an engine stays on the same side when new data is added,
    # so champion and challenger are always compared on the same held-out engines of every subset.
    return zlib.crc32(f"{seed}:{unit}".encode()) % 10_000 < val_fraction * 10_000


def split_units(df: pd.DataFrame, val_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by engine, never by row, so no engine appears on both sides."""
    held = df["unit"].map(lambda u: is_holdout(u, val_fraction, seed))
    return df[~held], df[held]


class RollingFeatures(BaseEstimator, TransformerMixin):
    """Per-engine trailing features. Row t only ever sees cycles <= t of its own engine.

    fit() decides which settings/sensors are constant using the training rows only.
    Input rows must be sorted by cycle within each unit (the loader's schema guarantees it).
    """

    def __init__(self, window: int = 10):
        self.window = window

    def fit(self, X: pd.DataFrame, y=None):
        self.settings_ = [c for c in SETTINGS if X[c].nunique() > 1]
        self.sensors_ = [c for c in SENSORS if X[c].nunique() > 1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reset_index(drop=True)
        s = self.sensors_
        t = X["cycle"].astype(float)
        # Slope of x over cycle in the window = cov(t, x) / var(t), built from rolling means.
        parts = pd.concat([X[s], X[s].pow(2).add_suffix("^2"), X[s].mul(t, axis=0).add_suffix("*t"),
                           t.rename("t"), (t * t).rename("t^2")], axis=1)
        parts["unit"] = X["unit"]
        m = (parts.groupby("unit", sort=False).rolling(self.window, min_periods=1).mean()
             .reset_index(level=0, drop=True).sort_index())
        var_t = (m["t^2"] - m["t"] ** 2).to_numpy()[:, None]
        mean = m[s].to_numpy()
        std = np.sqrt(np.clip(m[[f"{c}^2" for c in s]].to_numpy() - mean**2, 0, None))
        cov = m[[f"{c}*t" for c in s]].to_numpy() - m[["t"]].to_numpy() * mean
        slope = np.divide(cov, var_t, out=np.zeros_like(cov), where=var_t > 1e-9)  # one cycle -> slope 0
        return pd.concat([
            X[["cycle", *self.settings_, *s]],
            pd.DataFrame(mean, columns=[f"{c}_mean" for c in s]),
            pd.DataFrame(std, columns=[f"{c}_std" for c in s]),
            pd.DataFrame(slope, columns=[f"{c}_slope" for c in s]),
        ], axis=1)
