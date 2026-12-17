"""Load NASA C-MAPSS files and check them against a schema."""
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"s_{i}" for i in range(1, 22)]
RAW_COLUMNS = ["engine_id", "cycle", *SETTINGS, *SENSORS]


def unit_key(subset: str, split: str, engine_id) -> str:
    # Engine ids restart in every file, so an engine is subset + split + id.
    return f"{subset}/{split}/{engine_id}"


def _read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"{path.name}: expected {len(RAW_COLUMNS)} columns, got {df.shape[1]}")
    df.columns = RAW_COLUMNS
    # Some sensors (s_17, s_18) are written as "392", so pandas guesses int; they are measurements.
    # Casting a column that holds NaN to int raises, so missing ids/cycles still fail here.
    return df.astype({"engine_id": int, "cycle": int, **{c: float for c in SETTINGS + SENSORS}})


def read_split(raw_dir, subset: str, split: str) -> pd.DataFrame:
    """split is 'train' or 'test'. Parses the file and adds the `unit` key; does not validate."""
    df = _read_table(Path(raw_dir) / f"{split}_{subset}.txt")
    df.insert(0, "unit", [unit_key(subset, split, e) for e in df["engine_id"]])
    return df


def validate(df: pd.DataFrame) -> pd.DataFrame:
    return SCHEMA.validate(df, lazy=True)


def load_split(raw_dir, subset: str, split: str) -> pd.DataFrame:
    return validate(read_split(raw_dir, subset, split))


def load_test_rul(raw_dir, subset: str) -> pd.Series:
    """True RUL at the last test cycle, indexed by unit key."""
    rul = pd.read_csv(Path(raw_dir) / f"RUL_{subset}.txt", sep=r"\s+", header=None)[0]
    if rul.isna().any() or (rul < 0).any():
        raise ValueError(f"RUL_{subset}.txt has missing or negative values")
    return pd.Series(rul.values, index=[unit_key(subset, "test", i + 1) for i in range(len(rul))], name="rul")


def _cycles_increase(df: pd.DataFrame) -> bool:
    return bool(df.groupby("unit", sort=False)["cycle"].apply(lambda c: c.is_monotonic_increasing and c.is_unique).all())


# Ranges are wide on purpose: they cover all four subsets (FD002/FD004 fly at up to 42k ft,
# so setting_1 reaches ~42) and only reject values that are physically impossible.
SCHEMA = pa.DataFrameSchema(
    {
        "unit": pa.Column(str),
        "engine_id": pa.Column(int, pa.Check.ge(1)),
        "cycle": pa.Column(int, pa.Check.ge(1)),
        "setting_1": pa.Column(float, pa.Check.in_range(-1, 50)),
        "setting_2": pa.Column(float, pa.Check.in_range(-1, 1)),
        "setting_3": pa.Column(float, pa.Check.in_range(0, 100)),
        **{s: pa.Column(float, pa.Check.in_range(0, 10_000)) for s in SENSORS},
    },
    checks=pa.Check(_cycles_increase, error="cycles must strictly increase within each engine"),
    strict=True,
    coerce=False,
)
