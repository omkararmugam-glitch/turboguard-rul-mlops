"""SQLite store for replay traffic: what the API was sent, what it answered, and when engines failed."""
import sqlite3
from contextlib import closing

import pandas as pd

from rul.config import ROOT, load_config


def connect(path=None) -> sqlite3.Connection:
    p = ROOT / (path or load_config()["monitoring"]["store"])
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=30, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL")  # replay threads write while reports read
    return con


def append(table: str, rows: pd.DataFrame, path=None) -> None:
    with closing(connect(path)) as con, con:
        rows.to_sql(table, con, if_exists="append", index=False)


def read(table: str, batch: str, path=None) -> pd.DataFrame:
    with closing(connect(path)) as con:
        try:
            return pd.read_sql(f"SELECT * FROM {table} WHERE batch = ?", con, params=[batch])
        except pd.errors.DatabaseError:
            return pd.DataFrame()  # table not created yet


def finished_engine_rows(batch: str, path=None) -> pd.DataFrame:
    """Labelled training data from live traffic: every stored cycle of engines that have failed.
    Engines still running are left out because their true RUL is not known yet."""
    from rul.data import RAW_COLUMNS

    preds, failures = read("predictions", batch, path), read("failures", batch, path)
    if preds.empty or failures.empty:
        return pd.DataFrame()
    rows = preds[preds["unit"].isin(failures["unit"])].drop_duplicates(["unit", "cycle"])
    rows = rows.sort_values(["unit", "cycle"])  # rolling features need cycles in order within each engine
    rows = rows.assign(engine_id=rows["unit"].str.rsplit("/", n=1).str[-1].astype(int))
    return rows[["unit", *RAW_COLUMNS]].astype({"cycle": int}).reset_index(drop=True)
