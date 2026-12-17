"""MLflow Model Registry helpers and the approval / rollback commands.

Aliases: `champion` is served by the API, `challenger` is the newest candidate,
`previous` is the champion before the last promotion (the rollback target).

    python -m rul.registry status
    python -m rul.registry approve      # promote the challenger (it must have passed the margin check)
    python -m rul.registry rollback     # serve the previous champion again
"""
import argparse
import os

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


def version_by_alias(name: str, alias: str):
    try:
        return MlflowClient().get_model_version_by_alias(name, alias)
    except MlflowException as e:
        # Missing model -> RESOURCE_DOES_NOT_EXIST, missing alias -> INVALID_PARAMETER_VALUE.
        # Anything else (server down, auth, host rejected) must surface, not look like "no model".
        if e.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def load_alias(name: str, alias: str):
    return mlflow.sklearn.load_model(f"models:/{name}@{alias}")


def promote(name: str, version: str) -> None:
    client = MlflowClient()
    old = version_by_alias(name, "champion")
    if old and str(old.version) != str(version):
        client.set_registered_model_alias(name, "previous", old.version)
    client.set_registered_model_alias(name, "champion", version)
    if (ch := version_by_alias(name, "challenger")) and str(ch.version) == str(version):
        client.delete_registered_model_alias(name, "challenger")


def should_promote(challenger_rmse: float, champion_rmse: float | None, margin: float) -> bool:
    return champion_rmse is None or challenger_rmse < champion_rmse * (1 - margin)


def approve(name: str, force: bool = False) -> str:
    ch = version_by_alias(name, "challenger")
    if ch is None:
        raise SystemExit("no challenger waiting for approval")
    if ch.tags.get("eligible") != "true" and not force:
        raise SystemExit(f"challenger v{ch.version} did not beat the champion by the margin; use --force to promote anyway")
    promote(name, str(ch.version))
    return str(ch.version)


def rollback(name: str) -> tuple[str, str]:
    """Swap champion and previous. Running it twice undoes it."""
    prev, cur = version_by_alias(name, "previous"), version_by_alias(name, "champion")
    if prev is None or cur is None:
        raise SystemExit("nothing to roll back to: no previous champion recorded")
    client = MlflowClient()
    client.set_registered_model_alias(name, "champion", prev.version)
    client.set_registered_model_alias(name, "previous", cur.version)
    return str(cur.version), str(prev.version)


def status(name: str) -> dict:
    out = {}
    for alias in ("champion", "challenger", "previous"):
        v = version_by_alias(name, alias)
        out[alias] = v and {"version": str(v.version), **{k: v.tags[k] for k in sorted(v.tags)}}
    return out


if __name__ == "__main__":
    import json

    from rul.config import load_config

    cfg = load_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    name = cfg["registry"]["model_name"]
    ap = argparse.ArgumentParser(description="Model registry: status, approve, rollback")
    ap.add_argument("command", choices=["status", "approve", "rollback"])
    ap.add_argument("--force", action="store_true", help="approve even if the margin check failed")
    a = ap.parse_args()
    if a.command == "approve":
        print(f"promoted v{approve(name, a.force)} to champion")
    elif a.command == "rollback":
        frm, to = rollback(name)
        print(f"rolled back: champion v{frm} -> v{to} (run rollback again to undo)")
    print(json.dumps(status(name), indent=2))
