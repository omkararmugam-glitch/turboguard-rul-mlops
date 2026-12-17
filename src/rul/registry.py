"""MLflow Model Registry helpers. Aliases: `champion` is served, `challenger` is the latest candidate."""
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
    client.set_registered_model_alias(name, "champion", version)
    if (ch := version_by_alias(name, "challenger")) and str(ch.version) == str(version):
        client.delete_registered_model_alias(name, "challenger")


def should_promote(challenger_rmse: float, champion_rmse: float | None, margin: float) -> bool:
    return champion_rmse is None or challenger_rmse < champion_rmse * (1 - margin)
