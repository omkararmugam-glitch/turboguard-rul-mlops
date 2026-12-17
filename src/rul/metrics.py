import numpy as np


def nasa_score(y_true, y_pred) -> float:
    """Asymmetric PHM08 score, summed. d = pred - true; late predictions (d > 0) cost more."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def evaluate(y_true, y_pred) -> dict:
    e = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return {"rmse": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))),
            "nasa_score": nasa_score(y_true, y_pred), "n": len(e)}
