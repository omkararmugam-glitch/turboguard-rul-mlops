"""FastAPI service: /predict, /health, /metrics. Serves models:/<name>@champion from MLflow."""
import os
import time
from itertools import pairwise

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, create_model, model_validator

from rul import registry
from rul.config import load_config
from rul.data import SENSORS, SETTINGS
from rul.train import predict_rul

CFG = load_config()
SERVE = CFG["serving"]
MODEL_NAME = CFG["registry"]["model_name"]

REQUESTS = Counter("rul_requests_total", "HTTP requests", ["endpoint", "status"])
LATENCY = Histogram("rul_request_seconds", "Request latency", ["endpoint"])
PREDICTED_RUL = Histogram("rul_predicted_cycles", "Predicted RUL", buckets=(10, 20, 30, 45, 60, 80, 100, 125))
RISK = Counter("rul_predictions_total", "Predictions by risk level and model version", ["risk", "model_version"])

# One cycle of readings: every setting and sensor is a required finite number.
Cycle = create_model("Cycle", cycle=(int, Field(ge=1)),
                     **{c: (float, Field(allow_inf_nan=False)) for c in SETTINGS + SENSORS})


class PredictRequest(BaseModel):
    unit: str = Field(min_length=1, max_length=64, description="engine key, e.g. FD001/test/7")
    cycles: list[Cycle] = Field(min_length=1, max_length=SERVE["max_cycles"])

    @model_validator(mode="after")
    def cycles_increase(self):
        c = [x.cycle for x in self.cycles]
        if any(b <= a for a, b in pairwise(c)):
            raise ValueError("cycles must be strictly increasing")
        return self


class PredictResponse(BaseModel):
    unit: str
    cycle: int
    rul: float
    risk_level: str
    model_version: str
    history_cycles: int
    short_history: bool  # fewer cycles than the feature window: rolling stats use what exists


class ModelHolder:
    """Holds the champion and reloads it when the alias moves (promotion or rollback)."""

    def __init__(self):
        self.model, self.version, self.checked = None, None, 0.0

    def get(self):
        if time.monotonic() - self.checked > SERVE["model_refresh_seconds"] or self.model is None:
            self.checked = time.monotonic()
            mv = registry.version_by_alias(MODEL_NAME, "champion")
            if mv and str(mv.version) != self.version:
                self.model, self.version = registry.load_alias(MODEL_NAME, "champion"), str(mv.version)
        if self.model is None:
            raise HTTPException(503, "no champion model registered")
        return self.model, self.version


holder = ModelHolder()
app = FastAPI(title="Turbofan RUL")


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # The default handler echoes the bad input back; a NaN in it cannot be encoded as JSON and becomes a 500.
    return JSONResponse(status_code=422, content={"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]})


def risk_level(rul: float) -> str:
    t = SERVE["risk_thresholds"]
    return "high" if rul <= t["high"] else "medium" if rul <= t["medium"] else "low"


@app.middleware("http")
async def observe(request: Request, call_next):
    endpoint = request.url.path
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        REQUESTS.labels(endpoint, "500").inc()
        raise
    if endpoint != "/metrics":
        LATENCY.labels(endpoint).observe(time.perf_counter() - start)
        REQUESTS.labels(endpoint, str(response.status_code)).inc()
    return response


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    model, version = holder.get()
    df = pd.DataFrame([c.model_dump() for c in req.cycles])
    df.insert(0, "unit", req.unit)
    df.insert(1, "engine_id", 0)  # not a feature; present so the frame matches the training layout
    rul = float(predict_rul(model, df, CFG["features"]["rul_cap"])[-1])  # last row = latest cycle
    level = risk_level(rul)
    PREDICTED_RUL.observe(rul)
    RISK.labels(level, version).inc()
    return PredictResponse(unit=req.unit, cycle=int(df["cycle"].iloc[-1]), rul=round(rul, 2), risk_level=level,
                           model_version=version, history_cycles=len(df),
                           short_history=len(df) < CFG["features"]["window"])


@app.get("/health")
def health() -> dict:
    try:
        _, version = holder.get()
    except HTTPException as e:
        raise HTTPException(503, {"status": "unavailable", "reason": e.detail}) from e
    return {"status": "ok", "model": MODEL_NAME, "model_version": version,
            "tracking_uri": os.environ.get("MLFLOW_TRACKING_URI", CFG["mlflow"]["tracking_uri"])}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
