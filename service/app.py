"""
FastAPI prediction service.

Expose `GET /health` (report status + loaded model version) and `POST /predict`
(Pydantic-validated input → class + calibrated probability). Wrong types,
out-of-range values, and missing required fields must return a `422` with a
useful message — FastAPI + Pydantic give you that for free when the schema is
the single source of input truth, so DON'T hand-roll validation in the route.

Run it with `python run.py` (which calls uvicorn on this `app`).
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Churn Prediction Service", version="0.1.0")


class CustomerFeatures(BaseModel):
    """Input contract for /predict.

    TODO: declare the feature fields with types AND constraints (e.g. Pydantic
    `Field(ge=..., le=...)`, `Literal[...]` for the categoricals) so invalid
    requests are rejected with a 422 before they ever reach the model.
    """
    # tenure_months: int = Field(ge=0, le=72)
    # monthly_spend: float = Field(gt=0)
    # usage_events: int = Field(ge=0)
    # plan_tier: Literal["starter", "pro", "business"]
    # region: Literal["North", "South", "East", "West"]
    # signup_channel: Literal["sales_assisted", "partner", "self_serve"]


class PredictionResponse(BaseModel):
    churned: int
    probability: float


@app.get("/health")
def health() -> dict:
    """Report service status and the loaded model version.

    TODO: return e.g. {"status": "ok", "model_version": "..."}.
    """
    raise NotImplementedError("Implement /health")


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures) -> PredictionResponse:
    """Score one customer.

    TODO:
      - load the fitted pipeline (service.model.load_model), cache it at startup
      - turn the validated `features` into a single-row frame and predict
      - return the class and the calibrated probability
    """
    raise NotImplementedError("Implement /predict")
