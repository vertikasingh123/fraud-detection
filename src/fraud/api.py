"""FastAPI service for real-time fraud scoring.

    uvicorn fraud.api:app --reload          # http://localhost:8000/docs
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import date, datetime

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from fraud import __version__
from fraud.predictor import FraudPredictor


class Transaction(BaseModel):
    transaction_id: str | None = Field(None, examples=["T000000123"])
    user_id: str = Field(..., examples=["U000042"])
    timestamp: datetime = Field(..., examples=["2025-03-20T02:14:00"])
    amount: float = Field(..., gt=0, examples=[849.99])
    merchant: str = Field(..., examples=["merchant_shopping_net_17"])
    category: str = Field(..., examples=["shopping_net"])
    lat: float = Field(..., ge=-90, le=90, examples=[40.71])
    long: float = Field(..., ge=-180, le=180, examples=[-74.0])
    merch_lat: float = Field(..., ge=-90, le=90, examples=[34.05])
    merch_long: float = Field(..., ge=-180, le=180, examples=[-118.24])
    city_pop: int = Field(..., ge=0, examples=[250000])
    dob: date = Field(..., examples=["1988-06-15"])
    gender: str = Field(..., examples=["F"])


class Reason(BaseModel):
    feature: str
    value: float | str | None
    contribution: float


class Prediction(BaseModel):
    transaction_id: str | None
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str
    top_reasons: list[Reason]
    latency_ms: float


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)


def create_app(artifacts_dir: str | None = None, prediction_log: str | None = None) -> FastAPI:
    artifacts_dir = artifacts_dir or os.environ.get("ARTIFACTS_DIR", "artifacts")
    prediction_log = prediction_log or os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = FraudPredictor(artifacts_dir, prediction_log)
        yield

    app = FastAPI(
        title="Fraud Detection API",
        version=__version__,
        description="Real-time credit card fraud scoring with per-transaction explanations.",
        lifespan=lifespan,
    )

    def predictor(request: Request) -> FraudPredictor:
        p = getattr(request.app.state, "predictor", None)
        if p is None:
            raise HTTPException(503, "Model not loaded")
        return p

    @app.get("/health")
    def health(request: Request):
        p = predictor(request)
        return {"status": "ok", "model_version": p.model_version, "users_in_store": len(p.store)}

    @app.get("/model-info")
    def model_info(request: Request):
        meta = predictor(request).bundle_meta
        return {k: meta[k] for k in ("model_name", "model_version", "threshold", "feature_columns",
                                     "trained_at", "test_metrics")}

    @app.post("/predict", response_model=Prediction)
    def predict(txn: Transaction, request: Request, update_store: bool = True):
        return predictor(request).predict([txn.model_dump()], update_store=update_store)[0]

    @app.post("/predict/batch", response_model=list[Prediction])
    def predict_batch(batch: BatchRequest, request: Request, update_store: bool = True):
        txns = sorted((t.model_dump() for t in batch.transactions), key=lambda t: t["timestamp"])
        return predictor(request).predict(txns, update_store=update_store)

    return app


app = create_app()
