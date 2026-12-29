"""FastAPI scoring endpoint; identical decision contract to the CLI."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mkt.artifact import ModelBundle
from mkt.predict import load_model

app = FastAPI(title="Marketing campaign response", version="1.0.0")


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ID: int | None = None
    Year_Birth: int = Field(ge=1800, le=2100)
    Education: str
    Marital_Status: str
    Income: float | None = None
    Kidhome: int = Field(ge=0)
    Teenhome: int = Field(ge=0)
    Dt_Customer: str
    Recency: int = Field(ge=0)
    MntWines: float = Field(ge=0)
    MntFruits: float = Field(ge=0)
    MntMeatProducts: float = Field(ge=0)
    MntFishProducts: float = Field(ge=0)
    MntSweetProducts: float = Field(ge=0)
    MntGoldProds: float = Field(ge=0)
    NumDealsPurchases: int = Field(ge=0)
    NumWebPurchases: int = Field(ge=0)
    NumCatalogPurchases: int = Field(ge=0)
    NumStorePurchases: int = Field(ge=0)
    NumWebVisitsMonth: int = Field(ge=0)
    AcceptedCmp3: int = Field(ge=0, le=1)
    AcceptedCmp4: int = Field(ge=0, le=1)
    AcceptedCmp5: int = Field(ge=0, le=1)
    AcceptedCmp1: int = Field(ge=0, le=1)
    AcceptedCmp2: int = Field(ge=0, le=1)
    Complain: int = Field(ge=0, le=1)
    Z_CostContact: float = Field(ge=0)
    Z_Revenue: float = Field(ge=0)


@lru_cache(maxsize=4)
def cached_model(path: str) -> ModelBundle:
    return load_model(path)


def get_model() -> ModelBundle:
    return cached_model(os.environ.get("MKT_MODEL", "models/model.joblib"))


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        bundle = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "model": bundle.metadata.get("model_key"), "calibration": bundle.calibration_method, "threshold": bundle.threshold}


@app.post("/predict")
def predict(customer: Customer) -> dict[str, Any]:
    try:
        bundle = get_model()
        frame = pd.DataFrame([customer.model_dump()])
        row = bundle.score(frame).iloc[0].to_dict()
        return row
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400 if isinstance(exc, ValueError) else 503, detail=str(exc)) from exc


@app.post("/predict_batch")
def predict_batch(customers: list[Customer]) -> list[dict[str, Any]]:
    if not customers:
        raise HTTPException(status_code=400, detail="At least one customer is required")
    try:
        bundle = get_model()
        frame = pd.DataFrame([c.model_dump() for c in customers])
        return bundle.score(frame).to_dict(orient="records")
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400 if isinstance(exc, ValueError) else 503, detail=str(exc)) from exc


def main() -> None:
    import uvicorn

    uvicorn.run("mkt.api:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
