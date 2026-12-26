"""FastAPI entry point. No training code runs on import or startup."""

import json
import logging
import os
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
import psycopg
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from src.inference import Batch, Property, breakdown, estimate, load_model, monitor
from src.paths import METRICS, ROOT
from src.storage import History

load_dotenv(ROOT / ".env")
logger = logging.getLogger("uvicorn.error")
api_key = APIKeyHeader(name="X-API-Key", auto_error=False)


def authorize(key: Optional[str] = Security(api_key)):
    secret = os.getenv("API_KEY")
    if secret and not secrets.compare_digest(secret.encode(), (key or "").encode()):
        raise HTTPException(401, "Invalid or missing API key")


def session(x_session_id: str = Header(default="local", pattern=r"^[A-Za-z0-9_-]{1,80}$")):
    return x_session_id


def records(name):
    return pd.read_csv(METRICS / (name + ".csv")).to_dict("records")


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    app.state.storage = History()
    app.state.storage.setup()
    app.state.market = [r for r in records("market") if r["listings"] >= 5]
    app.state.report = dict(
        **app.state.model.metadata_,
        comparison=records("validation_model_comparison"),
        importance=records("importance"),
        errors={
            key: records("error_by_" + key)
            for key in ["size_band", "price_band", "bhk", "location"]
        },
    )
    yield


app = FastAPI(
    title="Bengaluru home prices",
    version="1.0.0",
    lifespan=lifespan,
    description="Historical estimates in INR lakh. Set X-Session-ID to separate clients.",
)


@app.middleware("http")
async def log_request(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    logger.info(
        json.dumps(
            dict(
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                ms=round(1000 * (time.monotonic() - start), 1),
            )
        )
    )
    return response


@app.exception_handler(sqlite3.Error)
@app.exception_handler(psycopg.Error)
async def storage_error(request, exc):
    logger.error(json.dumps({"event": "storage_error", "type": type(exc).__name__}))
    return JSONResponse(
        {"detail": "Prediction storage unavailable. Check database settings."}, status_code=503
    )


@app.get("/health")
def health():
    """Check the loaded artifact and the database."""
    app.state.storage.check()
    return dict(
        status="ok",
        version=app.state.model.metadata_["version"],
        database=app.state.storage.backend,
    )


@app.get("/model-info", dependencies=[Depends(authorize)])
def info():
    """Metrics, parameters, validation comparison, SHAP importance and error segments."""
    return app.state.report


@app.get("/market", dependencies=[Depends(authorize)])
def market():
    """Historical neighbourhood statistics for localities with five or more records."""
    return app.state.market


@app.post("/predict", dependencies=[Depends(authorize)])
def predict(prop: Property, key: str = Depends(session)):
    """Estimate one home and save it to the current history."""
    result = estimate(app.state.model, [prop])
    app.state.storage.append(key, result)
    return result[0]


@app.post("/batch-predict", dependencies=[Depends(authorize)])
def batch(data: Batch, key: str = Depends(session)):
    """Validate all 1–200 homes before saving any. Output follows input order."""
    result = estimate(app.state.model, data.properties)
    app.state.storage.append(key, result)
    return dict(count=len(result), predictions=result)


@app.post("/explain", dependencies=[Depends(authorize)])
def explain(prop: Property):
    """Local additive SHAP effects in lakhs. This operation does not write history."""
    return breakdown(app.state.model, prop)


@app.get("/prediction-history", dependencies=[Depends(authorize)])
def history(limit: int = Query(50, ge=1, le=500), key: str = Depends(session)):
    """Most recent stored estimates in this client session."""
    return app.state.storage.recent(key, limit)


@app.get("/monitor", dependencies=[Depends(authorize)])
def monitoring(key: str = Depends(session)):
    """Compare the last 500 requests in this session to the current model's fitting data."""
    model = app.state.model
    return monitor(model, app.state.storage.recent(key, 500, version=model.metadata_["version"]))


@app.post("/preview", dependencies=[Depends(authorize)])
def preview(prop: Property):
    """Read-only estimate for an example shown on the landing page."""
    return estimate(app.state.model, [prop])[0]
