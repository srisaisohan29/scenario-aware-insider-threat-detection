from __future__ import annotations


from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware



import io
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime as _datetime
from typing import Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd

from model_utils import get_load_errors, get_models, load_all_models
from predictor import MAX_LEN, predict_user, predict_user_multi
from preprocessor import (
    build_daily_sequences,
    build_session_sequences,
    build_user_sequences,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== ITDSTS Backend Starting ===")
    load_all_models()
    loaded = list(get_models().keys())
    errors = get_load_errors()
    if loaded:
        logger.info("Models loaded: %s", loaded)
    if errors:
        logger.warning("Models NOT loaded (degraded mode): %s", list(errors.keys()))
    yield
    logger.info("=== ITDSTS Backend Shutting Down ===")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="ITDSTS — Insider Threat Detection System",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

async def _read_csv(upload_file: Optional[UploadFile]) -> pd.DataFrame:
    """Read a CSV upload into a DataFrame. Returns empty DataFrame if file is None."""
    if upload_file is None:
        return pd.DataFrame()
    await upload_file.seek(0)
    content = await upload_file.read()
    df = pd.read_csv(io.BytesIO(content))
    logger.info("[CSV] %s → %d rows", upload_file.filename, len(df))
    return df


def _pad_to_max_len(arr: np.ndarray) -> np.ndarray:
    """Ensure array is exactly (MAX_LEN, 8), zero-padding if shorter."""
    if arr.shape[0] >= MAX_LEN:
        return arr[:MAX_LEN]
    padded = np.zeros((MAX_LEN, 8), dtype=np.float32)
    padded[: arr.shape[0]] = arr
    return padded


def _event_count(arr: np.ndarray) -> int:
    """Count rows that have a non-zero event code."""
    return int(np.count_nonzero(arr[:, 0]))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["system"])
async def health():
    """Return load status for all 3 models."""
    models = get_models()
    errors = get_load_errors()
    all_names = ["data_leakage", "identity_theft", "privilege_abuse"]
    statuses = {}
    for name in all_names:
        if name in models:
            statuses[name] = "loaded"
        elif name in errors:
            statuses[name] = f"error: {errors[name]}"
        else:
            statuses[name] = "not_loaded"
    overall = "ok" if len(models) == 3 else ("degraded" if models else "unavailable")
    return {"status": overall, "models": statuses}


@app.post("/predict/csv", tags=["prediction"])
async def predict_csv(
    logon_file:  Optional[UploadFile] = File(None, description="logon.csv"),
    device_file: Optional[UploadFile] = File(None, description="device.csv"),
    file_file:   Optional[UploadFile] = File(None, description="file.csv"),
    http_file:   Optional[UploadFile] = File(None, description="http.csv"),
    email_file:  Optional[UploadFile] = File(None, description="email.csv"),
):
    """
    Upload 5 CERT-schema CSVs → predictions from all 3 Transformer models.

    Sequence type per model (matches training):
      privilege_abuse  → full user history          (one array per user)
      data_leakage     → daily windows              (max prob across days)
      identity_theft   → Logon→Logoff sessions      (max prob across sessions)
    """
    models = get_models()
    if not models:
        raise HTTPException(503, detail="No models loaded. Place .keras files in backend/models/ and restart.")

    try:
        logon_df  = await _read_csv(logon_file)
        device_df = await _read_csv(device_file)
        file_df   = await _read_csv(file_file)
        http_df   = await _read_csv(http_file)
        email_df  = await _read_csv(email_file)
    except Exception as exc:
        raise HTTPException(400, detail=f"CSV parsing failed: {exc}")

    csv_args = (logon_df, device_df, file_df, http_df, email_df)

    try:
        pa_seqs = build_user_sequences(*csv_args)      # privilege_abuse
        dl_seqs = build_daily_sequences(*csv_args)     # data_leakage
        it_seqs = build_session_sequences(*csv_args)   # identity_theft
    except Exception as exc:
        raise HTTPException(500, detail=f"Preprocessing failed: {exc}")

    all_users = sorted(set(pa_seqs) | set(dl_seqs) | set(it_seqs))
    logger.info("predict_csv: %d total users", len(all_users))

    results = []
    for user_id in all_users:
        preds: dict = {}
        event_count = 0

        if "privilege_abuse" in models:
            arr = pa_seqs.get(user_id)
            if arr is not None:
                event_count = _event_count(arr)
                try:
                    preds["privilege_abuse"] = predict_user(arr, models["privilege_abuse"], "privilege_abuse")
                except Exception as exc:
                    logger.error("privilege_abuse inference failed for %s: %s", user_id, exc)

        if "data_leakage" in models:
            day_arrs = dl_seqs.get(user_id, [])
            try:
                preds["data_leakage"] = predict_user_multi(day_arrs, models["data_leakage"], "data_leakage")
            except Exception as exc:
                logger.error("data_leakage inference failed for %s: %s", user_id, exc)

        if "identity_theft" in models:
            sess_arrs = it_seqs.get(user_id, [])
            try:
                preds["identity_theft"] = predict_user_multi(sess_arrs, models["identity_theft"], "identity_theft")
            except Exception as exc:
                logger.error("identity_theft inference failed for %s: %s", user_id, exc)

        results.append({
            "user_id":     user_id,
            "event_count": event_count,
            "predictions": preds,
        })

    return {"users": results, "total_users": len(results)}
