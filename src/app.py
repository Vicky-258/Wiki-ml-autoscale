# src/app.py

from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import joblib
import json
from datetime import datetime, UTC
import pandas as pd

MODEL_DIR = Path("models")
CURRENT_MODEL = MODEL_DIR / "current_model.joblib"
CURRENT_METRICS = MODEL_DIR / "current_metrics.json"
DATA_FILE = Path("data/wikipedia_hourly.csv")

app = FastAPI(title="Wiki AR Model API")

model = None
model_info = {}


def load_model():
    global model, model_info

    if not CURRENT_MODEL.exists():
        raise RuntimeError("No current model found. Run promote.py first.")

    raw = joblib.load(CURRENT_MODEL)

    # Support dict-wrapped models (old format)
    if isinstance(raw, dict):
        model = raw["model"]
        model_info["lags"] = raw.get("lags")
    else:
        model = raw

    # Load metadata
    if CURRENT_METRICS.exists():
        with open(CURRENT_METRICS, "r") as f:
            model_info.update(json.load(f))



def get_last_24_hours():
    """Load the last 24 hours of data from CSV to create model input."""
    df = pd.read_csv(DATA_FILE, dtype={"timestamp": str})
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y%m%d%H")
    df = df.set_index("timestamp")

    df = df.resample("h").mean().interpolate()

    return df.iloc[-24:]["views"]


@app.on_event("startup")
def startup_event():
    print("Loading production model...")
    load_model()
    print("Model loaded.")


@app.get("/healthz")
def healthz():
    return {"ok": True}
    
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {
        "model_timestamp": model_info.get("timestamp"),
        "mae": model_info.get("mae"),
        "lags": model_info.get("lags"),
    }


@app.get("/predict")
def predict():
    """Return prediction for the next hour."""
    if model is None:
        raise RuntimeError("Model not loaded")

    last_24 = get_last_24_hours()

    start = len(last_24)
    yhat = model.predict(start=start, end=start)

    try:
        pred = float(yhat.iloc[0])
    except:
        pred = float(yhat)

    return {
        "prediction": pred,
        "predicted_at": datetime.now(UTC).isoformat(),
        "model_timestamp": model_info.get("timestamp"),
        "lags": model_info.get("lags"),
    }
