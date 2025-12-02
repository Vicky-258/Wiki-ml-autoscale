# src/train.py

import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from pathlib import Path

def load_and_prepare(data_path):
    df = pd.read_csv(data_path, dtype={"timestamp": str})

    # Convert timestamp (YYYYMMDDHH) to datetime index
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y%m%d%H")
    df = df.set_index("timestamp")

    # Resample to hourly, interpolate if needed
    df = df.resample("h").mean().interpolate()

    return df


def train_ar_model(data_path, lags=24, out_path=None):
    """
    Train an AutoReg model on *full dataset*.
    No evaluation. No split here.
    MLOps: train only.
    """
    df = load_and_prepare(data_path)
    y = df["views"] if "views" in df else df["y"]

    model = AutoReg(y, lags=lags).fit()

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(out_path)

    return model
