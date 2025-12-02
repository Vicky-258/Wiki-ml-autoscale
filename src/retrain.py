# src/retrain.py

import json
from pathlib import Path
from datetime import datetime, UTC
from sklearn.metrics import mean_absolute_error
from src.train import load_and_prepare, train_ar_model

def retrain(data_path="data/wikipedia_hourly.csv", lags=24, out_dir="models"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Timestamp for versioned model name
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    model_name = f"model-{ts}.joblib"
    metrics_name = f"metrics-{ts}.json"

    model_path = out / model_name
    metrics_path = out / metrics_name

    # --------------------------
    # STEP 1: Load & prepare full dataset
    # --------------------------
    df = load_and_prepare(data_path)
    y = df["views"]         # <-- updated from 'y'

    # Hold out last 48 hours
    test_size = 48
    train_series = y[:-test_size]
    test_series = y[-test_size:]

    # --------------------------
    # STEP 2: Train on full data
    # --------------------------
    model = train_ar_model(data_path, lags=lags, out_path=str(model_path))

    # --------------------------
    # STEP 3: Evaluate by rolling 1-step ahead
    # --------------------------
    preds = []

    for t in range(len(test_series)):
        start = len(train_series) + t
        yhat = model.predict(start=start, end=start)

        try:
            pred = float(yhat.iloc[0])
        except:
            pred = float(yhat)

        preds.append(pred)

    mae = mean_absolute_error(test_series, preds)

    # --------------------------
    # STEP 4: Save metrics
    # --------------------------
    metrics = {
        "timestamp": ts,
        "model_file": model_name,
        "mae": float(mae),
        "train_points": len(train_series),
        "test_points": len(test_series),
        "lags": lags,
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save "latest" pointer
    with open(out / "latest.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Model saved to:", model_path)
    print("Metrics saved to:", metrics_path)
    return metrics


if __name__ == "__main__":
    metrics = retrain()
    from src.promote import promote_model
    promote_model()

