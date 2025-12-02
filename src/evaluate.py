# src/evaluate.py

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error
from train import load_and_prepare

def evaluate(model_path="models/ar_model.joblib", data_path="data/wikipedia_hourly.csv"):
    # Load model
    payload = joblib.load(model_path)
    model = payload["model"]
    lags = payload["lags"]

    # Load clean data (uses load_and_prepare from train.py)
    df = load_and_prepare(data_path)
    y = df['y']

    # Train-test split
    test_size = 48
    train = y[:-test_size]
    test = y[-test_size:]

    history = list(train.values)
    predictions = []

    # Rolling one-step predictions
    for t in range(len(test)):
        start = len(train) + t
        yhat = model.predict(start=start, end=start)

        # yhat may be a single-element Series — extract value safely
        if hasattr(yhat, "iloc"):
            yhat_val = float(yhat.iloc[0])
        else:
            yhat_val = float(yhat)

        predictions.append(yhat_val)

        # Append true value for next step prediction
        history.append(float(test.iloc[t]))

    # Evaluation metrics
    mae = mean_absolute_error(test, predictions)
    rmse = np.sqrt(mean_squared_error(test, predictions))

    print("MAE:", mae)
    print("RMSE:", rmse)

    # Plot
    plt.figure(figsize=(12,4))
    plt.plot(test.index, test.values, label="actual")
    plt.plot(test.index, predictions, label="predicted")
    plt.legend()
    plt.tight_layout()
    Path("data").mkdir(exist_ok=True)
    plt.savefig("data/eval_plot.png")
    print("Saved eval plot to data/eval_plot.png")

    return mae, rmse

if __name__ == "__main__":
    evaluate()
