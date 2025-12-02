# src/preprocess.py

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def preprocess_and_plot(
    in_path="data/wikipedia_hourly.csv",
    out_plot="data/ts_plot.png"
):
    # Load
    p = Path(in_path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found at {in_path}")

    df = pd.read_csv(in_path)

    # Convert timestamp like 2025110100 → datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'], format="%Y%m%d%H")

    # Sort by time
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Rename for convenience
    df = df.rename(columns={"views": "y"})

    # Set index
    df = df.set_index("timestamp")

    # Ensure hourly frequency (fills gaps!)
    df = df.resample("H").mean().interpolate()

    # Print range
    print("Data range:", df.index.min(), "to", df.index.max())
    print("Total hours:", len(df))

    # Plot
    plt.figure(figsize=(12, 4))
    df["y"].plot(title="Wikipedia hourly traffic")
    plt.tight_layout()
    plt.savefig(out_plot)

    print(f"Saved plot to: {out_plot}")

    return df

if __name__ == "__main__":
    preprocess_and_plot()
