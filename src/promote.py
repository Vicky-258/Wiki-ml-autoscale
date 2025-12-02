# src/promote.py

import json
from pathlib import Path
from datetime import datetime, UTC, timedelta
import shutil

MODELS_DIR = Path("models")
RETENTION_DAYS = 7


def load_metrics(path):
    with open(path, "r") as f:
        return json.load(f)


def promote_model():
    """
    Compare latest model's metrics with the current production model.
    Promote only if the latest model is >= 1% better (lower MAE).
    """
    latest_path = MODELS_DIR / "latest.json"

    if not latest_path.exists():
        print("No latest.json found — nothing to promote.")
        return

    latest = load_metrics(latest_path)
    new_mae = latest["mae"]
    new_model_file = latest["model_file"]
    new_model_path = MODELS_DIR / new_model_file

    # Load current model metrics (if exists)
    current_metrics_path = MODELS_DIR / "current_metrics.json"
    current_model_path = MODELS_DIR / "current_model.joblib"

    if current_metrics_path.exists():
        current = load_metrics(current_metrics_path)
        old_mae = current["mae"]
    else:
        print("No current model found — promoting first model automatically.")
        old_mae = float("inf")

    print(f"Old MAE: {old_mae}")
    print(f"New MAE: {new_mae}")

    # PROMOTION RULE: new model must be at least 1% better
    threshold = old_mae * 0.99
    print(f"Promotion threshold: {threshold}")

    if new_mae < threshold:
        print("🚀 New model is better! PROMOTING...")
        shutil.copy(new_model_path, current_model_path)

        # Save metrics
        with open(current_metrics_path, "w") as f:
            json.dump(latest, f, indent=2)

        print("Updated current_model.joblib and current_metrics.json")
    else:
        print("❌ New model NOT better. Keeping current model.")

    # ALWAYS perform cleanup
    cleanup_old_models()


def cleanup_old_models():
    """
    Delete model files older than RETENTION_DAYS.
    Keeps only:
    - current_model.joblib
    - current_metrics.json
    - latest.json
    """
    print("\n🧹 Running cleanup...")

    now = datetime.now(UTC)

    for file in MODELS_DIR.iterdir():
        if file.name in ["current_model.joblib", "current_metrics.json", "latest.json"]:
            continue

        # Only delete metrics-* and model-* files
        if not (file.name.startswith("model-") or file.name.startswith("metrics-")):
            continue

        # Extract timestamp from filename
        try:
            ts_str = file.name.split("-")[1].replace(".joblib", "").replace(".json", "")
            ts = datetime.strptime(ts_str, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except:
            continue

        # Check retention
        if now - ts > timedelta(days=RETENTION_DAYS):
            print(f"Deleting old artifact: {file.name}")
            file.unlink()

    print("Cleanup complete.\n")


if __name__ == "__main__":
    promote_model()
