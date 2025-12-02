# src/fetch_daily.py
import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

DATA_FILE = Path("data/wikipedia_hourly.csv")

def fetch_day(date_str):
    """
    date_str = 'YYYYMMDD'
    Fetch hourly data for that day from the Wikipedia API.
    Returns a pandas DataFrame with columns [timestamp, views]
    """

    url = (
        f"https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/"
        f"en.wikipedia/all-access/all-agents/hourly/"
        f"{date_str}00/{date_str}23"
    )

    print(f"Fetching {date_str} ...")
    r = requests.get(url)
    r.raise_for_status()

    data = r.json()

    records = data.get("items", [])
    rows = []

    for item in records:
        ts = item["timestamp"]   # e.g., "2025120103"
        views = item["views"]

        rows.append([ts, views])

    df = pd.DataFrame(rows, columns=["timestamp", "views"])
    return df


def get_last_date_in_csv():
    if not DATA_FILE.exists():
        return None
    
    df = pd.read_csv(DATA_FILE, dtype={"timestamp": str})
    last_ts = str(df["timestamp"].iloc[-1]).strip()

    if len(last_ts) < 10:
        raise ValueError(f"Invalid timestamp format in CSV: {last_ts}")

    return last_ts[:8]  # YYYYMMDD


def fetch_next_day():
    last_date = get_last_date_in_csv()

    if last_date is None:
        print("No existing data. Run full fetch first.")
        return

    # last date in CSV
    last_dt = datetime.strptime(last_date, "%Y%m%d")

    # next day to fetch
    next_dt = last_dt + timedelta(days=1)
    next_str = next_dt.strftime("%Y%m%d")

    # If next day is in the future, stop
    today_str = datetime.utcnow().strftime("%Y%m%d")
    if next_str >= today_str:
        print("Data is already up to date.")
        return

    # Fetch and append
    new_df = fetch_day(next_str)

    if DATA_FILE.exists():
        old_df = pd.read_csv(DATA_FILE)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(DATA_FILE, index=False)
    print(f"Appended day {next_str} to {DATA_FILE}")


if __name__ == "__main__":
    fetch_next_day()
