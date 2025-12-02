#!/usr/bin/env bash

mkdir -p data
OUTFILE="data/wikipedia_hourly.csv"

echo "timestamp,views" > "$OUTFILE"

# Fetch last 30 days including today
for i in {30..1}; do
    DAY=$(date -d "-$i day" +"%Y%m%d")
    echo "Fetching: $DAY"

    url="https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/en.wikipedia/all-access/all-agents/hourly/${DAY}00/${DAY}23"
    json=$(curl -s "$url")

    # Check if items exists AND is an array
    has_items=$(echo "$json" | jq '.items | type=="array"' 2>/dev/null)

    if [[ "$has_items" == "true" ]]; then
        echo "$json" | jq -r '.items[] | "\(.timestamp),\(.views)"' >> "$OUTFILE"
    else
        echo "Skipping $DAY — items is null or not an array"
    fi
done

echo "Done! Saved to $OUTFILE"
