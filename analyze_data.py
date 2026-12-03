"""Explore the UCI dataset and save summary statistics."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "SeoulBikeData.csv"
ZIP_PATH = DATA_DIR / "seoul_bike.zip"
OUTPUT_DIR = BASE_DIR / "analysis"


def main() -> None:
    if not CSV_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extract("SeoulBikeData.csv", DATA_DIR)
    data = pd.read_csv(CSV_PATH, encoding="cp1252")
    data["parsed_date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")
    target = data["Rented Bike Count"]
    hourly = data.groupby("Hour")["Rented Bike Count"].mean().round(1)
    seasonal = data.groupby("Seasons")["Rented Bike Count"].mean().reindex(
        ["Spring", "Summer", "Autumn", "Winter"]
    ).round(1)

    summary = {
        "rows": int(len(data)),
        "missing_cells": int(data.isna().sum().sum()),
        "start_date": str(data["parsed_date"].min().date()),
        "end_date": str(data["parsed_date"].max().date()),
        "rental_mean": round(float(target.mean()), 1),
        "rental_median": round(float(target.median()), 1),
        "rental_min": int(target.min()),
        "rental_max": int(target.max()),
        "non_functioning_rows": int((data["Functioning Day"] == "No").sum()),
        "hourly_mean": {str(k): float(v) for k, v in hourly.items()},
        "seasonal_mean": {str(k): float(v) for k, v in seasonal.items()},
        "temperature_correlation": round(float(data["Temperature(°C)"].corr(target)), 3),
        "rainfall_correlation": round(float(data["Rainfall(mm)"].corr(target)), 3),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n요약 저장 위치: {OUTPUT_DIR / 'data_summary.json'}")


if __name__ == "__main__":
    main()
