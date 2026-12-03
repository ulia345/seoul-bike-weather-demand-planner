"""Feature creation shared by training and the CLI application."""

from __future__ import annotations

from datetime import date
import math

import pandas as pd

NUMERIC_FEATURES = [
    "hour",
    "rental_count_previous_hour",
    "temperature_c",
    "humidity_pct",
    "wind_speed_mps",
    "visibility_10m",
    "dew_point_c",
    "solar_radiation_mj",
    "rainfall_mm",
    "snowfall_cm",
    "month_sin",
    "month_cos",
    "dayofyear_sin",
    "dayofyear_cos",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]
CATEGORICAL_FEATURES = ["season", "holiday", "functioning_day"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def season_for_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def _derived_row(day: date, hour: int, weather: dict, holiday: str, functioning_day: str,
                 rental_count_previous_hour: float) -> dict:
    day_of_year = day.timetuple().tm_yday
    weekday = day.weekday()
    return {
        "hour": hour,
        "rental_count_previous_hour": rental_count_previous_hour,
        "temperature_c": weather["temperature_c"],
        "humidity_pct": weather["humidity_pct"],
        "wind_speed_mps": weather["wind_speed_mps"],
        "visibility_10m": weather["visibility_10m"],
        "dew_point_c": weather["dew_point_c"],
        "solar_radiation_mj": weather["solar_radiation_mj"],
        "rainfall_mm": weather["rainfall_mm"],
        "snowfall_cm": weather["snowfall_cm"],
        "month_sin": math.sin(2 * math.pi * day.month / 12),
        "month_cos": math.cos(2 * math.pi * day.month / 12),
        "dayofyear_sin": math.sin(2 * math.pi * day_of_year / 365.25),
        "dayofyear_cos": math.cos(2 * math.pi * day_of_year / 365.25),
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "weekday_sin": math.sin(2 * math.pi * weekday / 7),
        "weekday_cos": math.cos(2 * math.pi * weekday / 7),
        "season": season_for_month(day.month),
        "holiday": holiday,
        "functioning_day": functioning_day,
    }


def prepare_training_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Normalize UCI column names and derive calendar features."""
    data = raw.rename(
        columns={
            "Rented Bike Count": "target",
            "Hour": "hour",
            "Temperature(°C)": "temperature_c",
            "Humidity(%)": "humidity_pct",
            "Wind speed (m/s)": "wind_speed_mps",
            "Visibility (10m)": "visibility_10m",
            "Dew point temperature(°C)": "dew_point_c",
            "Solar Radiation (MJ/m2)": "solar_radiation_mj",
            "Rainfall(mm)": "rainfall_mm",
            "Snowfall (cm)": "snowfall_cm",
            "Seasons": "season",
            "Holiday": "holiday",
            "Functioning Day": "functioning_day",
        }
    ).copy()
    dates = pd.to_datetime(data["Date"], format="%d/%m/%Y", errors="raise")
    data["_timestamp"] = dates + pd.to_timedelta(data["hour"], unit="h")
    data = data.sort_values("_timestamp", kind="stable").copy()
    data["rental_count_previous_hour"] = data["target"].shift(1)
    data = data.dropna(subset=["rental_count_previous_hour"])
    dates = data["_timestamp"]
    data["month_sin"] = dates.dt.month.map(lambda x: math.sin(2 * math.pi * x / 12))
    data["month_cos"] = dates.dt.month.map(lambda x: math.cos(2 * math.pi * x / 12))
    data["dayofyear_sin"] = dates.dt.dayofyear.map(lambda x: math.sin(2 * math.pi * x / 365.25))
    data["dayofyear_cos"] = dates.dt.dayofyear.map(lambda x: math.cos(2 * math.pi * x / 365.25))
    data["hour_sin"] = data["hour"].map(lambda x: math.sin(2 * math.pi * x / 24))
    data["hour_cos"] = data["hour"].map(lambda x: math.cos(2 * math.pi * x / 24))
    data["weekday_sin"] = dates.dt.weekday.map(lambda x: math.sin(2 * math.pi * x / 7))
    data["weekday_cos"] = dates.dt.weekday.map(lambda x: math.cos(2 * math.pi * x / 7))
    x = data[FEATURES].copy()
    y = data["target"].astype(float)
    return x, y


def make_input_frame(day: date, hour: int, weather: dict, holiday: str, functioning_day: str,
                     rental_count_previous_hour: float) -> pd.DataFrame:
    row = _derived_row(day, hour, weather, holiday, functioning_day, rental_count_previous_hour)
    return pd.DataFrame([{name: row[name] for name in FEATURES}], columns=FEATURES)
