"""Feature 3: compare wet-weather estimates with a no-rain/no-snow baseline."""

from datetime import date

from demand_forecast import predict_demand


def compare_precipitation(bundle: dict, day: date, hour: int, weather: dict,
                          holiday: str, functioning_day: str,
                          rental_count_previous_hour: float) -> dict[str, float | None]:
    baseline_weather = dict(weather, rainfall_mm=0.0, snowfall_cm=0.0)
    baseline = predict_demand(
        bundle, day, hour, baseline_weather, holiday, functioning_day,
        rental_count_previous_hour,
    )
    selected = predict_demand(
        bundle, day, hour, weather, holiday, functioning_day,
        rental_count_previous_hour,
    )
    return {
        "dry_estimate": baseline,
        "weather_estimate": selected,
        "difference": selected - baseline,
        "change_pct": (selected - baseline) / baseline * 100 if baseline != 0 else None,
    }
