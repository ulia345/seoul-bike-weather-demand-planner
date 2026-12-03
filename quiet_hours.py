"""Feature 2: rank candidate departure hours by predicted system demand."""

from datetime import date

from demand_forecast import predict_demand


def recommend_quiet_hours(bundle: dict, day: date, start_hour: int, end_hour: int,
                          weather: dict, holiday: str, functioning_day: str) -> list[tuple[int, float]]:
    candidates = [
        (hour, predict_demand(bundle, day, hour, weather, holiday, functioning_day))
        for hour in range(start_hour, end_hour + 1)
    ]
    return sorted(candidates, key=lambda item: (item[1], item[0]))
