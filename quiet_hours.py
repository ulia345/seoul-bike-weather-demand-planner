"""Feature 2: recursively rank demand estimates for up to three upcoming hours."""

from datetime import date

from demand_forecast import predict_demand


def recommend_quiet_hours(bundle: dict, day: date, start_hour: int, end_hour: int,
                          weather: dict, holiday: str, functioning_day: str,
                          rental_count_before_range: float) -> list[tuple[int, float]]:
    candidates = []
    previous_count = rental_count_before_range
    for hour in range(start_hour, end_hour + 1):
        estimate = predict_demand(
            bundle, day, hour, weather, holiday, functioning_day, previous_count
        )
        candidates.append((hour, estimate))
        previous_count = estimate
    return sorted(candidates, key=lambda item: (item[1], item[0]))
