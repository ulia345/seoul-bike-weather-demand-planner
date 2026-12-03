"""Feature 1: estimate total Seoul bike rentals for one hour."""

from datetime import date

from features import make_input_frame


def predict_demand(bundle: dict, day: date, hour: int, weather: dict,
                   holiday: str, functioning_day: str,
                   rental_count_previous_hour: float) -> float:
    row = make_input_frame(day, hour, weather, holiday, functioning_day,
                           rental_count_previous_hour)
    value = float(bundle["model"].predict(row)[0])
    return max(0.0, value)
