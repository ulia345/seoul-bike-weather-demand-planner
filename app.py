"""CLI: forecast demand, find a quieter hour, and compare wet-weather impact."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib

from demand_forecast import predict_demand
from quiet_hours import recommend_quiet_hours
from weather_effect import compare_precipitation

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "bike_demand_model.joblib"


def ask_number(prompt: str, low: float, high: float, default: float | None = None) -> float:
    while True:
        suffix = f" [{default}]" if default is not None else ""
        raw = input(f"{prompt}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            value = float(raw)
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print(f"{low}~{high} 범위의 숫자를 입력해 주세요.")


def ask_integer(prompt: str, low: int, high: int) -> int:
    while True:
        raw = input(f"{prompt}: ").strip()
        try:
            value = int(raw)
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print(f"{low}~{high} 사이의 정수로 입력해 주세요.")


def ask_hour_range() -> tuple[int, int]:
    while True:
        start = ask_integer("비교 시작 시간 (0~23)", 0, 23)
        end = ask_integer("비교 종료 시간 (0~23)", 0, 23)
        if start > end:
            print("시작 시간이 종료 시간보다 늦습니다. 올바른 시간 범위를 다시 입력해 주세요.")
        elif end - start > 2:
            print("한산 시간 추천은 연속된 최대 3시간까지만 비교할 수 있습니다.")
        else:
            return start, end


def ask_date() -> date:
    while True:
        raw = input("날짜 (YYYY-MM-DD): ").strip()
        try:
            return date.fromisoformat(raw)
        except ValueError:
            print("예: 2026-06-15 형식으로 입력해 주세요.")


def warn_if_outside_training_period(day: date, bundle: dict) -> None:
    start_date = bundle.get("training_start_date")
    end_date = bundle.get("training_end_date")
    if start_date is None or end_date is None:
        print("모델에 학습 기간 정보가 없습니다. 날짜 범위 확인을 위해 `python train_model.py`로 다시 학습해 주세요.")
        return

    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if day < start or day > end:
        print(
            f"경고: 입력 날짜는 모델 학습 기간 "
            f"({start.isoformat()}~{end.isoformat()}) 밖입니다. 예측은 계속 진행합니다."
        )


def ask_dew_point(temperature_c: float) -> float:
    default = min(7, temperature_c)
    while True:
        dew_point_c = ask_number("이슬점 °C", -30, 30, default)
        if dew_point_c <= temperature_c:
            return dew_point_c
        print("이슬점은 기온보다 높을 수 없습니다. 기온 이하로 입력해 주세요.")


def ask_weather() -> dict:
    print("날씨 입력 (단위에 맞춰 입력, 빈칸은 안내된 기본값 사용)")
    temperature_c = ask_number("기온 °C", -20, 40, 15)
    return {
        "temperature_c": temperature_c,
        "humidity_pct": ask_number("습도 %", 0, 100, 60),
        "wind_speed_mps": ask_number("풍속 m/s", 0, 20, 2),
        "visibility_10m": ask_number("가시거리 10m 단위", 0, 2000, 1000),
        "dew_point_c": ask_dew_point(temperature_c),
        "solar_radiation_mj": ask_number("일사량 MJ/m²", 0, 4, 0.5),
        "rainfall_mm": ask_number("강수량 mm", 0, 100, 0),
        "snowfall_cm": ask_number("적설량 cm", 0, 30, 0),
    }


def ask_calendar_flags() -> tuple[str, str]:
    holiday = "Holiday" if input("공휴일인가요? (y/N): ").strip().lower() == "y" else "No Holiday"
    functioning = "No" if input("따릉이 운영 중단일인가요? (y/N): ").strip().lower() == "y" else "Yes"
    return holiday, functioning


def ask_previous_hour_demand(prompt: str = "직전 1시간의 서울 전체 실제 대여량 (건)") -> int:
    return ask_integer(prompt, 0, 10000)


def show_result(value: float) -> None:
    print(f"예상 대여량: 시간당 약 {value:,.0f}건")
    print("※ 서울 전체 시간별 데이터 기반 추정치이며, 개별 대여소의 자전거 재고를 뜻하지 않습니다.")


def forecast_one(bundle: dict) -> None:
    day = ask_date()
    warn_if_outside_training_period(day, bundle)
    hour = ask_integer("예측할 시간 (0~23)", 0, 23)
    previous_count = ask_previous_hour_demand()
    weather = ask_weather()
    holiday, functioning = ask_calendar_flags()
    show_result(predict_demand(bundle, day, hour, weather, holiday, functioning, previous_count))


def recommend_hour(bundle: dict) -> None:
    day = ask_date()
    warn_if_outside_training_period(day, bundle)
    start, end = ask_hour_range()
    previous_count = ask_previous_hour_demand(
        "비교 시작 시각 바로 전 1시간의 실제 서울 전체 대여량 (건)"
    )
    weather = ask_weather()
    holiday, functioning = ask_calendar_flags()
    ranked = recommend_quiet_hours(
        bundle, day, start, end, weather, holiday, functioning, previous_count
    )
    print("\n직전 실제 대여량으로 시작해 다음 시간을 이어 예측한 저수요 순위")
    for hour, value in ranked[: min(5, len(ranked))]:
        print(f"{hour:02d}시: 약 {value:,.0f}건")
    print("※ 최대 3시간을 재귀적으로 예측합니다. 입력한 한 가지 날씨 조건을 각 시간에 적용합니다.")


def weather_impact(bundle: dict) -> None:
    day = ask_date()
    warn_if_outside_training_period(day, bundle)
    hour = ask_integer("예측할 시간 (0~23)", 0, 23)
    previous_count = ask_previous_hour_demand()
    weather = ask_weather()
    holiday, functioning = ask_calendar_flags()
    comparison = compare_precipitation(
        bundle, day, hour, weather, holiday, functioning, previous_count
    )
    normal_count = comparison["dry_estimate"]
    selected_count = comparison["weather_estimate"]
    delta = comparison["difference"]
    change_pct = comparison["change_pct"]
    direction = "증가" if delta > 0 else "감소" if delta < 0 else "변화 없음"
    print(f"비·눈이 없는 조건의 예상 대여량: 약 {normal_count:,.0f}건")
    print(f"입력한 날씨 조건의 예상 대여량: 약 {selected_count:,.0f}건")
    print(f"모델 추정 차이: 약 {abs(delta):,.0f}건 {direction}")
    if change_pct is None:
        print("예상 대여량 변화율: 기준 예상 대여량이 0건이어서 계산할 수 없습니다.")
    else:
        print(f"예상 대여량 변화율: {change_pct:+.1f}%")
    print("※ 직전 실제 대여량을 고정하고, 다른 조건은 같게 두어 강수량·적설량만 바꾼 다음 1시간 모델 추정입니다.")


def main() -> None:
    if not MODEL_PATH.exists():
        print("학습된 모델이 없습니다. 먼저 `python train_model.py`를 실행해 주세요.")
        return
    bundle = joblib.load(MODEL_PATH)
    metrics = bundle["metrics"]
    print("따릉이 기상 기반 수요 플래너")
    print(
        f"사용 모델: {bundle['model_name']} "
        f"(날짜순 다음 1시간 평가 예측률 {metrics['forecast_accuracy_pct']:.2f}%, "
        f"R² {metrics['r2']:.3f}, MAE {metrics['mae']:.1f}건)"
    )
    cv_result = bundle["temporal_cv"][bundle["model_name"]]
    print(
        f"앞선 날짜 구간 3분할 검증 평균 예측률: "
        f"{cv_result['mean_forecast_accuracy_pct']:.2f}%"
    )
    three_hour = bundle["three_hour_metrics"]
    print(
        f"날짜순 다음 3시간 재귀 평가 예측률: "
        f"{three_hour['forecast_accuracy_pct']:.2f}% "
        "(각 3시간 창의 날씨 고정 가정)"
    )
    print(f"평가 구간: {metrics['test_from']}부터 {metrics['test_through']}까지, {metrics['test_rows']}건")
    print("예측은 다음 1시간 기준이며 직전 1시간 실제 서울 전체 대여량이 필요합니다.")
    print("학습 자료: 2017-12~2018-11 서울 전체 시간별 대여량. 실시간 날씨나 대여소별 재고는 조회하지 않습니다.")
    while True:
        print("\n1. 날짜·시간 수요 예측")
        print("2. 덜 붐빌 시간 찾기")
        print("3. 비·눈에 따른 수요 변화 비교")
        print("0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "1":
            forecast_one(bundle)
        elif choice == "2":
            recommend_hour(bundle)
        elif choice == "3":
            weather_impact(bundle)
        elif choice == "0":
            break
        else:
            print("1, 2, 3 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    main()
