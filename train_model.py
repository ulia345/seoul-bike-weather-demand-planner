"""Train and compare regression models for hourly Seoul bike demand."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, prepare_training_frame

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ZIP_PATH = DATA_DIR / "seoul_bike.zip"
CSV_PATH = DATA_DIR / "SeoulBikeData.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "bike_demand_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "model_metrics.json"


def load_data() -> pd.DataFrame:
    if not CSV_PATH.exists():
        if not ZIP_PATH.exists():
            raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extract("SeoulBikeData.csv", DATA_DIR)
    return pd.read_csv(CSV_PATH, encoding="cp1252")


def build_pipeline(estimator) -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def regression_metrics(actual, predicted) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    wape = float(np.abs(actual - predicted).sum() / np.abs(actual).sum())
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "wape": wape,
        "forecast_accuracy_pct": float((1 - wape) * 100),
    }


def recursive_horizon_metrics(model, x_test, y_all, holdout_start: int,
                              horizon_hours: int) -> dict[str, float]:
    """Score short recursive forecasts, holding entered weather constant per block."""
    weather_columns = [
        "temperature_c", "humidity_pct", "wind_speed_mps", "visibility_10m",
        "dew_point_c", "solar_radiation_mj", "rainfall_mm", "snowfall_cm",
    ]
    predictions = np.zeros(len(x_test), dtype=float)
    for offset in range(horizon_hours):
        indices = np.arange(offset, len(x_test), horizon_hours)
        if not len(indices):
            continue
        block_starts = indices - offset
        rows = x_test.iloc[indices].copy()
        weather = x_test.iloc[block_starts][weather_columns].to_numpy()
        rows.loc[:, weather_columns] = weather
        if offset == 0:
            previous_counts = y_all.iloc[holdout_start + indices - 1].to_numpy()
        else:
            previous_counts = predictions[indices - 1]
        rows.loc[:, "rental_count_previous_hour"] = previous_counts
        predictions[indices] = np.maximum(0, model.predict(rows))
    return regression_metrics(y_all.iloc[holdout_start:], predictions)


def main() -> None:
    raw = load_data()
    x, y = prepare_training_frame(raw)
    x = x.reset_index(drop=True)
    y = y.reset_index(drop=True)
    timestamps = (
        pd.to_datetime(raw["Date"], format="%d/%m/%Y")
        + pd.to_timedelta(raw["Hour"], unit="h")
    ).sort_values(kind="stable").iloc[1:].reset_index(drop=True)
    holdout_start = int(len(x) * 0.8)
    x_development, y_development = x.iloc[:holdout_start], y.iloc[:holdout_start]
    x_test, y_test = x.iloc[holdout_start:], y.iloc[holdout_start:]

    candidates = {
        "선형 회귀": LinearRegression(),
        "결정 트리 기본": DecisionTreeRegressor(random_state=42),
        "결정 트리 조정": DecisionTreeRegressor(max_depth=14, min_samples_leaf=4, random_state=42),
        "랜덤 포레스트": RandomForestRegressor(
            n_estimators=220, max_depth=24, min_samples_leaf=2, max_features=0.9,
            random_state=42, n_jobs=-1,
        ),
        "그래디언트 부스팅": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=2, loss="huber", random_state=42,
        ),
    }

    cv = TimeSeriesSplit(n_splits=3)
    results = {}
    best_name = None
    best_estimator = None
    best_wape = float("inf")
    for name, estimator in candidates.items():
        fold_metrics = []
        for train_indices, validation_indices in cv.split(x_development):
            pipeline = build_pipeline(clone(estimator))
            pipeline.fit(
                x_development.iloc[train_indices],
                y_development.iloc[train_indices],
            )
            predictions = np.maximum(
                0,
                pipeline.predict(x_development.iloc[validation_indices]),
            )
            fold_metrics.append(
                regression_metrics(y_development.iloc[validation_indices], predictions)
            )
        mean_wape = float(np.mean([item["wape"] for item in fold_metrics]))
        results[name] = {
            "fold_wape": [item["wape"] for item in fold_metrics],
            "mean_wape": mean_wape,
            "mean_forecast_accuracy_pct": float((1 - mean_wape) * 100),
        }
        print(
            f"{name}: 과거 날짜순 검증 평균 WAPE 예측률="
            f"{results[name]['mean_forecast_accuracy_pct']:.2f}% "
            f"(평균 WAPE={mean_wape:.4f})"
        )
        if mean_wape < best_wape:
            best_name, best_estimator, best_wape = name, clone(estimator), mean_wape

    temporal_model = build_pipeline(clone(best_estimator))
    temporal_model.fit(x_development, y_development)
    temporal_predictions = np.maximum(0, temporal_model.predict(x_test))
    temporal_metrics = regression_metrics(y_test, temporal_predictions)
    temporal_metrics.update({
        "train_through": str(timestamps.iloc[holdout_start - 1]),
        "test_from": str(timestamps.iloc[holdout_start]),
        "test_through": str(timestamps.iloc[-1]),
        "test_rows": int(len(y_test)),
        "forecast_horizon_hours": 1,
        "evaluation_protocol": "rolling one-hour-ahead; previous hour actual demand is supplied for each prediction",
    })
    three_hour_metrics = recursive_horizon_metrics(
        temporal_model, x_test, y, holdout_start, horizon_hours=3
    )
    three_hour_metrics.update({
        "forecast_horizon_hours": 3,
        "weather_assumption": "weather entered at the start of each three-hour window is held constant",
        "evaluation_protocol": "recursive three-hour forecast; actual demand seeds each non-overlapping window and predicted demand feeds later hours",
    })
    print(
        "날짜순 최종 평가(앞 80% 학습, 뒤 20%, 다음 1시간 예측): "
        f"WAPE 예측률={temporal_metrics['forecast_accuracy_pct']:.2f}%, "
        f"R²={temporal_metrics['r2']:.4f}, MAE={temporal_metrics['mae']:.1f}, "
        f"RMSE={temporal_metrics['rmse']:.1f}"
    )
    print(
        "날짜순 3시간 재귀 평가(창별 날씨 고정): "
        f"WAPE 예측률={three_hour_metrics['forecast_accuracy_pct']:.2f}%, "
        f"R²={three_hour_metrics['r2']:.4f}, MAE={three_hour_metrics['mae']:.1f}, "
        f"RMSE={three_hour_metrics['rmse']:.1f}"
    )

    # Refit on all rows after the final chronological holdout has been recorded.
    final_model = build_pipeline(clone(best_estimator))
    final_model.fit(x, y)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_name,
            "features": FEATURES,
            "metrics": temporal_metrics,
            "temporal_cv": results,
            "temporal_metrics": temporal_metrics,
            "three_hour_metrics": three_hour_metrics,
            "training_start_date": timestamps.min().date().isoformat(),
            "training_end_date": timestamps.max().date().isoformat(),
            "accuracy_definition": "forecast_accuracy_pct = 100 * (1 - WAPE); WAPE = sum(abs(actual - predicted)) / sum(abs(actual))",
            "rubric_threshold_pct": 80,
            "selection_metric": "mean WAPE across three expanding-window time-series validation folds in the first 80%",
            "evaluation": "chronological final 20% rolling one-hour-ahead holdout; previous hour actual demand supplied",
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(
        json.dumps(
            {
                "selected_model": best_name,
                "temporal_cv": results,
                "chronological_holdout": temporal_metrics,
                "three_hour_recursive_holdout": three_hour_metrics,
                "accuracy_definition": "forecast_accuracy_pct = 100 * (1 - WAPE); WAPE = sum(abs(actual - predicted)) / sum(abs(actual))",
                "rubric_threshold_pct": 80,
                "selection_metric": "mean WAPE across three expanding-window time-series validation folds in the first 80%",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n선택 모델: {best_name}")
    print(f"모델 저장: {MODEL_PATH}")
    print(f"평가 결과 저장: {METRICS_PATH}")


if __name__ == "__main__":
    main()
