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
from sklearn.model_selection import train_test_split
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


def main() -> None:
    raw = load_data()
    x, y = prepare_training_frame(raw)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, shuffle=True
    )

    candidates = {
        "선형 회귀": LinearRegression(),
        "결정 트리 기본": DecisionTreeRegressor(random_state=42),
        "결정 트리 조정": DecisionTreeRegressor(max_depth=14, min_samples_leaf=4, random_state=42),
        "랜덤 포레스트": RandomForestRegressor(
            n_estimators=180, max_depth=18, min_samples_leaf=2, max_features=0.9,
            random_state=42, n_jobs=-1,
        ),
        "그래디언트 부스팅": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=2, loss="huber", random_state=42,
        ),
    }

    results = {}
    best_name = None
    best_estimator = None
    best_accuracy = float("-inf")
    for name, estimator in candidates.items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test).clip(min=0)
        metrics = regression_metrics(y_test, predictions)
        results[name] = metrics
        print(
            f"{name}: WAPE 예측률={metrics['forecast_accuracy_pct']:.2f}%, "
            f"R²={metrics['r2']:.4f}, MAE={metrics['mae']:.1f}, RMSE={metrics['rmse']:.1f}"
        )
        if metrics["forecast_accuracy_pct"] > best_accuracy:
            best_name, best_estimator, best_accuracy = name, clone(estimator), metrics["forecast_accuracy_pct"]

    # A second check tests whether a model trained on earlier dates transfers to later dates.
    dates = pd.to_datetime(raw["Date"], format="%d/%m/%Y")
    ordered_indices = dates.sort_values().index.to_numpy()
    time_cut = int(len(ordered_indices) * 0.8)
    time_train_idx, time_test_idx = ordered_indices[:time_cut], ordered_indices[time_cut:]
    temporal_model = build_pipeline(clone(best_estimator))
    temporal_model.fit(x.loc[time_train_idx], y.loc[time_train_idx])
    temporal_predictions = np.maximum(0, temporal_model.predict(x.loc[time_test_idx]))
    temporal_metrics = regression_metrics(y.loc[time_test_idx], temporal_predictions)
    temporal_metrics.update({
        "train_through": str(dates.loc[time_train_idx[-1]].date()),
        "test_from": str(dates.loc[time_test_idx[0]].date()),
    })
    print(
        "시간순 확인(앞 80% 학습, 뒤 20% 평가): "
        f"WAPE 예측률={temporal_metrics['forecast_accuracy_pct']:.2f}%, "
        f"R²={temporal_metrics['r2']:.4f}, MAE={temporal_metrics['mae']:.1f}, "
        f"RMSE={temporal_metrics['rmse']:.1f}"
    )

    # Refit the selected pipeline on all rows for use in the application.
    final_model = build_pipeline(clone(best_estimator))
    final_model.fit(x, y)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "model_name": best_name,
            "features": FEATURES,
            "metrics": results[best_name],
            "temporal_metrics": temporal_metrics,
            "training_start_date": dates.min().date().isoformat(),
            "training_end_date": dates.max().date().isoformat(),
            "accuracy_definition": "forecast_accuracy_pct = 100 * (1 - WAPE); WAPE = sum(abs(actual - predicted)) / sum(abs(actual))",
            "rubric_threshold_pct": 80,
            "selection_metric": "forecast_accuracy_pct on fixed random 80/20 comparison split",
            "evaluation": "random holdout for model comparison; separate chronological holdout for drift check",
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(
        json.dumps(
            {
                "selected_model": best_name,
                "random_holdout": results,
                "temporal_holdout": temporal_metrics,
                "accuracy_definition": "forecast_accuracy_pct = 100 * (1 - WAPE); WAPE = sum(abs(actual - predicted)) / sum(abs(actual))",
                "rubric_threshold_pct": 80,
                "selection_metric": "forecast_accuracy_pct on fixed random 80/20 comparison split",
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
