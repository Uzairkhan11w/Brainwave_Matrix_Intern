"""Unit tests for sales forecasting models and portable exports."""

from __future__ import annotations

from pathlib import Path

from retail_analytics.data import prepare_train_and_test
from retail_analytics.modeling import run_sales_modeling

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_sales_modeling_exports_artifacts_and_beats_baseline(tmp_path: Path) -> None:
    train_df, test_df, _ = prepare_train_and_test(DATA_DIR / "train.csv", DATA_DIR / "test.csv")
    modeling, artifacts = run_sales_modeling(train_df, test_df, models_dir=tmp_path, n_splits=3)

    baseline = next(r for r in modeling["benchmarks"] if r["model"] == "Mean Baseline")
    best = modeling["benchmarks"][0]
    assert best["rmse"] < baseline["rmse"] - 500
    assert best["r2"] > 0.58

    assert (tmp_path / "sales_model.json").exists()
    assert (tmp_path / "sales_ridge.joblib").exists()
    assert (tmp_path / "sales_xgb.ubj").exists()
    assert artifacts["test_predictions"] is not None
    assert len(artifacts["test_predictions"]) == 5681
    assert (artifacts["test_predictions"]["PredictedSales"] >= 0).all()
