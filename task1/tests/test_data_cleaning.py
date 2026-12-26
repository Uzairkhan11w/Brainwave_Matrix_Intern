"""Unit tests for retail sales data loading and preprocessing."""

from __future__ import annotations

from pathlib import Path

from retail_analytics.data import prepare_train_and_test

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_train_and_test_load_cleanly_without_missing_values() -> None:
    train_df, test_df, meta = prepare_train_and_test(DATA_DIR / "train.csv", DATA_DIR / "test.csv")
    assert test_df is not None
    assert len(train_df) == 8523
    assert len(test_df) == 5681
    assert meta["combined_rows"] == 14204
    assert train_df["OutletID"].nunique() == 10
    assert test_df["OutletID"].nunique() == 10

    for col in ("Weight", "OutletSize", "FatContent", "ProductVisibility", "MRP", "OutletSales"):
        assert train_df[col].isna().sum() == 0
    assert (train_df["ProductVisibility"] > 0).all()
    assert (test_df["ProductVisibility"] > 0).all()
    assert set(train_df["FatContent"].unique()) == {"Low Fat", "Regular", "Non-Edible"}
    assert (train_df.loc[train_df["ProductID"].str.startswith("NC"), "FatContent"] == "Non-Edible").all()
