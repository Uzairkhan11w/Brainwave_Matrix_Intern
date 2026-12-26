"""Unit tests for executive PDF generation."""

from __future__ import annotations

from pathlib import Path

from retail_analytics.analysis import compute_sales_analytics
from retail_analytics.data import prepare_train_and_test
from retail_analytics.modeling import run_sales_modeling
from retail_analytics.reporting import create_sales_pdf

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_pdf_report_generates_valid_file(tmp_path: Path) -> None:
    train_df, _, meta = prepare_train_and_test(DATA_DIR / "train.csv")
    analytics = compute_sales_analytics(train_df)
    modeling, _ = run_sales_modeling(train_df, None, models_dir=tmp_path / "models", n_splits=3)

    out = create_sales_pdf(meta, analytics, modeling, {}, tmp_path / "report.pdf")
    assert out.exists()
    assert out.stat().st_size > 4000
    assert out.read_bytes()[:4] == b"%PDF"
