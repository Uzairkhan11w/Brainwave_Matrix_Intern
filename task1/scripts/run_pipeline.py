"""End-to-end CLI entrypoint for the Retail Sales & Shelf Analytics pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

TASK1_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = TASK1_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retail_analytics.analysis import compute_sales_analytics
from retail_analytics.data import prepare_train_and_test
from retail_analytics.modeling import run_sales_modeling
from retail_analytics.plots import generate_sales_plots
from retail_analytics.reporting import create_sales_pdf


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Retail Sales & Shelf Analytics pipeline.")
    parser.add_argument("--train", type=Path, default=TASK1_ROOT / "data" / "train.csv")
    parser.add_argument("--test", type=Path, default=TASK1_ROOT / "data" / "test.csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--skip-pdf", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logs_dir = TASK1_ROOT / "logs"
    processed_dir = TASK1_ROOT / "data" / "processed"
    reports_dir = TASK1_ROOT / "reports"
    plots_dir = reports_dir / "eda_plots"
    models_dir = TASK1_ROOT / "models"

    setup_logging(logs_dir / "pipeline.log")
    logging.info("Pipeline started")

    try:
        train_df, test_df, data_meta = prepare_train_and_test(args.train, args.test)
        processed_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(processed_dir / "train_clean.csv", index=False)
        if test_df is not None:
            test_df.to_csv(processed_dir / "test_clean.csv", index=False)
        logging.info(
            "Prepared train (%d rows) and test (%d rows)",
            len(train_df),
            len(test_df) if test_df is not None else 0,
        )

        analytics = compute_sales_analytics(train_df)
        modeling, artifacts = run_sales_modeling(train_df, test_df, models_dir=models_dir, n_splits=args.folds)
        logging.info(
            "Modeling complete | Best=%s | RMSE=%.2f | R2=%.4f",
            modeling["best_model"],
            modeling["benchmarks"][0]["rmse"],
            modeling["benchmarks"][0]["r2"],
        )

        if artifacts["test_predictions"] is not None:
            artifacts["test_predictions"].to_csv(processed_dir / "test_predictions.csv", index=False)

        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "summary.json").write_text(
            json.dumps({"data": data_meta, "analytics": analytics, "modeling": modeling}, indent=2),
            encoding="utf-8",
        )

        plot_paths: dict[str, Path] = {}
        if not args.skip_plots:
            plot_paths = generate_sales_plots(train_df, analytics, modeling, artifacts, plots_dir)
            logging.info("Saved %d figures to %s", len(plot_paths), plots_dir)

        if not args.skip_pdf:
            pdf_path = create_sales_pdf(
                data_meta=data_meta,
                analytics=analytics,
                modeling=modeling,
                plot_paths=plot_paths,
                output_path=reports_dir / "sales_analysis_report.pdf",
            )
            logging.info("Saved PDF report to %s", pdf_path)

        logging.info("Pipeline completed successfully")
        return 0
    except Exception:
        logging.exception("Pipeline failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
