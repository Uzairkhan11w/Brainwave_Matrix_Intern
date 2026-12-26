"""Export compact JSON bundles for the Retail Sales & Shelf Analytics web app."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

TASK1_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = TASK1_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> int:
    processed_dir = TASK1_ROOT / "data" / "processed"
    reports_dir = TASK1_ROOT / "reports"
    models_dir = TASK1_ROOT / "models"
    web_data_dir = TASK1_ROOT / "web" / "public" / "data"
    web_data_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((reports_dir / "summary.json").read_text(encoding="utf-8"))
    model = json.loads((models_dir / "sales_model.json").read_text(encoding="utf-8"))

    bundle = {
        "data": summary["data"],
        "analytics": summary["analytics"],
        "modeling": summary["modeling"],
        "model": model,
    }
    (web_data_dir / "analytics.json").write_text(
        json.dumps(bundle, separators=(",", ":")), encoding="utf-8"
    )

    train_df = pd.read_csv(processed_dir / "train_clean.csv")
    rows = [
        [
            str(r.ProductID),
            round(float(r.Weight), 2),
            str(r.FatContent),
            round(float(r.ProductVisibility), 5),
            str(r.ProductType),
            str(r.ItemCategory),
            round(float(r.MRP), 2),
            str(r.MRPBand),
            str(r.OutletID),
            int(r.EstablishmentYear),
            str(r.OutletSize),
            str(r.LocationType),
            str(r.OutletType),
            round(float(r.OutletSales), 2),
        ]
        for r in train_df.itertuples(index=False)
    ]
    (web_data_dir / "catalog.json").write_text(
        json.dumps({"rows": rows}, separators=(",", ":")), encoding="utf-8"
    )

    # Export compact holdout test set for one-click batch scoring in the web app.
    test_csv = TASK1_ROOT / "data" / "test.csv"
    for old_name in ("sample_test.csv", "sample_test.json"):
        old_p = web_data_dir / old_name
        if old_p.exists():
            old_p.unlink()
    if test_csv.exists():
        te_df = pd.read_csv(test_csv)
        te_rows = [
            [
                str(r.Item_Identifier),
                "" if pd.isna(r.Item_Weight) else round(float(r.Item_Weight), 2),
                str(r.Item_Fat_Content),
                round(float(r.Item_Visibility), 5),
                str(r.Item_Type),
                round(float(r.Item_MRP), 2),
                str(r.Outlet_Identifier),
                "" if pd.isna(r.Outlet_Size) else str(r.Outlet_Size),
                str(r.Outlet_Type),
            ]
            for r in te_df.itertuples(index=False)
        ]
        (web_data_dir / "holdout.json").write_text(
            json.dumps(
                {
                    "file": "test.csv",
                    "fields": [
                        "ProductID",
                        "Weight",
                        "FatContent",
                        "ProductVisibility",
                        "ProductType",
                        "MRP",
                        "OutletID",
                        "OutletSize",
                        "OutletType",
                    ],
                    "rows": te_rows,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

    for fname in ("analytics.json", "catalog.json", "holdout.json"):
        p = web_data_dir / fname
        if p.exists():
            print(f"{fname}: {p.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
