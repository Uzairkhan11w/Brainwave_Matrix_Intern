"""Data loading, schema normalization, and preprocessing for retail sales records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REFERENCE_YEAR = 2013

COLUMN_ALIASES: dict[str, str] = {
    "item_identifier": "ProductID",
    "productid": "ProductID",
    "product_id": "ProductID",
    "item_weight": "Weight",
    "weight": "Weight",
    "item_fat_content": "FatContent",
    "fatcontent": "FatContent",
    "fat_content": "FatContent",
    "item_visibility": "ProductVisibility",
    "productvisibility": "ProductVisibility",
    "product_visibility": "ProductVisibility",
    "item_type": "ProductType",
    "producttype": "ProductType",
    "product_type": "ProductType",
    "item_mrp": "MRP",
    "mrp": "MRP",
    "outlet_identifier": "OutletID",
    "outletid": "OutletID",
    "outlet_id": "OutletID",
    "outlet_establishment_year": "EstablishmentYear",
    "establishmentyear": "EstablishmentYear",
    "establishment_year": "EstablishmentYear",
    "outlet_size": "OutletSize",
    "outletsize": "OutletSize",
    "outlet_location_type": "LocationType",
    "locationtype": "LocationType",
    "location_type": "LocationType",
    "outlet_type": "OutletType",
    "outlettype": "OutletType",
    "item_outlet_sales": "OutletSales",
    "outlet_sales": "OutletSales",
    "outletsales": "OutletSales",
    "sales": "OutletSales",
}

REQUIRED_COLUMNS = [
    "ProductID",
    "Weight",
    "FatContent",
    "ProductVisibility",
    "ProductType",
    "MRP",
    "OutletID",
    "EstablishmentYear",
    "OutletSize",
    "LocationType",
    "OutletType",
]

FAT_MAP = {
    "low fat": "Low Fat",
    "lf": "Low Fat",
    "regular": "Regular",
    "reg": "Regular",
}

PREFIX_MAP = {
    "FD": "Food",
    "DR": "Drinks",
    "NC": "Non-Consumable",
}

MRP_BAND_EDGES = [0.0, 69.0, 136.0, 203.0, float("inf")]
MRP_BAND_LABELS = ["Budget", "Mid", "Premium", "Luxury"]


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map: dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        if key in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[key]
    return df.rename(columns=rename_map)


def load_dataset(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path, na_values=["NaN", "nan", "NULL", "null", ""])
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path, na_values=["NaN", "nan", "NULL", "null", ""])
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    df = canonicalize_columns(df)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def _clean_frame(
    raw_df: pd.DataFrame,
    reference_df: pd.DataFrame | None = None,
    reference_year: int = REFERENCE_YEAR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = raw_df.copy()
    ref = reference_df.copy() if reference_df is not None else df.copy()

    for col in ("Weight", "ProductVisibility", "MRP", "EstablishmentYear"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        ref[col] = pd.to_numeric(ref[col], errors="coerce")
    if "OutletSales" in df.columns:
        df["OutletSales"] = pd.to_numeric(df["OutletSales"], errors="coerce")

    for frame in (df, ref):
        str_cols = frame.select_dtypes(include=["object", "str", "string", "category"]).columns
        for col in str_cols:
            mask = frame[col].notna()
            frame.loc[mask, col] = frame.loc[mask, col].astype(str).str.strip()

    weight_missing_raw = int(df["Weight"].isna().sum())
    size_missing_raw = int(df["OutletSize"].isna().sum())
    zero_vis_raw = int((df["ProductVisibility"] == 0).sum())

    # Product category derived from ProductID prefix (FD / DR / NC).
    df["ItemCategory"] = df["ProductID"].astype(str).str[:2].str.upper().map(PREFIX_MAP).fillna("Other")

    # Standardize FatContent labels and relabel non-consumables.
    fat_norm = df["FatContent"].astype(str).str.strip().str.lower().map(FAT_MAP)
    df["FatContent"] = fat_norm.fillna(df["FatContent"].astype(str).str.strip())
    df.loc[df["ItemCategory"] == "Non-Consumable", "FatContent"] = "Non-Edible"

    # Recover missing weights from identical ProductID across stores, then ProductType median.
    pid_weight = ref.groupby("ProductID")["Weight"].median()
    type_weight = ref.groupby("ProductType")["Weight"].median()
    global_weight = float(ref["Weight"].median())
    df["WeightWasMissing"] = df["Weight"].isna()
    w_rec = df["Weight"].fillna(df["ProductID"].map(pid_weight))
    weight_recovered_sku = int(weight_missing_raw - w_rec.isna().sum())
    df["Weight"] = w_rec.fillna(df["ProductType"].map(type_weight)).fillna(global_weight)

    # Impute missing OutletSize using OutletType mode.
    ot_modes = (
        ref.dropna(subset=["OutletSize"])
        .groupby("OutletType")["OutletSize"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Small")
        .to_dict()
    )
    fallback_size = ref["OutletSize"].mode().iloc[0] if not ref["OutletSize"].dropna().empty else "Small"
    df["OutletSizeWasMissing"] = df["OutletSize"].isna()
    df["OutletSize"] = df["OutletSize"].fillna(df["OutletType"].map(ot_modes).fillna(fallback_size))

    # Replace zero ProductVisibility values with SKU x store relative share.
    df["VisibilityWasZero"] = df["ProductVisibility"] == 0
    pos = ref.loc[ref["ProductVisibility"] > 0].copy()
    store_mean_vis = pos.groupby("OutletID")["ProductVisibility"].mean().to_dict()
    ot_mean_vis = pos.groupby("OutletType")["ProductVisibility"].mean().to_dict()
    global_vis = float(pos["ProductVisibility"].mean()) if not pos.empty else 0.05

    pos["RelVis"] = pos["ProductVisibility"] / pos["OutletID"].map(store_mean_vis)
    pid_rel = pos.groupby("ProductID")["RelVis"].median().to_dict()
    type_rel = pos.groupby("ProductType")["RelVis"].median().to_dict()

    vis_clean = df["ProductVisibility"].copy()
    for idx in df.index[df["VisibilityWasZero"]]:
        pid = df.at[idx, "ProductID"]
        ptype = df.at[idx, "ProductType"]
        oid = df.at[idx, "OutletID"]
        otype = df.at[idx, "OutletType"]
        scale = store_mean_vis.get(oid, ot_mean_vis.get(otype, global_vis))
        factor = pid_rel.get(pid, type_rel.get(ptype, 1.0))
        vis_clean.at[idx] = float(factor) * float(scale)

    df["ProductVisibilityRaw"] = df["ProductVisibility"]
    df["ProductVisibility"] = vis_clean.round(6)

    # Derived features.
    df["OutletAge"] = (reference_year - df["EstablishmentYear"]).astype(int)
    df["PricePerUnitWeight"] = (df["MRP"] / df["Weight"].clip(lower=0.1)).round(4)
    df["MRPBand"] = pd.cut(
        df["MRP"], bins=MRP_BAND_EDGES, labels=MRP_BAND_LABELS, include_lowest=True
    ).astype(str)

    summary = {
        "rows": int(len(df)),
        "unique_skus": int(df["ProductID"].nunique()),
        "unique_outlets": int(df["OutletID"].nunique()),
        "weight_missing_raw": weight_missing_raw,
        "weight_recovered_by_sku": weight_recovered_sku,
        "weight_missing_remaining": int(df["Weight"].isna().sum()),
        "outlet_size_missing_raw": size_missing_raw,
        "zero_visibility_raw": zero_vis_raw,
        "has_sales": "OutletSales" in df.columns,
    }
    return df, summary


def prepare_train_and_test(
    train_path: str | Path,
    test_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    """Load and clean train (and optional holdout test) records consistently."""
    raw_train = load_dataset(train_path)
    if test_path is not None and Path(test_path).exists():
        raw_test = load_dataset(test_path)
        combined_ref = pd.concat(
            [
                raw_train.drop(columns=["OutletSales"], errors="ignore"),
                raw_test.drop(columns=["OutletSales"], errors="ignore"),
            ],
            ignore_index=True,
        )
        clean_train, train_summary = _clean_frame(raw_train, reference_df=combined_ref)
        clean_test, test_summary = _clean_frame(raw_test, reference_df=combined_ref)
    else:
        clean_train, train_summary = _clean_frame(raw_train)
        clean_test, test_summary = None, None

    meta = {
        "reference_year": REFERENCE_YEAR,
        "train": train_summary,
        "test": test_summary,
        "combined_rows": int(train_summary["rows"] + (test_summary["rows"] if test_summary else 0)),
        "combined_weight_recovered": int(
            train_summary["weight_recovered_by_sku"]
            + (test_summary["weight_recovered_by_sku"] if test_summary else 0)
        ),
    }
    return clean_train, clean_test, meta
