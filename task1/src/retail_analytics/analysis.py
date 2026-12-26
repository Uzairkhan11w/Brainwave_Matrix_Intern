"""Exploratory sales analytics across stores, formats, categories, and price tiers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data import MRP_BAND_LABELS


def compute_sales_analytics(train_df: pd.DataFrame) -> dict[str, Any]:
    total_sales = float(train_df["OutletSales"].sum())
    mean_sales = float(train_df["OutletSales"].mean())
    median_sales = float(train_df["OutletSales"].median())
    total_skus = int(train_df["ProductID"].nunique())

    # 1. Outlet summaries
    outlets = []
    for oid, g in train_df.groupby("OutletID"):
        rev = float(g["OutletSales"].sum())
        band_sales = {
            b: round(float(g.loc[g["MRPBand"] == b, "OutletSales"].sum()), 2)
            for b in MRP_BAND_LABELS
        }
        band_avg = {
            b: round(float(g.loc[g["MRPBand"] == b, "OutletSales"].mean()), 2)
            if (g["MRPBand"] == b).any()
            else 0.0
            for b in MRP_BAND_LABELS
        }
        band_counts = {b: int((g["MRPBand"] == b).sum()) for b in MRP_BAND_LABELS}
        outlets.append(
            {
                "outlet_id": str(oid),
                "outlet_type": str(g["OutletType"].iloc[0]),
                "location_type": str(g["LocationType"].iloc[0]),
                "outlet_size": str(g["OutletSize"].iloc[0]),
                "establishment_year": int(g["EstablishmentYear"].iloc[0]),
                "outlet_age": int(g["OutletAge"].iloc[0]),
                "sku_count": int(len(g)),
                "coverage_pct": round(len(g) / total_skus * 100, 1),
                "total_sales": round(rev, 2),
                "sales_share_pct": round(rev / total_sales * 100, 1),
                "mean_sales": round(float(g["OutletSales"].mean()), 2),
                "median_sales": round(float(g["OutletSales"].median()), 2),
                "mean_mrp": round(float(g["MRP"].mean()), 2),
                "mean_visibility": round(float(g["ProductVisibility"].mean()), 5),
                "zero_vis_count": int(g["VisibilityWasZero"].sum()),
                "band_sales": band_sales,
                "band_avg_sales": band_avg,
                "band_counts": band_counts,
            }
        )
    outlets.sort(key=lambda r: r["total_sales"], reverse=True)

    # 2. Store format summaries
    format_order = ["Supermarket Type3", "Supermarket Type1", "Supermarket Type2", "Grocery Store"]
    formats = []
    for fmt in format_order:
        g = train_df.loc[train_df["OutletType"] == fmt]
        if g.empty:
            continue
        rev = float(g["OutletSales"].sum())
        formats.append(
            {
                "outlet_type": fmt,
                "store_count": int(g["OutletID"].nunique()),
                "row_count": int(len(g)),
                "total_sales": round(rev, 2),
                "sales_share_pct": round(rev / total_sales * 100, 1),
                "mean_sales": round(float(g["OutletSales"].mean()), 2),
                "median_sales": round(float(g["OutletSales"].median()), 2),
                "mean_visibility": round(float(g["ProductVisibility"].mean()), 5),
            }
        )

    # 3. Product category (ProductType) leaderboard
    categories = []
    for ptype, g in train_df.groupby("ProductType"):
        rev = float(g["OutletSales"].sum())
        categories.append(
            {
                "product_type": str(ptype),
                "item_category": str(g["ItemCategory"].mode().iloc[0]),
                "row_count": int(len(g)),
                "unique_skus": int(g["ProductID"].nunique()),
                "total_sales": round(rev, 2),
                "sales_share_pct": round(rev / total_sales * 100, 1),
                "mean_sales": round(float(g["OutletSales"].mean()), 2),
                "median_sales": round(float(g["OutletSales"].median()), 2),
                "mean_mrp": round(float(g["MRP"].mean()), 2),
                "mean_weight": round(float(g["Weight"].mean()), 2),
                "mean_visibility": round(float(g["ProductVisibility"].mean()), 5),
            }
        )
    categories.sort(key=lambda r: r["total_sales"], reverse=True)

    # 4. Price band breakdown
    price_bands = []
    for band in MRP_BAND_LABELS:
        g = train_df.loc[train_df["MRPBand"] == band]
        rev = float(g["OutletSales"].sum())
        price_bands.append(
            {
                "band": band,
                "row_count": int(len(g)),
                "row_share_pct": round(len(g) / len(train_df) * 100, 1),
                "min_mrp": round(float(g["MRP"].min()), 2),
                "max_mrp": round(float(g["MRP"].max()), 2),
                "mean_mrp": round(float(g["MRP"].mean()), 2),
                "total_sales": round(rev, 2),
                "sales_share_pct": round(rev / total_sales * 100, 1),
                "mean_sales": round(float(g["OutletSales"].mean()), 2),
            }
        )

    # 5. MRP distribution bins (5-unit width) with avg sales per bin
    edges = np.arange(30, 275, 5)
    mrp_bins = []
    for i in range(len(edges) - 1):
        lo, hi = float(edges[i]), float(edges[i + 1])
        sub = train_df.loc[(train_df["MRP"] >= lo) & (train_df["MRP"] < hi)]
        mid = (lo + hi) / 2
        band = "Budget" if mid < 69 else "Mid" if mid < 136 else "Premium" if mid < 203 else "Luxury"
        mrp_bins.append(
            {
                "start": int(lo),
                "end": int(hi),
                "band": band,
                "count": int(len(sub)),
                "avg_sales": round(float(sub["OutletSales"].mean()), 1) if not sub.empty else 0.0,
                "total_sales": round(float(sub["OutletSales"].sum()), 1),
            }
        )

    # 6. Numeric correlation matrix
    corr_cols = ["MRP", "ProductVisibility", "Weight", "PricePerUnitWeight", "OutletAge", "OutletSales"]
    corr = train_df[corr_cols].corr(method="pearson").round(4)

    # 7. ItemCategory & FatContent breakdown
    fat_summary = []
    for (cat, fat), g in train_df.groupby(["ItemCategory", "FatContent"]):
        fat_summary.append(
            {
                "item_category": str(cat),
                "fat_content": str(fat),
                "count": int(len(g)),
                "mean_sales": round(float(g["OutletSales"].mean()), 2),
                "total_sales": round(float(g["OutletSales"].sum()), 2),
            }
        )

    return {
        "kpis": {
            "rows": int(len(train_df)),
            "unique_skus": total_skus,
            "unique_outlets": int(train_df["OutletID"].nunique()),
            "total_sales": round(total_sales, 2),
            "mean_sales": round(mean_sales, 2),
            "median_sales": round(median_sales, 2),
            "mean_mrp": round(float(train_df["MRP"].mean()), 2),
            "mrp_min": round(float(train_df["MRP"].min()), 2),
            "mrp_max": round(float(train_df["MRP"].max()), 2),
            "mrp_sales_corr": round(float(train_df["MRP"].corr(train_df["OutletSales"])), 3),
        },
        "outlets": outlets,
        "formats": formats,
        "categories": categories,
        "price_bands": price_bands,
        "mrp_bins": mrp_bins,
        "correlations": {
            "columns": corr_cols,
            "pearson": corr.to_dict(),
        },
        "fat_summary": fat_summary,
    }
