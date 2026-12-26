"""Publication figures for Retail Sales & Shelf Analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

PALETTE = {
    "bg": "#FAFAF9",
    "ink": "#141413",
    "muted": "#6B6B66",
    "grid": "#E5E5E0",
    "pine": "#155E4B",
    "pine_soft": "#2F856D",
    "clay": "#B4532A",
    "slate": "#64748B",
}


def _apply_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": PALETTE["grid"],
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 11,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.65,
            "text.color": PALETTE["ink"],
            "font.family": "DejaVu Sans",
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
            "savefig.facecolor": PALETTE["bg"],
        }
    )


def generate_sales_plots(
    train_df: pd.DataFrame,
    analytics: dict[str, Any],
    modeling: dict[str, Any],
    artifacts: dict[str, Any],
    out_dir: Path,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()
    paths: dict[str, Path] = {}

    # 1. Sales by Outlet (total & average)
    out_df = pd.DataFrame(analytics["outlets"]).sort_values("total_sales", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    colors = [PALETTE["clay"] if t == "Grocery Store" else PALETTE["pine"] for t in out_df["outlet_type"]]
    axes[0].barh(out_df["outlet_id"], out_df["total_sales"] / 1e6, color=colors, height=0.66)
    for _, row in out_df.iterrows():
        axes[0].text(row["total_sales"] / 1e6 + 0.06, row["outlet_id"], f"{row['total_sales']/1e6:.2f}M", va="center", fontsize=8.2)
    axes[0].set_title("Total Sales by Outlet (Millions)", loc="left")
    axes[0].set_xlabel("Outlet Sales")
    axes[0].set_xlim(0, out_df["total_sales"].max() / 1e6 + 0.65)

    out_avg = out_df.sort_values("mean_sales", ascending=True)
    colors_a = [PALETTE["clay"] if t == "Grocery Store" else PALETTE["pine_soft"] for t in out_avg["outlet_type"]]
    axes[1].barh(out_avg["outlet_id"], out_avg["mean_sales"], color=colors_a, height=0.66)
    for _, row in out_avg.iterrows():
        axes[1].text(row["mean_sales"] + 60, row["outlet_id"], f"{row['mean_sales']:,.0f}", va="center", fontsize=8.2)
    axes[1].set_title("Average Sales per SKU by Outlet", loc="left")
    axes[1].set_xlabel("Mean Sales")
    axes[1].set_xlim(0, out_avg["mean_sales"].max() + 650)
    for ax in axes:
        sns.despine(ax=ax)
    fig.subplots_adjust(wspace=0.30)
    p1 = out_dir / "sales_by_outlet.png"
    fig.savefig(p1)
    plt.close(fig)
    paths["sales_by_outlet"] = p1

    # 2. MRP Price Bands & Sales Relationship
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    bins_df = pd.DataFrame(analytics["mrp_bins"])
    band_colors = {"Budget": "#94A3B8", "Mid": "#2F856D", "Premium": "#155E4B", "Luxury": "#B4532A"}
    axes[0].bar(bins_df["start"] + 2.5, bins_df["count"], width=4.4, color=[band_colors[b] for b in bins_df["band"]], edgecolor="white", linewidth=0.4)
    axes[0].set_title("Product Count Across MRP Price Tiers", loc="left")
    axes[0].set_xlabel("Item MRP")
    axes[0].set_ylabel("SKU-Outlet Records")

    sample = train_df.sample(min(2200, len(train_df)), random_state=42)
    is_groc = sample["OutletType"] == "Grocery Store"
    axes[1].scatter(sample.loc[~is_groc, "MRP"], sample.loc[~is_groc, "OutletSales"], s=10, alpha=0.28, color=PALETTE["pine"], label="Supermarket")
    axes[1].scatter(sample.loc[is_groc, "MRP"], sample.loc[is_groc, "OutletSales"], s=12, alpha=0.55, color=PALETTE["clay"], label="Grocery Store")
    axes[1].set_title("MRP vs. Outlet Sales (Sampled)", loc="left")
    axes[1].set_xlabel("Item MRP")
    axes[1].set_ylabel("Outlet Sales")
    axes[1].legend(frameon=True, facecolor="white", edgecolor=PALETTE["grid"], fontsize=8.5)
    for ax in axes:
        sns.despine(ax=ax)
    fig.subplots_adjust(wspace=0.28)
    p2 = out_dir / "mrp_sales_relationship.png"
    fig.savefig(p2)
    plt.close(fig)
    paths["mrp_sales"] = p2

    # 3. Category Revenue Leaderboard
    cat_df = pd.DataFrame(analytics["categories"]).sort_values("total_sales", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.barh(cat_df["product_type"], cat_df["total_sales"] / 1e6, color=PALETTE["pine"], height=0.66)
    for _, row in cat_df.iterrows():
        ax.text(
            row["total_sales"] / 1e6 + 0.04,
            row["product_type"],
            f"{row['total_sales']/1e6:.2f}M  ({row['sales_share_pct']:.1f}%)",
            va="center",
            fontsize=8.2,
            color=PALETTE["muted"],
        )
    ax.set_title("Total Sales by Product Category", loc="left")
    ax.set_xlabel("Total Sales (Millions)")
    ax.set_xlim(0, cat_df["total_sales"].max() / 1e6 + 0.62)
    sns.despine(ax=ax)
    p3 = out_dir / "sales_by_category.png"
    fig.savefig(p3)
    plt.close(fig)
    paths["categories"] = p3

    # 4. Clean Correlation Heatmap
    cols = analytics["correlations"]["columns"]
    mat = pd.DataFrame(analytics["correlations"]["pearson"]).loc[cols, cols]
    labels = {
        "MRP": "Item MRP",
        "ProductVisibility": "Shelf Visibility",
        "Weight": "Weight",
        "PricePerUnitWeight": "Price / Wt",
        "OutletAge": "Outlet Age",
        "OutletSales": "Outlet Sales",
    }
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
    sns.heatmap(
        mat,
        mask=mask,
        annot=True,
        fmt=".3f",
        cmap=sns.diverging_palette(20, 165, as_cmap=True),
        vmin=-1,
        vmax=1,
        center=0,
        xticklabels=[labels.get(c, c) for c in cols],
        yticklabels=[labels.get(c, c) for c in cols],
        linewidths=1.0,
        linecolor="#FFFFFF",
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlations (Pearson r)", loc="left")
    ax.tick_params(axis="x", rotation=22)
    p4 = out_dir / "correlation_heatmap.png"
    fig.savefig(p4)
    plt.close(fig)
    paths["correlation"] = p4

    # 5. Model Comparison (5-Fold CV RMSE & R2)
    bm = pd.DataFrame(modeling["benchmarks"]).sort_values("rmse", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    cols_m = [PALETTE["slate"] if m == "Mean Baseline" else PALETTE["pine"] if m == modeling["best_model"] else PALETTE["pine_soft"] for m in bm["model"]]
    axes[0].barh(bm["model"], bm["rmse"], color=cols_m, height=0.6)
    for _, row in bm.iterrows():
        axes[0].text(row["rmse"] + 25, row["model"], f"{row['rmse']:,.1f}", va="center", fontsize=8.3, fontweight="bold")
    axes[0].set_title("5-Fold CV RMSE (Lower Is Better)", loc="left")
    axes[0].set_xlim(0, bm["rmse"].max() + 280)

    axes[1].barh(bm["model"], bm["r2"], color=cols_m, height=0.6)
    axes[1].axvline(0, color=PALETTE["ink"], linewidth=0.8)
    for _, row in bm.iterrows():
        axes[1].text(max(row["r2"], 0) + 0.015, row["model"], f"{row['r2']:.3f}", va="center", fontsize=8.3, fontweight="bold")
    axes[1].set_title("5-Fold CV R² (Higher Is Better)", loc="left")
    axes[1].set_xlim(-0.06, 0.78)
    for ax in axes:
        sns.despine(ax=ax)
    fig.subplots_adjust(wspace=0.45)
    p5 = out_dir / "model_comparison.png"
    fig.savefig(p5)
    plt.close(fig)
    paths["model_comparison"] = p5

    # 6. SHAP Summary Plot (held-out fold, XGBoost)
    fig = plt.figure(figsize=(9.5, 5.4))
    shap.summary_plot(
        artifacts["shap_values"],
        artifacts["shap_X_df"],
        max_display=12,
        show=False,
        plot_size=None,
    )
    plt.gca().set_title("SHAP Feature Impact on Outlet Sales (XGBoost, Held-Out Fold)", loc="left", pad=12)
    p6 = out_dir / "shap_summary.png"
    fig.savefig(p6)
    plt.close(fig)
    paths["shap_summary"] = p6

    return paths
