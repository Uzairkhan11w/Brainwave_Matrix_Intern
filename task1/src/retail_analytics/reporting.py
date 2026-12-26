"""Executive PDF report generator using fpdf2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fpdf import FPDF


class _ReportPDF(FPDF):
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(107, 107, 102)
        self.cell(0, 6, "RETAIL SALES & SHELF ANALYTICS", align="L")
        self.ln(7)
        self.set_draw_color(229, 229, 224)
        self.line(14, 15, 196, 15)
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120, 120, 115)
        self.cell(0, 8, f"Brainwave Matrix Solutions  -  Task 1  |  Page {self.page_no()}/{{nb}}", align="C")


def _ensure_space(pdf: _ReportPDF, needed_mm: float) -> None:
    if pdf.get_y() + needed_mm > pdf.page_break_trigger:
        pdf.add_page()


def _section(pdf: _ReportPDF, num: str, title: str, subtitle: str = "") -> None:
    pdf.set_font("Helvetica", "B", 12.5)
    pdf.set_text_color(20, 20, 19)
    pdf.cell(0, 7.5, f"{num}  {title}", new_x="LMARGIN", new_y="NEXT")
    if subtitle:
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(107, 107, 102)
        pdf.multi_cell(0, 4.6, subtitle, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(21, 94, 75)
    pdf.set_line_width(0.55)
    pdf.line(14, pdf.get_y() + 1.5, 36, pdf.get_y() + 1.5)
    pdf.set_line_width(0.2)
    pdf.ln(4.5)


def _figure(pdf: _ReportPDF, num: str, title: str, caption: str, img: Path | None, width_mm: float = 178) -> None:
    _ensure_space(pdf, 95)
    _section(pdf, num, title, caption)
    if img and img.exists():
        pdf.image(str(img), x=(210 - width_mm) / 2, w=width_mm)
        pdf.ln(4)


def _kpis(pdf: _ReportPDF, items: list[tuple[str, str, str]]) -> None:
    gap = 4
    box_w = (182 - gap * (len(items) - 1)) / len(items)
    y0 = pdf.get_y()
    for i, (label, value, sub) in enumerate(items):
        x0 = 14 + i * (box_w + gap)
        pdf.set_fill_color(250, 250, 249)
        pdf.set_draw_color(229, 229, 224)
        pdf.rect(x0, y0, box_w, 22, style="DF")
        pdf.set_xy(x0 + 3.5, y0 + 3)
        pdf.set_font("Helvetica", "B", 6.8)
        pdf.set_text_color(107, 107, 102)
        pdf.cell(box_w - 7, 4, label.upper())
        pdf.set_xy(x0 + 3.5, y0 + 8)
        pdf.set_font("Helvetica", "B", 13.5)
        pdf.set_text_color(21, 94, 75)
        pdf.cell(box_w - 7, 6, value)
        pdf.set_xy(x0 + 3.5, y0 + 15)
        pdf.set_font("Helvetica", "", 7)
        pdf.set_text_color(107, 107, 102)
        pdf.cell(box_w - 7, 4, sub)
    pdf.set_y(y0 + 28)


def create_sales_pdf(
    data_meta: dict[str, Any],
    analytics: dict[str, Any],
    modeling: dict[str, Any],
    plot_paths: dict[str, Path],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = _ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_margins(14, 16, 14)
    pdf.set_auto_page_break(auto=True, margin=16)

    k = analytics["kpis"]
    best = modeling["benchmarks"][0]

    # Page 1: Executive Overview
    pdf.add_page()
    pdf.set_fill_color(21, 94, 75)
    pdf.rect(0, 0, 210, 40, style="F")
    pdf.set_xy(14, 11)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 9.5, "Retail Sales & Shelf Analytics", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(215, 238, 231)
    pdf.cell(0, 6, "Commercial Sales Performance, Pricing Tiers & Demand Forecasting", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 8.3)
    pdf.cell(0, 5, "Brainwave Matrix Solutions  -  Task 1  |  Author: Uzair Javid Khan")

    pdf.set_y(49)
    _kpis(
        pdf,
        [
            ("Total Sales", f"{k['total_sales']/1e6:.2f}M", f"{k['rows']:,} labeled records"),
            ("Avg Sales / SKU", f"{k['mean_sales']:,.0f}", f"Median {k['median_sales']:,.0f}"),
            ("Catalog & Stores", f"{k['unique_skus']:,}", f"{k['unique_outlets']} outlets, 4 formats"),
            ("Best Model R2", f"{best['r2']:.3f}", f"RMSE {best['rmse']:,.1f}  |  5-fold CV"),
        ],
    )

    _section(pdf, "01", "Executive Summary", "Key commercial takeaways across 8,523 sales records and 5,681 holdout SKU-store observations.")
    pdf.set_font("Helvetica", "", 9.4)
    pdf.set_text_color(38, 38, 36)
    summary_lines = [
        f"Store format drives the largest gap in sales velocity: Supermarket Type3 (OUT027) averages 3,694 per SKU compared with 2,316 at Supermarket Type1, 1,996 at Supermarket Type2, and 340 at Grocery Stores (~10.9x span).",
        f"Item MRP is the strongest single numeric driver of revenue (Pearson r = {k['mrp_sales_corr']:.3f}). Products cluster naturally into four distinct price tiers: Budget (<69), Mid (69-136), Premium (136-203), and Luxury (203+).",
        f"All {data_meta['combined_weight_recovered']:,} missing product weights across the combined {data_meta['combined_rows']:,}-row catalog are recovered deterministically from matching ProductIDs across outlets. Zero-visibility shelf placeholders are imputed via SKU x store relative share.",
        f"On 5-fold cross-validation, {best['model']} achieves the lowest error (RMSE {best['rmse']:,.1f}, MAE {best['mae']:,.1f}, R2 = {best['r2']:.3f}), slightly outperforming LightGBM, XGBoost, and Random Forest while providing interpretable per-store price slopes.",
    ]
    for line in summary_lines:
        pdf.set_x(16)
        pdf.multi_cell(178, 5.1, f"-  {line}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.8)

    pdf.ln(2)
    _section(pdf, "02", "Store Format Performance")
    cw = [56, 22, 34, 34, 36]
    pdf.set_fill_color(20, 20, 19)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8.2)
    for w, h in zip(cw, ["Store Format", "Stores", "Total Sales", "Share %", "Avg Sales / SKU"]):
        pdf.cell(w, 6.8, h, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8.2)
    for idx, fmt in enumerate(analytics["formats"]):
        pdf.set_fill_color(250, 250, 249) if idx % 2 == 0 else pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(20, 20, 19)
        vals = [
            fmt["outlet_type"],
            str(fmt["store_count"]),
            f"{fmt['total_sales']:,.0f}",
            f"{fmt['sales_share_pct']:.1f}%",
            f"{fmt['mean_sales']:,.0f}",
        ]
        for w, v in zip(cw, vals):
            pdf.cell(w, 6.4, v, fill=True)
        pdf.ln()

    # Page 2: Outlets & MRP Pricing
    pdf.add_page()
    _figure(pdf, "03", "Outlet Revenue & Unit Velocity", "Supermarket Type3 (OUT027) leads both total sales and per-SKU velocity.", plot_paths.get("sales_by_outlet"), width_mm=180)
    pdf.ln(2)
    _figure(pdf, "04", "MRP Price Tiers & Sales Relationship", "Higher unit prices scale linearly with revenue at slopes set by store format.", plot_paths.get("mrp_sales"), width_mm=180)

    # Page 3: Categories & Correlations
    pdf.add_page()
    _figure(pdf, "05", "Category Revenue Leaderboard", "Fruits & Vegetables and Snack Foods generate the highest combined revenue.", plot_paths.get("categories"), width_mm=158)
    pdf.ln(1)
    _figure(pdf, "06", "Feature Correlations", "MRP exhibits the strongest positive correlation with Outlet Sales.", plot_paths.get("correlation"), width_mm=118)

    # Page 4: Modeling & SHAP
    pdf.add_page()
    _figure(pdf, "07", "5-Fold Cross-Validation Benchmarks", "Comparison across linear, bagging, and gradient-boosted regression models.", plot_paths.get("model_comparison"), width_mm=180)

    _ensure_space(pdf, 55)
    cw_m = [62, 30, 30, 30, 30]
    pdf.set_fill_color(20, 20, 19)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8.2)
    for w, h in zip(cw_m, ["Model", "RMSE", "MAE", "MedAE", "R2"]):
        pdf.cell(w, 6.8, h, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8.2)
    for idx, r in enumerate(modeling["benchmarks"]):
        pdf.set_fill_color(233, 243, 239) if idx == 0 else (pdf.set_fill_color(250, 250, 249) if idx % 2 == 0 else pdf.set_fill_color(255, 255, 255))
        pdf.set_text_color(20, 20, 19)
        for w, v in zip(cw_m, [r["model"], f"{r['rmse']:,.2f}", f"{r['mae']:,.2f}", f"{r['medae']:,.2f}", f"{r['r2']:.4f}"]):
            pdf.cell(w, 6.2, v, fill=True)
        pdf.ln()

    pdf.ln(5)
    _figure(pdf, "08", "SHAP Feature Impact (XGBoost)", "MRP and Grocery Store format dominate predicted outlet sales on held-out records.", plot_paths.get("shap_summary"), width_mm=152)

    pdf.output(str(output_path))
    return output_path
