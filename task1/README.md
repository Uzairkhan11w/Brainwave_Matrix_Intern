<div align="center">

<h1>Retail Sales &amp; Shelf Analytics</h1>

<p>
  Sales performance, pricing-tier analysis, and demand forecasting across <strong>10 retail outlets</strong> and <strong>1,559 products</strong> (14,204 combined rows).
</p>

<p>
  <a href="https://salesanalytics.pages.dev/">
    <img src="https://img.shields.io/badge/Launch_Live_App-salesanalytics.pages.dev-155e4b?style=for-the-badge&labelColor=0b2e25&logo=cloudflarepages&logoColor=white" alt="Launch Live App" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Training_Rows-8%2C523-155e4b?style=flat-square&labelColor=0b2e25" alt="Training Rows 8,523" />
  <img src="https://img.shields.io/badge/Holdout_Rows-5%2C681-475569?style=flat-square&labelColor=1e293b" alt="Holdout Rows 5,681" />
  <img src="https://img.shields.io/badge/5--Fold_CV_R%C2%B2-0.603-0f766e?style=flat-square&labelColor=064e3b" alt="5-Fold CV R2 0.603" />
  <img src="https://img.shields.io/badge/RMSE-1%2C075.2-b4532a?style=flat-square&labelColor=431407" alt="RMSE 1075.2" />
  <img src="https://img.shields.io/badge/Hosting-Cloudflare_Pages-f97316?style=flat-square&labelColor=7c2d12&logo=cloudflarepages&logoColor=white" alt="Cloudflare Pages" />
  <img src="https://img.shields.io/badge/Tests-3%2F3_passing-10b981?style=flat-square&labelColor=064e3b&logo=pytest&logoColor=white" alt="Tests 3/3 passing" />
</p>

<p>
  <a href="https://salesanalytics.pages.dev/"><strong>Live App</strong></a> &nbsp;/&nbsp;
  <a href="#key-findings">Findings</a> &nbsp;/&nbsp;
  <a href="#forecasting-benchmarks-5-fold-cv">Benchmarks</a> &nbsp;/&nbsp;
  <a href="#visual-summary">Visuals</a> &nbsp;/&nbsp;
  <a href="#web-app-web">Web App</a> &nbsp;/&nbsp;
  <a href="#quickstart">Quickstart</a>
</p>

</div>

---

## Overview

This project analyzes commercial retail sales data (`train.csv` with `8,523` labeled records and `test.csv` with `5,681` holdout records across `10` stores and `4` formats) to understand revenue drivers, compare store performance, and forecast product-level sales.

### Key Findings

- **Store format dominates velocity:** Supermarket Type3 (`OUT027`) averages **`3,694`** sales per SKU compared with **`2,316`** across Supermarket Type1, **`1,996`** at Supermarket Type2, and **`340`** at Grocery Stores.
- **Pricing drives revenue linearly within each store:** Item MRP has the strongest correlation with sales (`r = 0.568`). Products cluster into four distinct price tiers: Budget (`< 69`), Mid (`69–136`), Premium (`136–203`), and Luxury (`203+`).
- **Category leaders:** Fruits and Vegetables (`2.82M`, `15.2%`), Snack Foods (`2.73M`, `14.7%`), and Household (`2.06M`, `11.1%`) generate the largest share of cumulative revenue.
- **Complete feature recovery:** All `2,439` missing product weights across the combined `14,204` rows are recovered from matching `ProductID` entries across outlets; zero-visibility shelf placeholders are imputed using SKU × store relative share.

---

## Forecasting Benchmarks (5-Fold CV)

| Model | RMSE | MAE | MedAE | R² |
| :--- | ---: | ---: | ---: | ---: |
| **Ridge (Outlet × MRP)** | **`1,075.25`** | **`752.70`** | **`497.35`** | **`0.6029`** |
| LightGBM | `1,078.65` | `755.30` | `502.13` | `0.6004` |
| XGBoost | `1,079.94` | `756.22` | `498.61` | `0.5995` |
| Random Forest | `1,080.55` | `755.19` | `500.56` | `0.5990` |
| Ridge Regression | `1,115.20` | `807.81` | `583.15` | `0.5729` |
| Mean Baseline | `1,707.01` | `1,346.94` | `1,198.88` | `-0.0007` |

Giving Ridge regression an individual price slope per store matches the underlying retail economics, slightly outperforming tree ensembles while staying compact enough for instant browser-side inference (exact Python ↔ TypeScript parity within `5e-5`).

---

## Visual Summary

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./reports/eda_plots/sales_by_outlet.png" alt="Sales by Outlet" width="100%" /><br />
      <sub>Total revenue and average SKU sales per outlet</sub>
    </td>
    <td width="50%" align="center">
      <img src="./reports/eda_plots/mrp_sales_relationship.png" alt="MRP Price Tiers and Sales" width="100%" /><br />
      <sub>MRP price tiers and sales relationship</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./reports/eda_plots/model_comparison.png" alt="5-Fold CV Model Comparison" width="100%" /><br />
      <sub>5-fold cross-validation RMSE and R²</sub>
    </td>
    <td width="50%" align="center">
      <img src="./reports/eda_plots/shap_summary.png" alt="SHAP Feature Impact" width="100%" /><br />
      <sub>SHAP feature impact on held-out records (XGBoost)</sub>
    </td>
  </tr>
</table>

📄 **[Download Executive PDF Report (`reports/sales_analysis_report.pdf`)](./reports/sales_analysis_report.pdf)**

---

## Web App (`web/`)

A static React + TypeScript + Recharts application with light/dark themes and zero backend dependencies:

- **Overview:** Headline revenue, store-format velocity, clickable outlet chart, MRP price-tier distribution, and category leaderboard.
- **Stores:** Sortable 10-store comparison table, head-to-head store comparison by price tier, and cross-store SKU sales lookup.
- **Catalog:** Interactive filtering across all `8,523` training rows, MRP vs. sales scatter plot, sortable table, and CSV export.
- **Forecast:** Live sales estimator with calibrated 80% prediction intervals per store, term contribution breakdown, model benchmarks, and SHAP drivers.
- **Batch CSV:** Client-side CSV scoring (including a one-click holdout `test.csv` button for `5,681` rows) with downloadable predictions.

---

## Structure

```text
task1/
├── data/
│   ├── train.csv                  # 8,523 labeled sales records
│   ├── test.csv                   # 5,681 holdout records
│   └── processed/                 # Cleaned CSVs & test_predictions.csv
├── src/retail_analytics/          # data, analysis, modeling, plots, reporting
├── scripts/
│   ├── run_pipeline.py            # End-to-end training & reporting CLI
│   └── export_web_data.py         # Static JSON exporter for web/
├── models/                        # sales_model.json, sales_ridge.joblib, sales_xgb.ubj
├── reports/                       # sales_analysis_report.pdf, summary.json, 6 PNGs
├── tests/                         # pytest unit tests
├── web/                           # Static React + Vite + Recharts app
├── main.py
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### Python pipeline & tests

```bash
cd task1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py
python scripts/export_web_data.py
pytest -v
```

### Web app

```bash
cd task1/web
npm install
npm run dev
```

For Cloudflare Pages: set Root Directory to `task1/web`, Build Command to `npm run build`, and Output Directory to `dist`.

---

## Author

**Uzair Javid Khan**  
Data Science Intern at Brainwave Matrix Solutions  
B.Sc. (Hons./Research) in Statistics — Abdul Ahad Azad Memorial Degree College, Bemina, Cluster University Srinagar  
[Connect on LinkedIn](https://www.linkedin.com/in/uzairkhan11w/)
