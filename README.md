<div align="center">

<h1>Brainwave Matrix Intern</h1>

<p>
  <strong>End-to-End Data Science, Machine Learning &amp; Browser-Native Analytics Portfolio</strong><br />
  Two production-ready internship projects built during my Data Science Internship at <strong>Brainwave Matrix Solutions</strong> — pairing reproducible Python pipelines with fast, zero-backend React web applications on Cloudflare Pages.
</p>

<p>
  <a href="https://salesanalytics.pages.dev/">
    <img src="https://img.shields.io/badge/Task_1_Live-salesanalytics.pages.dev-155e4b?style=for-the-badge&labelColor=0b2e25&logo=cloudflarepages&logoColor=white" alt="Task 1 Live App" />
  </a>
  &nbsp;&nbsp;
  <a href="https://brainwave-matrix-intern.pages.dev/">
    <img src="https://img.shields.io/badge/Task_2_Live-brainwave--matrix--intern.pages.dev-16a34a?style=for-the-badge&labelColor=052e16&logo=cloudflarepages&logoColor=white" alt="Task 2 Live App" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&labelColor=1e3a5f&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-ML_Pipelines-f7931e?style=flat-square&labelColor=7c2d12&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost_%26_LightGBM-Tabular_ML-0ea5e9?style=flat-square&labelColor=0c4a6e" alt="XGBoost and LightGBM" />
  <img src="https://img.shields.io/badge/RoBERTa_ONNX-Transformers.js_v4-f59e0b?style=flat-square&labelColor=78350f&logo=huggingface&logoColor=white" alt="Transformers.js" />
  <img src="https://img.shields.io/badge/React_19_%2B_TypeScript-Recharts-0d9488?style=flat-square&labelColor=134e4a&logo=react&logoColor=white" alt="React 19" />
  <img src="https://img.shields.io/badge/Hosting-Cloudflare_Pages-f97316?style=flat-square&labelColor=7c2d12&logo=cloudflarepages&logoColor=white" alt="Cloudflare Pages" />
  <img src="https://img.shields.io/badge/Tests-13%2F13_passing-10b981?style=flat-square&labelColor=064e3b&logo=pytest&logoColor=white" alt="Tests 13/13 passing" />
</p>

<p>
  <a href="#featured-projects"><strong>Projects</strong></a> &nbsp;/&nbsp;
  <a href="#at-a-glance">At a Glance</a> &nbsp;/&nbsp;
  <a href="#visual-showcase">Visuals</a> &nbsp;/&nbsp;
  <a href="#repository-structure">Structure</a> &nbsp;/&nbsp;
  <a href="#author">Author</a>
</p>

</div>

---

## Featured Projects

<table>
  <tr>
    <td width="50%" valign="top">
      <div align="center">
        <h3>Task 1 · Retail Sales &amp; Shelf Analytics</h3>
        <img src="./task1/reports/eda_plots/sales_by_outlet.png" alt="Task 1 Sales by Outlet" width="100%" />
        <br /><br />
        <a href="https://salesanalytics.pages.dev/">
          <img src="https://img.shields.io/badge/Live_Demo-salesanalytics.pages.dev-155e4b?style=flat-square&labelColor=0b2e25&logo=cloudflarepages&logoColor=white" alt="Task 1 Live Demo" />
        </a>
        &nbsp;
        <a href="./task1/reports/sales_analysis_report.pdf">
          <img src="https://img.shields.io/badge/PDF_Report-4_Pages-b4532a?style=flat-square&labelColor=431407" alt="PDF Report" />
        </a>
      </div>
      <br />
      Commercial sales intelligence, pricing-tier analysis, and demand forecasting across <strong>14,204 records</strong> (<code>8,523</code> train / <code>5,681</code> holdout), <code>10</code> outlets, and <code>1,559</code> products.
      <ul>
        <li><strong>Best model:</strong> <code>Ridge (Outlet × MRP)</code> — <strong>R² 0.603</strong>, RMSE <code>1,075.2</code> (5-fold CV)</li>
        <li><strong>Key insights:</strong> 4 distinct MRP price tiers, ~10.9× velocity gap across store formats, 100% weight recovery across combined catalog</li>
        <li><strong>Web app:</strong> Overview, Stores comparator, Catalog explorer, live Sales Estimator (80% calibrated range), &amp; client-side Batch CSV scoring</li>
      </ul>
      <div align="center">
        <a href="./task1/README.md"><strong>Read Task 1 Docs →</strong></a>
      </div>
    </td>
    <td width="50%" valign="top">
      <div align="center">
        <h3>Task 2 · Climate Change Sentiment Analysis</h3>
        <img src="./Task2/reports/figures/model_comparison.png" alt="Task 2 Model Comparison" width="100%" />
        <br /><br />
        <a href="https://brainwave-matrix-intern.pages.dev/">
          <img src="https://img.shields.io/badge/Live_Demo-brainwave--matrix--intern.pages.dev-16a34a?style=flat-square&labelColor=052e16&logo=cloudflarepages&logoColor=white" alt="Task 2 Live Demo" />
        </a>
        &nbsp;
        <a href="https://huggingface.co/uzrkhn/climate-sentiment-roberta">
          <img src="https://img.shields.io/badge/Weights-Hugging_Face-f59e0b?style=flat-square&labelColor=78350f&logo=huggingface&logoColor=white" alt="Hugging Face Model" />
        </a>
      </div>
      <br />
      Four-class stance &amp; sentiment classification (<em>Anti, Neutral, Pro, News</em>) across <strong>43,943 tweets</strong> (<code>38,180</code> deduplicated, 2015–2018) with dual browser inference engines.
      <ul>
        <li><strong>Best model:</strong> Fine-tuned <code>Twitter-RoBERTa</code> (INT8 ONNX) — <strong>77.41% Acc</strong>, <strong>73.67% Macro-F1</strong></li>
        <li><strong>Fast engine:</strong> Calibrated <code>word+char</code> TF-IDF LogReg — <code>71.41%</code> Acc, ECE <code>0.0098</code>, <code>&lt;2 ms</code> latency</li>
        <li><strong>Web app:</strong> Live single-tweet Analyzer, Batch CSV scorer (up to 5,000 rows), Dataset temporal trends, &amp; Benchmarks lab</li>
      </ul>
      <div align="center">
        <a href="./Task2/readme.md"><strong>Read Task 2 Docs →</strong></a>
      </div>
    </td>
  </tr>
</table>

---

## At a Glance

| Dimension | Task 1 · Retail Sales &amp; Shelf Analytics | Task 2 · Climate Change Sentiment Analysis |
| :--- | :--- | :--- |
| **Domain** | Tabular ML · Commercial Retail &amp; Pricing | NLP · 4-Class Stance Classification |
| **Dataset** | `14,204` rows (`8,523` train / `5,681` holdout) · `10` stores | `43,943` tweets (`38,180` unique) · 2015–2018 |
| **Top Model** | `Ridge (Outlet × MRP)` *(beats LGBM, XGB, RF)* | Fine-tuned `Twitter-RoBERTa` *(INT8 ONNX)* |
| **Headline Metric** | **R² `0.6029`** · RMSE `1,075.25` · MAE `752.70` | **Acc `77.41%`** · **Macro-F1 `73.67%`** |
| **Explainability** | Held-out SHAP + per-input linear contributions | Inline word-level TF-IDF attributions |
| **Browser Inference** | Exact exported weights (`<1 ms`, zero backend) | TF-IDF (`803 KB` gzip) + RoBERTa WASM (`120 MB`) |
| **Extras** | Automated 4-page PDF + 1-click holdout batch CSV | Hugging Face weights + model card + GPU script |
| **Tests** | `pytest` `3/3` passing | `pytest` `10/10` passing |
| **Live Deployment** | [salesanalytics.pages.dev](https://salesanalytics.pages.dev/) | [brainwave-matrix-intern.pages.dev](https://brainwave-matrix-intern.pages.dev/) |

---

## Visual Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./task1/reports/eda_plots/mrp_sales_relationship.png" alt="MRP Price Tiers vs Outlet Sales" width="100%" /><br />
      <sub><b>Task 1</b> — Four MRP pricing tiers &amp; store-format sales slopes</sub>
    </td>
    <td width="50%" align="center">
      <img src="./Task2/reports/figures/sentiment_trends.png" alt="Climate Sentiment Share Over Time" width="100%" /><br />
      <sub><b>Task 2</b> — Monthly climate sentiment share with volume &amp; events (2015–2018)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./task1/reports/eda_plots/shap_summary.png" alt="Task 1 SHAP Feature Impact" width="100%" /><br />
      <sub><b>Task 1</b> — Held-out SHAP drivers of outlet sales (XGBoost)</sub>
    </td>
    <td width="50%" align="center">
      <img src="./Task2/reports/figures/distinctive_terms.png" alt="Task 2 Distinctive Terms" width="100%" /><br />
      <sub><b>Task 2</b> — Weighted log-odds distinctive terms per stance class</sub>
    </td>
  </tr>
</table>

---

## Repository Structure

```text
Brainwave_Matrix_Intern/
├── task1/                         # Retail Sales & Shelf Analytics
│   ├── data/                      # train.csv (8,523), test.csv (5,681), processed/
│   ├── src/retail_analytics/      # Modular Python package (data, analysis, modeling, plots, reporting)
│   ├── scripts/                   # run_pipeline.py & export_web_data.py
│   ├── models/                    # sales_model.json, sales_ridge.joblib, sales_xgb.ubj
│   ├── reports/                   # sales_analysis_report.pdf, summary.json, 6 PNGs
│   ├── tests/                     # 3/3 passing pytest suite
│   ├── web/                       # React + TypeScript + Recharts app (Cloudflare Pages)
│   └── README.md
│
├── Task2/                         # Climate Change Sentiment Analysis
│   ├── data/                      # twitter_sentiment_data.csv (43,943) & processed/
│   ├── src/climate_sentiment/     # Modular NLP package & parity-verified normalizer
│   ├── scripts/                   # prepare, train, GPU fine-tune, ONNX export & reports
│   ├── models/                    # linear_tfidf.json, lgbm_model.txt, xgb_model.ubj
│   ├── reports/                   # model_card.md, metrics.json, data_audit.json, 7 PNGs
│   ├── tests/                     # 10/10 passing pytest suite
│   ├── web/                       # React + Recharts + Transformers.js app (Cloudflare Pages)
│   └── readme.md
│
└── README.md                      # Portfolio overview (this file)
```

---

## Shared Engineering Principles

- **Zero-backend interactive demos:** Both applications run 100% locally inside the visitor's browser — no servers, API keys, or data uploads required.
- **Python ↔ TypeScript inference parity:** Exported linear/feature pipelines produce matching predictions across Python training and client-side TypeScript inference.
- **Reproducible workflows:** Clean `pyproject.toml` packaging, lean `requirements.txt` manifests, deterministic seeds, and automated `pytest` suites in both projects.
- **Restrained, responsive UI:** Crisp light/dark themes built with React 19, TypeScript, Recharts, and custom CSS — deployed on Cloudflare Pages.

---

<div align="center">

## Author

**Uzair Javid Khan**  
Data Science Intern · **Brainwave Matrix Solutions**  
B.Sc. (Hons./Research) in Statistics · Abdul Ahad Azad Memorial Degree College, Bemina  
Cluster University Srinagar

<p>
  <a href="https://www.linkedin.com/in/uzairkhan11w/">
    <img src="https://img.shields.io/badge/LinkedIn-uzairkhan11w-0a66c2?style=for-the-badge&logo=linkedin&logoColor=white" alt="Connect on LinkedIn" />
  </a>
  &nbsp;
  <a href="https://github.com/Uzairkhan11w">
    <img src="https://img.shields.io/badge/GitHub-Uzairkhan11w-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Profile" />
  </a>
</p>

<sub>Special thanks to my mentors at <strong>Brainwave Matrix Solutions</strong> for their guidance and support throughout the internship.</sub>

</div>
