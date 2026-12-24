<div align="center">

<h1>Climate Change Sentiment Analysis</h1>

<p>
  <strong>Four-class stance &amp; sentiment classification across 43,943 tweets (2015–2018)</strong><br />
  Dual-engine browser inference powered by <strong>Twitter-RoBERTa (INT8 ONNX)</strong> and <strong>calibrated TF-IDF Logistic Regression</strong> — zero backend required.
</p>

<p>
  <a href="https://brainwave-matrix-intern.pages.dev/">
    <img src="https://img.shields.io/badge/Launch_Live_App-brainwave--matrix--intern.pages.dev-16a34a?style=for-the-badge&labelColor=052e16&logo=cloudflarepages&logoColor=white" alt="Launch Live App" />
  </a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/uzrkhn/climate-sentiment-roberta">
    <img src="https://img.shields.io/badge/Model_Weights-Hugging_Face-f59e0b?style=for-the-badge&labelColor=78350f&logo=huggingface&logoColor=white" alt="Hugging Face Model Weights" />
  </a>
</p>

<p>
  <a href="https://huggingface.co/uzrkhn/climate-sentiment-roberta">
    <img src="https://img.shields.io/badge/Hugging_Face-uzrkhn%2Fclimate--sentiment--roberta-f59e0b?style=flat-square&labelColor=92400e&logo=huggingface&logoColor=white" alt="Hugging Face Model" />
  </a>
  <img src="https://img.shields.io/badge/RoBERTa_Accuracy-77.41%25-16a34a?style=flat-square&labelColor=14532d&logo=pytorch&logoColor=white" alt="RoBERTa Accuracy 77.41%" />
  <img src="https://img.shields.io/badge/Macro--F1-73.67%25-2563eb?style=flat-square&labelColor=1e3a8a&logo=scikitlearn&logoColor=white" alt="Macro-F1 73.67%" />
  <img src="https://img.shields.io/badge/Browser_Engine-Transformers.js_v4-0d9488?style=flat-square&labelColor=134e4a&logo=onnx&logoColor=white" alt="Transformers.js v4" />
  <img src="https://img.shields.io/badge/Hosting-Cloudflare_Pages-f97316?style=flat-square&labelColor=7c2d12&logo=cloudflarepages&logoColor=white" alt="Cloudflare Pages" />
  <img src="https://img.shields.io/badge/Tests-10%2F10_passing-10b981?style=flat-square&labelColor=064e3b&logo=pytest&logoColor=white" alt="Tests 10/10 passing" />
</p>

<p>
  <a href="https://brainwave-matrix-intern.pages.dev/"><strong>Live App</strong></a> &nbsp;/&nbsp;
  <a href="#models">Models</a> &nbsp;/&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;/&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;/&nbsp;
  <a href="#visual-gallery">Visuals</a> &nbsp;/&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;/&nbsp;
  <a href="#cloudflare-pages-deployment">Deploy</a>
</p>

</div>

---

## Overview

This project analyzes public discourse on climate change across **43,943 tweets** posted between **April 2015 and February 2018**, classifying each tweet into four stances:

| Label | Code | Meaning | Deduplicated Share |
| :--- | :---: | :--- | ---: |
| **Anti** | `-1` | Rejects or dismisses man-made climate change | `9.8%` (`3,758`) |
| **Neutral** | `0` | Neither supports nor opposes climate change consensus | `19.1%` (`7,308`) |
| **Pro** | `1` | Supports climate consensus or urges action | `51.2%` (`19,530`) |
| **News** | `2` | Links to or reports factual news about climate change | `19.9%` (`7,584`) |

Every tweet is decoded from its Twitter Snowflake ID into UTC time, repaired for Unicode/HTML/encoding artifacts, and grouped by normalized core text (`43,943 → 38,180` unique groups) before evaluation.

---

## Models

The static web application in [`web/`](./web) offers **two live client-side models**—running entirely inside the visitor's browser with no server or API keys:

| Engine | Architecture | Download Size | Typical Latency | Accuracy | Macro-F1 | Strengths |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Fast TF-IDF** | Word `(1,2)` + `char_wb (3,5)` + Calibrated LogReg | `802.6 KB` gzip | `< 2 ms` | `71.41%` | `65.38%` | Instant load, ECE `0.0098`, inline word-level attributions |
| **Twitter-RoBERTa** | Fine-tuned `cardiffnlp/twitter-roberta-base-sentiment-latest` (INT8 ONNX) | `119.7 MB` cached | Client WASM | **`77.41%`** | **`73.67%`** | Strong minority recall (`Anti 69.7%`, `News 88.0%`), sarcasm & context |

- Model weights on Hugging Face: [`uzrkhn/climate-sentiment-roberta`](https://huggingface.co/uzrkhn/climate-sentiment-roberta)
- Local portable artifacts: [`models/linear_tfidf.json`](./models/linear_tfidf.json), [`models/lgbm_model.txt`](./models/lgbm_model.txt), [`models/xgb_model.ubj`](./models/xgb_model.ubj)

---

## Architecture

```mermaid
flowchart LR
    A["Raw CSV<br/>(43,943 tweets)"] --> B["Text Repair &amp;<br/>Snowflake UTC"]
    B --> C["Deduplication<br/>(38,180 unique)"]
    C --> D["Word + Char TF-IDF<br/>Linear / GBDT Models"]
    C --> E["Twitter-RoBERTa<br/>GPU Fine-Tuning"]
    D --> F["linear_tfidf.json<br/>(802.6 KB gzip)"]
    E --> G["INT8 ONNX Export<br/>(119.7 MB)"]
    F --> H["Cloudflare Pages<br/>Static Web App"]
    G --> I["Hugging Face Hub<br/>(Lazy Download)"]
    I --> H
    H --> J["Analyzer / Batch CSV /<br/>Dataset / Benchmarks"]
```

Both Python training and TypeScript browser inference share identical text normalization rules, verified by [`tests/test_inference_parity.py`](./tests/test_inference_parity.py).

---

## Benchmarks

Evaluated on the deduplicated stratified split (`n = 7,636` held-out unique tweets) plus a chronological future holdout. Full details are documented in [`reports/model_card.md`](./reports/model_card.md) and [`reports/metrics.json`](./reports/metrics.json).

| Model | Split | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Twitter-RoBERTa (Fine-tuned GPU)** | **Deduplicated** | **`77.41%`** | **`74.45%`** | **`73.67%`** | **`77.20%`** | `0.0440` |
| Soft-Vote Ensemble | Deduplicated | `72.04%` | `63.37%` | `65.80%` | `71.13%` | `0.0479` |
| Calibrated LinearSVC | Deduplicated | `71.67%` | `62.01%` | `65.02%` | `70.44%` | `0.0538` |
| Calibrated Logistic Regression (Web) | Deduplicated | `71.41%` | `63.04%` | `65.38%` | `70.64%` | **`0.0098`** |
| LightGBM (`word+char` TF-IDF) | Deduplicated | `70.77%` | `63.55%` | `65.19%` | `70.24%` | `0.0330` |
| XGBoost (`word+char` TF-IDF) | Deduplicated | `68.66%` | `62.55%` | `63.07%` | `68.28%` | `0.0300` |
| Logistic Regression (Drift Test) | Chronological | `69.92%` | `62.64%` | `63.70%` | `69.12%` | `0.0086` |

<details>
<summary><strong>Per-class performance — Twitter-RoBERTa (click to expand)</strong></summary>

<br />

| Class | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| **Anti** | `67.01%` | `69.68%` | `68.32%` | `752` |
| **Neutral** | `67.97%` | `58.11%` | `62.66%` | `1,461` |
| **Pro** | `83.98%` | `82.00%` | `82.98%` | `3,906` |
| **News** | `74.54%` | `88.00%` | `80.71%` | `1,517` |

</details>

<details>
<summary><strong>Slice evaluation — Fast TF-IDF Logistic Regression (click to expand)</strong></summary>

<br />

| Slice | N | Accuracy | Macro-F1 |
| :--- | ---: | ---: | ---: |
| `hoax_tweets` | `159` | `68.55%` | `61.24%` |
| `sarcasm_cues` | `137` | `54.01%` | `56.10%` |
| `short_tweets` | `348` | `70.98%` | `61.95%` |
| `has_url` | `4,261` | `72.52%` | `65.22%` |
| `no_url` | `3,375` | `70.01%` | `60.11%` |
| `was_conflict` | `29` | `48.28%` | `38.79%` |

</details>

---

## Visual Gallery

<table>
  <tr>
    <td width="54%" align="center">
      <img src="./reports/figures/model_comparison.png" alt="Model Benchmark Comparison" width="100%" /><br />
      <sub><b>Model comparison</b> — Accuracy and Macro-F1 across all evaluated pipelines</sub>
    </td>
    <td width="46%" align="center">
      <img src="./reports/figures/confusion_matrix.png" alt="Twitter-RoBERTa Confusion Matrix" width="100%" /><br />
      <sub><b>Twitter-RoBERTa confusion matrix</b> — row-normalized recall &amp; counts</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="./reports/figures/sentiment_trends.png" alt="Normalized Sentiment Share Over Time" width="100%" /><br />
      <sub><b>Temporal discourse</b> — monthly sentiment share (%) with synchronized volume bars and major climate events (2015–2018)</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./reports/figures/distinctive_terms.png" alt="Distinctive Terms Log-Odds" width="100%" /><br />
      <sub><b>Distinctive terms</b> — weighted log-odds z-scores per sentiment class</sub>
    </td>
    <td width="50%" align="center">
      <img src="./reports/figures/hashtag_frequencies.png" alt="Top Hashtags by Dominant Class" width="100%" /><br />
      <sub><b>Top hashtags</b> — lowercased frequency colored by dominant sentiment</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="./reports/figures/class_dist.png" alt="Class Distribution Raw vs Deduplicated" width="76%" /><br />
      <sub><b>Class distribution</b> — raw corpus (43,943) vs. deduplicated unique tweets (38,180)</sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>Notable corpus insights (click to expand)</strong></summary>

<br />

- **URLs strongly separate `News`:** `89.7%` of `News` tweets contain a URL, compared with `50.9%` (`Pro`), `46.3%` (`Anti`), and `40.7%` (`Neutral`).
- **Context matters for `"hoax"`:** Across `1,041` tweets containing the word `"hoax"`, **`651` (`62.5%`) are `Pro`** (pushing back against denial), vs. `181` (`17.4%`) `Anti`.
- **Event shifts in normalized share:** In November 2016 (`n = 7,799`), `Pro` rose to `65.9%`; in March 2017 (`n = 4,484`), `News` surged to `34.8%`; in January 2018 (`n = 5,653`), `Neutral` rose to `23.6%`.
- **Human agreement ceiling:** `138` repeated core-text groups carried mixed annotator labels, illustrating natural ambiguity in climate tweets.

</details>

---

## Web Application (`web/`)

A fast, static React + TypeScript + Recharts app styled with clean neutral light/dark themes and zero backend dependencies:

| View | What It Does |
| :--- | :--- |
| **Analyzer** | Live single-tweet scoring with a switcher between **Fast TF-IDF (`71.4%`)** and **RoBERTa (`77.4%`, lazy-loaded & cached)**, inline word-contribution highlights, entropy review flags, and normalized text inspection. |
| **Batch CSV** | Drag-and-drop CSV/TXT scoring (up to `5,000` rows) performed 100% locally in the browser, with summary chart, class/review filtering, search, and labeled CSV export. |
| **Dataset** | Normalized monthly share vs. raw counts chart, synchronized volume bars, event annotations, corpus statistics, stacked hashtags, weighted log-odds terms, and keyword distribution bars. |
| **Benchmarks** | Model comparison chart, full metrics table, per-class scores, interactive 4×4 confusion matrix, slice evaluation, sample misclassifications, and annotator disagreements. |

---

## Quickstart

<details open>
<summary><strong>1. Run the Python pipeline, CLI &amp; test suite</strong></summary>

```bash
cd Task2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/prepare_data.py
python scripts/train_and_evaluate.py
python scripts/generate_reports.py
pytest -v
```

Score a tweet from the command line:

```bash
python -m climate_sentiment.predict "Renewable energy adoption is accelerating globally."
```

</details>

<details>
<summary><strong>2. Fine-tune Twitter-RoBERTa on a GPU &amp; export INT8 ONNX</strong></summary>

```bash
pip install -r requirements-gpu.txt
python scripts/prepare_data.py
python scripts/train_transformer.py --epochs 4 --batch-size 32
python scripts/export_onnx.py --model-dir models/transformer/best --out-dir models/onnx
```

- On GPUs with `4–6 GB` VRAM, pass `--batch-size 16`.
- Training takes ~6 minutes on a Colab T4 GPU.
- Upload `models/onnx/` to a public Hugging Face model repository and optionally override `VITE_HF_MODEL_ID` (see [`web/.env.example`](./web/.env.example)).

</details>

<details>
<summary><strong>3. Run the web app locally</strong></summary>

```bash
cd Task2/web
npm install
npm run dev
```

Build for production:

```bash
npm run build
```

</details>

<details>
<summary><strong>4. Repository structure</strong></summary>

```text
Task2/
├── data/
│   ├── twitter_sentiment_data.csv    # Raw dataset (43,943 tweets)
│   └── processed/conflicts.json      # Annotator disagreement examples
├── models/
│   ├── linear_tfidf.json             # Portable TF-IDF + LogReg weights (802.6 KB gzip)
│   ├── lgbm_model.txt                # Native LightGBM model
│   └── xgb_model.ubj                 # Native XGBoost booster
├── reports/
│   ├── data_audit.json               # Corpus & split statistics
│   ├── metrics.json                  # Full verified evaluation metrics
│   ├── model_card.md                 # Model card & limitations
│   └── figures/                      # White-theme PNG visualizations
├── src/climate_sentiment/
│   ├── labels.py                     # 4-class schema & mappings
│   ├── text.py                       # Text repair, normalization & hashtags
│   ├── data.py                       # Snowflake UTC decoding, dedup & splits
│   ├── model_export.py               # Base64 float32 JSON exporter & NumPy runtime
│   └── predict.py                    # CLI & Python API
├── scripts/
│   ├── prepare_data.py               # Preprocessing & audit
│   ├── train_and_evaluate.py         # Classical & GBDT benchmarking
│   ├── generate_reports.py           # Figures, model card & web analytics bundle
│   ├── train_transformer.py          # GPU fine-tuning for Twitter-RoBERTa
│   └── export_onnx.py                # Dynamic INT8 ONNX export
├── tests/
│   ├── test_text.py                  # Text normalization tests
│   ├── test_data_splits.py           # Snowflake & grouped split tests
│   └── test_inference_parity.py      # Python ↔ TypeScript parity test
├── web/                              # React + Vite + TypeScript static app
├── pyproject.toml
├── requirements.txt
└── requirements-gpu.txt
```

</details>

---

## Cloudflare Pages Deployment

Deploy for free with automatic GitHub builds:

1. Open **Cloudflare Dashboard → Workers & Pages → Create → Pages → Connect to Git**.
2. Choose **`Uzairkhan11w/Brainwave_Matrix_Intern`**.
3. Configure:
   - **Production branch:** `main`
   - **Framework preset:** `Vite`
   - **Root directory:** `Task2/web`
   - **Build command:** `npm run build`
   - **Build output directory:** `dist`
4. Click **Save and Deploy**.

Security and cache headers (`public/_headers`) and SPA routing (`public/_redirects`) are preconfigured, and total `dist/` output is `~2.8 MB` (largest file `1.4 MB`), well below Cloudflare Pages' `25 MiB` per-file limit.

---

## Notes & Limitations

- **Temporal coverage:** Training tweets span 2015–2018 and reflect topics prominent in that period (`COP21`, `COP22`, US climate policy).
- **Language:** Roughly `2.1%` of sampled tweets are non-English; predictions are optimized for English text.
- **Label ambiguity:** `138` duplicate core-text groups contain conflicting human labels, setting a natural ceiling on agreement.
- **Browser ONNX runtime:** Initial RoBERTa download (`119.7 MB`) is opt-in and cached locally; the ONNX WASM runtime loads from jsDelivr CDN.

---

<div align="center">
  <sub>Built by <b>Uzair Javid Khan</b> · <a href="https://www.linkedin.com/in/uzairkhan11w/">LinkedIn</a> · <a href="https://huggingface.co/uzrkhn/climate-sentiment-roberta">Hugging Face</a></sub>
</div>
