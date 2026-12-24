# Climate Change Sentiment Analysis

Four-class sentiment and stance classification (`Anti`, `Neutral`, `Pro`, `News`) on 43,943 climate change tweets (April 2015 – February 2018), with a reproducible Python pipeline and a static browser demo in [`web/`](./web).

See [`reports/model_card.md`](./reports/model_card.md) for full evaluation details.

## Overview

- **Text preprocessing:** Unicode/encoding repair (`ftfy`), HTML entity decoding, `$q$` apostrophe normalization, RT prefix stripping, URL/mention placeholders, CamelCase hashtag splitting, and contraction expansion preserving negation (`src/climate_sentiment/text.py`).
- **Evaluation:** Deduplicated core texts (`43,943 -> 38,180` unique groups) with grouped, stratified, and chronological splits.
- **Models:** Fine-tuned `cardiffnlp/twitter-roberta-base-sentiment-latest` exported as quantized INT8 ONNX (`119.7 MB`, hosted at [`uzrkhn/climate-sentiment-roberta`](https://huggingface.co/uzrkhn/climate-sentiment-roberta)), plus portable `models/linear_tfidf.json` (`802.6 KB` gzipped for instant browser inference), `models/xgb_model.ubj`, and `models/lgbm_model.txt`.
- **Web app:** React + Vite + TypeScript static app (`web/`) with instant TF-IDF and on-demand Transformers.js RoBERTa inference, word-level contribution highlighting, client-side batch CSV scoring, dataset explorer, and benchmark tables.

## Benchmark Results

| Model | Split | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Twitter-RoBERTa (Fine-tuned GPU)** | **Deduplicated** | **77.41%** | **74.45%** | **73.67%** | **77.20%** | **0.0440** |
| Soft-Vote Ensemble | Deduplicated | 72.04% | 63.37% | 65.80% | 71.13% | 0.0479 |
| Calibrated LinearSVC | Deduplicated | 71.67% | 62.01% | 65.02% | 70.44% | 0.0538 |
| Calibrated Logistic Regression (Fast Web) | Deduplicated | 71.41% | 63.04% | 65.38% | 70.64% | 0.0098 |
| LightGBM (word+char TF-IDF) | Deduplicated | 70.77% | 63.55% | 65.19% | 70.24% | 0.0330 |
| XGBoost (word+char TF-IDF) | Deduplicated | 68.66% | 62.55% | 63.07% | 68.28% | 0.0300 |
| Logistic Regression | Chronological | 69.92% | 62.64% | 63.70% | 69.12% | 0.0086 |

## Project Structure

```text
Task2/
├── data/twitter_sentiment_data.csv   # Raw dataset (43,943 tweets)
├── models/                           # linear_tfidf.json, xgb_model.ubj, lgbm_model.txt
├── reports/                          # data_audit.json, metrics.json, model_card.md, figures/
├── src/climate_sentiment/            # Core library and CLI predictor
├── scripts/                          # Data prep, training, reporting, GPU transformer & ONNX export
├── tests/                            # Unit tests and Python/TS inference parity test
└── web/                              # Static Cloudflare Pages app
```

## Usage

### Pipeline & Tests
```bash
cd Task2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/prepare_data.py
python scripts/train_and_evaluate.py
python scripts/generate_reports.py
pytest -v
```

### CLI Prediction
```bash
python -m climate_sentiment.predict "Renewable energy adoption is accelerating globally."
```

### Optional GPU Fine-Tuning (RoBERTa)
Run on a CUDA GPU machine or Google Colab T4:
```bash
pip install -r requirements-gpu.txt
python scripts/train_transformer.py --epochs 4 --batch-size 32
python scripts/export_onnx.py --model-dir models/transformer/best --out-dir models/onnx
```

### Web App (Cloudflare Pages)
```bash
cd Task2/web
npm install
npm run dev
```

For Cloudflare Pages:
- **Root directory:** `Task2/web`
- **Build command:** `npm run build`
- **Output directory:** `dist`
