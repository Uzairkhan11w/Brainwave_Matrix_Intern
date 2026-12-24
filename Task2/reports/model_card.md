# Model Card — Climate Change Tweet Sentiment

## Overview
- **Task:** 4-class stance and sentiment classification of climate change tweets (`Anti`, `Neutral`, `Pro`, `News`)
- **Dataset:** 43,943 tweets (April 2015 – February 2018), deduplicated to 38,180 unique core tweets (138 multi-label conflict groups resolved by majority vote)
- **Primary transformer:** `cardiffnlp/twitter-roberta-base-sentiment-latest` fine-tuned on T4 GPU (quantized INT8 ONNX: 119.7 MB)
- **Instant browser model:** `models/linear_tfidf.json` (temperature-scaled word `(1,2)` + char_wb `(3,5)` TF-IDF + LogisticRegression, 802.6 KB gzipped)

## Benchmark Results

| Model | Split | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Twitter-RoBERTa (Fine-tuned GPU)** | **Deduplicated** | **0.7741** | **0.7445** | **0.7367** | **0.7720** | **0.0440** |
| Soft-Vote Ensemble | Deduplicated | 0.7204 | 0.6337 | 0.6580 | 0.7113 | 0.0479 |
| Calibrated LinearSVC | Deduplicated | 0.7167 | 0.6201 | 0.6502 | 0.7044 | 0.0538 |
| Calibrated Logistic Regression (Web JSON) | Deduplicated | 0.7141 | 0.6304 | 0.6538 | 0.7064 | 0.0098 |
| LightGBM (word+char TF-IDF) | Deduplicated | 0.7077 | 0.6355 | 0.6519 | 0.7024 | 0.0330 |
| XGBoost (word+char TF-IDF) | Deduplicated | 0.6866 | 0.6255 | 0.6307 | 0.6828 | 0.0300 |
| Logistic Regression | Chronological | 0.6992 | 0.6264 | 0.6370 | 0.6912 | 0.0086 |

## Per-Class Performance (Twitter-RoBERTa)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Anti | 0.6701 | 0.6968 | 0.6832 | 752 |
| Neutral | 0.6797 | 0.5811 | 0.6266 | 1461 |
| Pro | 0.8398 | 0.8200 | 0.8298 | 3906 |
| News | 0.7454 | 0.8800 | 0.8071 | 1517 |

## Slice Evaluation (Calibrated Logistic Regression)

| Slice | N | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| `hoax_tweets` | 159 | 0.6855 | 0.6124 |
| `sarcasm_cues` | 137 | 0.5401 | 0.5610 |
| `short_tweets` | 348 | 0.7098 | 0.6195 |
| `has_url` | 4261 | 0.7252 | 0.6522 |
| `no_url` | 3375 | 0.7001 | 0.6011 |
| `was_conflict` | 29 | 0.4828 | 0.3879 |

## Notes and Limitations
1. **Temporal scope:** Tweets span 2015–2018 and reflect political events from that period (`COP21`, `COP22`, US climate policy).
2. **Sarcasm and irony:** Fine-tuned `twitter-roberta-base-sentiment-latest` substantially improves minority-class recall (`Anti` 69.7%, `Neutral` 58.1%, `News` 88.0%) over lexical TF-IDF baselines.
3. **Language:** Approximately 2.07% of sampled tweets are non-English; predictions target English text.
4. **Label ambiguity:** 138 repeated tweet groups carry mixed annotator labels.
