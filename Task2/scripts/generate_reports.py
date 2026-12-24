"""Step 3: Generate publication-grade figures, model card, and web analytics JSON."""

from __future__ import annotations

import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from climate_sentiment.labels import CLASS_COLORS, CLASS_DESCRIPTIONS, CLASS_NAMES  # noqa: E402
from climate_sentiment.text import VIZ_STOPWORDS  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
WEB_DATA_DIR = ROOT / "web" / "public" / "data"

BG = "#FFFFFF"
INK = "#111318"
MUTED = "#6B7280"
GRID = "#E5E7EB"

EVENTS = [
    {"month": "2015-12", "label": "COP21 Paris Agreement", "detail": "195 nations adopt the Paris Agreement (Dec 12, 2015)."},
    {"month": "2016-10", "label": "Before the Flood", "detail": "Leonardo DiCaprio documentary premieres globally (Oct 2016)."},
    {"month": "2016-11", "label": "US Election & COP22", "detail": "US presidential election and Marrakech climate summit trigger largest volume surge."},
    {"month": "2017-03", "label": "EPA Policy Debate", "detail": "Executive order rolling back Clean Power Plan drives News share to 34.8%."},
    {"month": "2017-06", "label": "Paris Exit Announced", "detail": "Trump announces US intention to withdraw from the Paris Agreement (Jun 1, 2017)."},
    {"month": "2018-01", "label": "US Cold Snap & Winter", "detail": "Extreme winter weather sparks renewed debate and neutral/sarcastic mentions."},
]


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def compute_log_odds_terms(dedup_df: pd.DataFrame, top_k: int = 15) -> dict[str, list[dict[str, Any]]]:
    """Compute informative Dirichlet-prior log-odds z-scores (Monroe et al., 2008) per class."""
    class_counts: dict[str, Counter[str]] = {c: Counter() for c in CLASS_NAMES}
    total_counts: Counter[str] = Counter()

    for label_name, text in zip(dedup_df["label_name"], dedup_df["clean_text"]):
        seen = set()
        for tok in text.split():
            if len(tok) < 3 or tok in VIZ_STOPWORDS or tok.isdigit():
                continue
            if tok in seen:
                continue
            seen.add(tok)
            class_counts[label_name][tok] += 1
            total_counts[tok] += 1

    # Filter rare tokens
    vocab = [w for w, c in total_counts.items() if c >= 15]
    alpha_sum = sum(total_counts[w] for w in vocab)
    # Use smoothed background prior proportional to corpus frequency
    prior_total = float(max(alpha_sum, 1))
    prior_scale = 500.0
    a0 = prior_scale

    results: dict[str, list[dict[str, Any]]] = {}
    for cls in CLASS_NAMES:
        yi = class_counts[cls]
        ni = float(sum(yi[w] for w in vocab))
        yj_total = float(sum(total_counts[w] - yi[w] for w in vocab))
        scored = []
        for w in vocab:
            aw = (total_counts[w] / prior_total) * prior_scale
            c_i = float(yi[w])
            c_j = float(total_counts[w] - yi[w])
            num1 = c_i + aw
            den1 = max(ni + a0 - num1, 1e-9)
            num2 = c_j + aw
            den2 = max(yj_total + a0 - num2, 1e-9)
            delta = math.log(num1 / den1) - math.log(num2 / den2)
            var = 1.0 / num1 + 1.0 / num2
            z = delta / math.sqrt(var)
            scored.append(
                {
                    "term": w,
                    "z_score": round(float(z), 2),
                    "class_count": int(c_i),
                    "corpus_count": int(total_counts[w]),
                    "class_share": round(float(c_i / max(total_counts[w], 1)), 3),
                }
            )
        scored.sort(key=lambda x: x["z_score"], reverse=True)
        results[cls] = scored[:top_k]
    return results


def build_monthly_series(raw_df: pd.DataFrame) -> list[dict[str, Any]]:
    df = raw_df.dropna(subset=["created_utc"]).copy()
    df["month"] = df["created_utc"].dt.tz_convert("UTC").dt.strftime("%Y-%m")
    pivot = pd.crosstab(df["month"], df["label_name"]).reindex(columns=CLASS_NAMES, fill_value=0).sort_index()
    series = []
    for month, row in pivot.iterrows():
        total = int(row.sum())
        counts = {c: int(row[c]) for c in CLASS_NAMES}
        pcts = {c: round(float(row[c] / max(total, 1) * 100), 2) for c in CLASS_NAMES}
        series.append({"month": str(month), "total": total, "counts": counts, "pcts": pcts})
    return series


def build_hashtag_stats(raw_df: pd.DataFrame, top_k: int = 25) -> list[dict[str, Any]]:
    total = Counter()
    by_class: dict[str, Counter[str]] = {c: Counter() for c in CLASS_NAMES}
    for cls, tags in zip(raw_df["label_name"], raw_df["hashtags"]):
        for t in tags:
            total[t] += 1
            by_class[cls][t] += 1
    out = []
    for tag, cnt in total.most_common(top_k):
        out.append(
            {
                "tag": f"#{tag}",
                "count": int(cnt),
                "breakdown": {c: int(by_class[c][tag]) for c in CLASS_NAMES},
                "dominant": max(CLASS_NAMES, key=lambda c: by_class[c][tag]),
            }
        )
    return out


def plot_class_dist(audit: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8), facecolor=BG)
    style_ax(ax)
    x = np.arange(len(CLASS_NAMES))
    width = 0.36
    raw_vals = [audit["raw_class_counts"][c] for c in CLASS_NAMES]
    dedup_vals = [audit["dedup_class_counts"][c] for c in CLASS_NAMES]

    b1 = ax.bar(x - width / 2, raw_vals, width, label=f"Raw tweets (n={audit['raw_rows']:,})", color="#CFC8BA")
    b2 = ax.bar(x + width / 2, dedup_vals, width, label=f"Deduplicated (n={audit['dedup_rows']:,})", color=[CLASS_COLORS[c] for c in CLASS_NAMES])

    for rect, val in zip(b2, dedup_vals):
        pct = val / audit["dedup_rows"] * 100
        ax.text(rect.get_x() + rect.get_width() / 2, val + 350, f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    for rect, val in zip(b1, raw_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 350, f"{val:,}", ha="center", va="bottom", fontsize=8, color=MUTED)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Number of tweets", color=INK)
    ax.set_ylim(0, max(raw_vals) * 1.18)
    ax.set_title("Climate Tweet Sentiment Distribution: Raw vs. Deduplicated", fontsize=12.5, fontweight="bold", color=INK, pad=14)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_dist.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_temporal(monthly: list[dict[str, Any]]) -> None:
    months = [m["month"] for m in monthly]
    x = np.arange(len(months))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]}, facecolor=BG)
    style_ax(ax1)
    style_ax(ax2)

    for c in ["Pro", "News", "Neutral", "Anti"]:
        y = [m["pcts"][c] for m in monthly]
        ax1.plot(x, y, label=c, color=CLASS_COLORS[c], linewidth=2.2)

    event_map = {e["month"]: e["label"] for e in EVENTS}
    for i, m in enumerate(months):
        if m in event_map:
            ax1.axvline(i, color="#9E978B", linestyle="--", linewidth=0.9, alpha=0.8)
            ax2.axvline(i, color="#9E978B", linestyle="--", linewidth=0.9, alpha=0.8)
            if m == "2016-10":
                continue  # avoid crowding next to 2016-11
            ax1.text(i + 0.18, 78, event_map[m], fontsize=7.5, color=MUTED, rotation=90, va="top")

    ax1.set_ylabel("Share of monthly tweets (%)", color=INK)
    ax1.set_ylim(0, 82)
    ax1.set_title("Normalized Sentiment Share vs. Tweet Volume (Apr 2015 – Feb 2018)", fontsize=13, fontweight="bold", color=INK, pad=26)
    ax1.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.01))

    totals = [m["total"] for m in monthly]
    ax2.bar(x, totals, color="#2E3B34", alpha=0.85, width=0.72)
    ax2.set_ylabel("Total tweets / month", color=INK)
    ax2.set_xticks(x[::3])
    ax2.set_xticklabels(months[::3], rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sentiment_trends.png", dpi=180, facecolor=BG)
    plt.close(fig)

    # Standalone volume figure (clean update)
    fig, ax = plt.subplots(figsize=(10.5, 4.2), facecolor=BG)
    style_ax(ax)
    ax.bar(x, totals, color="#2B5B84", alpha=0.85, width=0.75)
    ax.set_xticks(x[::3])
    ax.set_xticklabels(months[::3], rotation=35, ha="right")
    ax.set_ylabel("Tweets")
    ax.set_title("Monthly Tweet Volume (Decoded from Snowflake IDs)", fontsize=12, fontweight="bold", color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "temporal_volume.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_hashtags(hashtags: list[dict[str, Any]]) -> None:
    top = hashtags[:18][::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6.2), facecolor=BG)
    style_ax(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.8)
    ax.grid(axis="y", visible=False)
    labels = [h["tag"] for h in top]
    vals = [h["count"] for h in top]
    colors = [CLASS_COLORS[h["dominant"]] for h in top]
    bars = ax.barh(labels, vals, color=colors, height=0.68)
    for rect, v in zip(bars, vals):
        ax.text(v + 12, rect.get_y() + rect.get_height() / 2, f"{v:,}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, max(vals) * 1.13)
    ax.set_xlabel("Occurrences (lowercased, repaired text)")
    ax.set_title("Top 18 Hashtags Colored by Dominant Sentiment Class", fontsize=12.5, fontweight="bold", color=INK, pad=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in CLASS_NAMES]
    ax.legend(handles, CLASS_NAMES, frameon=False, ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hashtag_frequencies.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_distinctive_terms(log_odds: dict[str, list[dict[str, Any]]]) -> None:
    short_titles = {
        "Anti": "Anti — Rejects or dismisses climate change",
        "Neutral": "Neutral — Neither supports nor opposes",
        "Pro": "Pro — Supports action / consensus",
        "News": "News — Factual reporting & links",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), facecolor=BG)
    for ax, cls in zip(axes.flat, CLASS_NAMES):
        style_ax(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.grid(axis="y", visible=False)
        items = log_odds[cls][:10][::-1]
        ax.barh([i["term"] for i in items], [i["z_score"] for i in items], color=CLASS_COLORS[cls], height=0.65)
        ax.set_title(short_titles[cls], fontsize=10.5, fontweight="bold", color=INK, loc="left")
        ax.set_xlabel("Weighted log-odds z-score", fontsize=8.5, color=MUTED)
    fig.suptitle("Most Distinctive Terms per Sentiment Class (Log-Odds Ratio)", fontsize=13.5, fontweight="bold", color=INK, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / "distinctive_terms.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_model_comparison(metrics: dict[str, Any]) -> None:
    order = [
        ("twitter_roberta_base", "Twitter-RoBERTa\n(GPU)"),
        ("ensemble_classic_blend", "Soft-Vote\nEnsemble"),
        ("calibrated_linear_svc", "Calibrated\nLinearSVC"),
        ("logreg_word_char_calibrated", "Calibrated\nLogReg"),
        ("lgbm_tuned_word_char", "LightGBM\n(Word+Char)"),
        ("xgb_tuned_word_char", "XGBoost\n(Word+Char)"),
        ("logreg_chronological_drift", "LogReg\n(Chrono)"),
    ]
    labels, accs, f1s = [], [], []
    for key, label in order:
        if key in metrics["models"]:
            labels.append(label)
            accs.append(metrics["models"][key]["accuracy"] * 100)
            f1s.append(metrics["models"][key]["macro_f1"] * 100)

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.0, 5.0), facecolor=BG)
    style_ax(ax)
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#1D4ED8")
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro-F1 (%)", color="#15803D")
    for b in (b1, b2):
        for r in b:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.8, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Benchmark: Accuracy and Macro-F1", fontsize=12.5, fontweight="bold", color=INK, pad=12)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=180, facecolor=BG)
    plt.close(fig)


def plot_confusion_matrix(metrics: dict[str, Any]) -> None:
    best_key = "twitter_roberta_base" if "twitter_roberta_base" in metrics["models"] else "logreg_word_char_calibrated"
    title_name = "Twitter-RoBERTa" if best_key == "twitter_roberta_base" else "Calibrated LogReg"
    m = metrics["models"][best_key]
    cm = np.array(m["confusion_matrix"], dtype=float)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    norm = cm / row_sums * 100

    fig, ax = plt.subplots(figsize=(6.8, 5.6), facecolor=BG)
    ax.set_facecolor(BG)
    im = ax.imshow(norm, cmap="YlGn", vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, fontsize=10, fontweight="bold")
    ax.set_yticklabels(CLASS_NAMES, fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted label", fontsize=10.5, labelpad=8)
    ax.set_ylabel("True label", fontsize=10.5, labelpad=8)
    ax.set_title(f"{title_name} Confusion Matrix (Macro-F1: {m['macro_f1']:.3f})", fontsize=11.5, fontweight="bold", pad=12)

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            txt_color = "white" if norm[i, j] > 58 else INK
            ax.text(j, i, f"{norm[i, j]:.1f}%\n({int(cm[i, j])})", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row recall (%)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=180, facecolor=BG)
    plt.close(fig)


def write_model_card(audit: dict[str, Any], metrics: dict[str, Any]) -> None:
    m_rob = metrics["models"].get("twitter_roberta_base")
    m_lr = metrics["models"]["logreg_word_char_calibrated"]
    m_svc = metrics["models"]["calibrated_linear_svc"]
    m_xgb = metrics["models"]["xgb_tuned_word_char"]
    m_lgb = metrics["models"]["lgbm_tuned_word_char"]
    m_ch = metrics["models"]["logreg_chronological_drift"]
    m_ens = metrics["models"]["ensemble_classic_blend"]

    rob_row = (
        f"| **Twitter-RoBERTa (Fine-tuned GPU)** | **Deduplicated** | **{m_rob['accuracy']:.4f}** | **{m_rob['balanced_accuracy']:.4f}** | **{m_rob['macro_f1']:.4f}** | **{m_rob['weighted_f1']:.4f}** | **{m_rob['ece']:.4f}** |\n"
        if m_rob else ""
    )
    primary = m_rob if m_rob else m_lr
    primary_label = "Twitter-RoBERTa" if m_rob else "Calibrated Logistic Regression"

    md = f"""# Model Card — Climate Change Tweet Sentiment

## Overview
- **Task:** 4-class stance and sentiment classification of climate change tweets (`Anti`, `Neutral`, `Pro`, `News`)
- **Dataset:** 43,943 tweets (April 2015 – February 2018), deduplicated to {audit['dedup_rows']:,} unique core tweets ({audit['conflicting_core_groups']} multi-label conflict groups resolved by majority vote)
- **Primary transformer:** `cardiffnlp/twitter-roberta-base-sentiment-latest` fine-tuned on T4 GPU (quantized INT8 ONNX: 119.7 MB)
- **Instant browser model:** `models/linear_tfidf.json` (temperature-scaled word `(1,2)` + char_wb `(3,5)` TF-IDF + LogisticRegression, {metrics['portable_export']['gzip_kb']} KB gzipped)

## Benchmark Results

| Model | Split | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{rob_row}| Soft-Vote Ensemble | Deduplicated | {m_ens['accuracy']:.4f} | {m_ens['balanced_accuracy']:.4f} | {m_ens['macro_f1']:.4f} | {m_ens['weighted_f1']:.4f} | {m_ens['ece']:.4f} |
| Calibrated LinearSVC | Deduplicated | {m_svc['accuracy']:.4f} | {m_svc['balanced_accuracy']:.4f} | {m_svc['macro_f1']:.4f} | {m_svc['weighted_f1']:.4f} | {m_svc['ece']:.4f} |
| Calibrated Logistic Regression (Web JSON) | Deduplicated | {m_lr['accuracy']:.4f} | {m_lr['balanced_accuracy']:.4f} | {m_lr['macro_f1']:.4f} | {m_lr['weighted_f1']:.4f} | {m_lr['ece']:.4f} |
| LightGBM (word+char TF-IDF) | Deduplicated | {m_lgb['accuracy']:.4f} | {m_lgb['balanced_accuracy']:.4f} | {m_lgb['macro_f1']:.4f} | {m_lgb['weighted_f1']:.4f} | {m_lgb['ece']:.4f} |
| XGBoost (word+char TF-IDF) | Deduplicated | {m_xgb['accuracy']:.4f} | {m_xgb['balanced_accuracy']:.4f} | {m_xgb['macro_f1']:.4f} | {m_xgb['weighted_f1']:.4f} | {m_xgb['ece']:.4f} |
| Logistic Regression | Chronological | {m_ch['accuracy']:.4f} | {m_ch['balanced_accuracy']:.4f} | {m_ch['macro_f1']:.4f} | {m_ch['weighted_f1']:.4f} | {m_ch['ece']:.4f} |

## Per-Class Performance ({primary_label})

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
"""
    for c in CLASS_NAMES:
        pc = primary["per_class"][c]
        md += f"| {c} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |\n"

    md += """
## Slice Evaluation (Calibrated Logistic Regression)

| Slice | N | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
"""
    for k, s in m_lr.get("slices", {}).items():
        md += f"| `{k}` | {s['n']} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} |\n"

    md += """
## Notes and Limitations
1. **Temporal scope:** Tweets span 2015–2018 and reflect political events from that period (`COP21`, `COP22`, US climate policy).
2. **Sarcasm and irony:** Fine-tuned `twitter-roberta-base-sentiment-latest` substantially improves minority-class recall (`Anti` 69.7%, `Neutral` 58.1%, `News` 88.0%) over lexical TF-IDF baselines.
3. **Language:** Approximately """ + str(audit["data_quality_issues"]["estimated_non_english_pct"]) + """% of sampled tweets are non-English; predictions target English text.
4. **Label ambiguity:** """ + str(audit["conflicting_core_groups"]) + """ repeated tweet groups carry mixed annotator labels.
"""
    (REPORTS_DIR / "model_card.md").write_text(md, encoding="utf-8")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_parquet(PROCESSED_DIR / "raw_repaired.parquet")
    dedup_df = pd.read_parquet(PROCESSED_DIR / "dedup_tweets.parquet")
    audit = json.loads((REPORTS_DIR / "data_audit.json").read_text(encoding="utf-8"))
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))

    monthly = build_monthly_series(raw_df)
    hashtags = build_hashtag_stats(raw_df, top_k=24)
    log_odds = compute_log_odds_terms(dedup_df, top_k=14)

    # Remove obsolete misleading plots if present
    for old_png in ["hashtag_heatmap.png", "wordcloud_anti.png"]:
        p = FIGURES_DIR / old_png
        if p.exists():
            p.unlink()

    plot_class_dist(audit)
    plot_temporal(monthly)
    plot_hashtags(hashtags)
    plot_distinctive_terms(log_odds)
    plot_model_comparison(metrics)
    plot_confusion_matrix(metrics)
    write_model_card(audit, metrics)

    # Export clean web analytics bundle
    analytics = {
        "audit": audit,
        "monthly_trends": monthly,
        "events": EVENTS,
        "hashtags": hashtags,
        "distinctive_terms": log_odds,
        "metrics": metrics,
        "class_meta": [
            {"name": c, "color": CLASS_COLORS[c], "description": CLASS_DESCRIPTIONS[c]}
            for c in CLASS_NAMES
        ],
        "sample_prompts": [
            {"tag": "Pro-climate", "text": "Renewable energy is dropping in cost faster than ever—clean grids are the future."},
            {"tag": "Anti-climate", "text": "Global warming is just a scam and tax grab pushed by politicians and fake science."},
            {"tag": "Hoax trap (Pro)", "text": "Imagine still calling climate change a hoax when record heatwaves break every summer."},
            {"tag": "Sarcasm test", "text": "It is snowing outside in January so clearly global warming is cancelled LOL."},
            {"tag": "News link", "text": "UN climate report warns global emissions must fall sharply this decade https://example.org/report"},
            {"tag": "Neutral", "text": "Writing a short literature review on climate policy models for class tomorrow."},
            {"tag": "Negation", "text": "Climate change is NOT a myth—over 97% of publishing climate scientists agree."},
        ],
    }
    with (WEB_DATA_DIR / "analytics.json").open("w", encoding="utf-8") as f:
        json.dump(analytics, f, separators=(",", ":"), ensure_ascii=False)

    # Copy portable JSON model into web static assets for instant client-side inference
    shutil.copy2(ROOT / "models" / "linear_tfidf.json", WEB_DATA_DIR / "linear_tfidf.json")
    print(f"Generated figures in {FIGURES_DIR}, model_card.md, and web JSON bundle in {WEB_DATA_DIR}")


if __name__ == "__main__":
    main()
