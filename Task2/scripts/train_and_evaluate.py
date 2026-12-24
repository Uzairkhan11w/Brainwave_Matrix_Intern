"""Step 2: Honest, leakage-free benchmarking, calibration, slice evaluation, and portable export."""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize_scalar
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from climate_sentiment.data import make_splits  # noqa: E402
from climate_sentiment.labels import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from climate_sentiment.model_export import export_linear_model  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 12) -> float:
    """Expected Calibration Error (ECE) using equal-width confidence bins."""
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += float(np.sum(mask)) / n * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return round(ece, 5)


def softmax_temp(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / max(temperature, 1e-6)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    def nll(t: float) -> float:
        p = np.clip(softmax_temp(logits, t), 1e-12, 1.0)
        return float(log_loss(y_true, p, labels=list(range(NUM_CLASSES))))

    res = minimize_scalar(nll, bounds=(0.3, 4.0), method="bounded")
    return float(res.x)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-12, 1.0), labels=list(range(NUM_CLASSES)))), 4),
        "ece": compute_ece(probs, y_true),
        "per_class": {
            name: {
                "precision": round(float(report[name]["precision"]), 4),
                "recall": round(float(report[name]["recall"]), 4),
                "f1": round(float(report[name]["f1-score"]), 4),
                "support": int(report[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "confusion_matrix": cm.tolist(),
    }


def make_word_char_features(
    train_texts: pd.Series,
    test_texts: pd.Series,
    word_max: int = 18000,
    char_max: int = 22000,
) -> tuple[Any, Any, TfidfVectorizer, TfidfVectorizer]:
    word_vec = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"[a-z0-9_]{2,}",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=word_max,
        sublinear_tf=True,
        dtype=np.float32,
    )
    char_vec = TfidfVectorizer(
        lowercase=False,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_df=0.95,
        max_features=char_max,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_tr_w = word_vec.fit_transform(train_texts)
    X_te_w = word_vec.transform(test_texts)
    X_tr_c = char_vec.fit_transform(train_texts)
    X_te_c = char_vec.transform(test_texts)
    return hstack([X_tr_w, X_tr_c], format="csr"), hstack([X_te_w, X_te_c], format="csr"), word_vec, char_vec


def compute_slice_metrics(df_test: pd.DataFrame, y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    lower = df_test["repaired_text"].str.lower()
    word_count = df_test["clean_text"].str.split().str.len()
    masks = {
        "hoax_tweets": lower.str.contains(r"\bhoax\b", regex=True).values,
        "sarcasm_cues": lower.str.contains(r"\b(?:lol|lmao|snow|freezing|cold|where is global warming|where the hell)\b", regex=True).values,
        "short_tweets": (word_count <= 8).values,
        "has_url": df_test["has_url"].values,
        "no_url": (~df_test["has_url"]).values,
        "was_conflict": df_test["was_conflict"].values if "was_conflict" in df_test.columns else np.zeros(len(df_test), dtype=bool),
    }
    slices: dict[str, Any] = {}
    for name, mask in masks.items():
        n = int(np.sum(mask))
        if n < 10:
            continue
        slices[name] = {
            "n": n,
            "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 4),
            "macro_f1": round(float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)), 4),
        }
    return slices


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_parquet(PROCESSED_DIR / "raw_repaired.parquet")
    dedup_df = pd.read_parquet(PROCESSED_DIR / "dedup_tweets.parquet")
    splits = make_splits(raw_df, dedup_df, seed=42)

    results: dict[str, Any] = {
        "dataset": {
            "raw_rows": int(len(raw_df)),
            "dedup_rows": int(len(dedup_df)),
            "class_names": CLASS_NAMES,
        },
        "models": {},
    }

    # --- 1. Reproduce original naive notebook baseline (leaky vs honest grouped split) ---
    print("1/6 Benchmarking original naive XGBoost (leaky random split)...", flush=True)
    t0 = time.time()
    tr_r, te_r = splits["random_leaky"]
    # Simulate old notebook text (naive strip keeping RT/amp)
    naive_text = raw_df["raw_message"].str.replace(r"http\S+|www\S+|@\w+", "", regex=True)
    naive_vec = TfidfVectorizer(max_features=5000)
    X_tr_nr = naive_vec.fit_transform(naive_text.iloc[tr_r])
    X_te_nr = naive_vec.transform(naive_text.iloc[te_r])
    y_tr_nr = raw_df["label"].values[tr_r]
    y_te_nr = raw_df["label"].values[te_r]
    xgb_nr = XGBClassifier(n_estimators=200, max_depth=5, max_bin=64, random_state=42, n_jobs=2, tree_method="hist")
    xgb_nr.fit(X_tr_nr, y_tr_nr)
    probs_nr = xgb_nr.predict_proba(X_te_nr)
    m_nr = evaluate_predictions(y_te_nr, probs_nr)
    m_nr["split"] = "random_leaky"
    m_nr["train_seconds"] = round(time.time() - t0, 2)
    m_nr["note"] = "Reproduces old unigram TF-IDF(5000) + default XGBoost on leaky random split."
    results["models"]["legacy_xgb_random_leaky"] = m_nr
    print(f"    acc={m_nr['accuracy']:.4f}  macro_f1={m_nr['macro_f1']:.4f}  ({m_nr['train_seconds']}s)", flush=True)

    print("2/6 Benchmarking original naive XGBoost (honest grouped split)...", flush=True)
    t0 = time.time()
    tr_g, te_g = splits["group_honest"]
    naive_vec_g = TfidfVectorizer(max_features=5000)
    X_tr_ng = naive_vec_g.fit_transform(naive_text.iloc[tr_g])
    X_te_ng = naive_vec_g.transform(naive_text.iloc[te_g])
    y_tr_ng = raw_df["label"].values[tr_g]
    y_te_ng = raw_df["label"].values[te_g]
    xgb_ng = XGBClassifier(n_estimators=200, max_depth=5, max_bin=64, random_state=42, n_jobs=2, tree_method="hist")
    xgb_ng.fit(X_tr_ng, y_tr_ng)
    probs_ng = xgb_ng.predict_proba(X_te_ng)
    m_ng = evaluate_predictions(y_te_ng, probs_ng)
    m_ng["split"] = "group_honest"
    m_ng["train_seconds"] = round(time.time() - t0, 2)
    m_ng["note"] = "Same naive model evaluated with zero retweet/core-text leakage."
    results["models"]["legacy_xgb_group_honest"] = m_ng
    print(f"    acc={m_ng['accuracy']:.4f}  macro_f1={m_ng['macro_f1']:.4f}  ({m_ng['train_seconds']}s)", flush=True)

    # --- Primary clean deduplicated stratified split ---
    tr_d, te_d = splits["dedup_stratified"]
    df_tr = dedup_df.iloc[tr_d].reset_index(drop=True)
    df_te = dedup_df.iloc[te_d].reset_index(drop=True)
    y_tr = df_tr["label"].values
    y_te = df_te["label"].values

    X_tr, X_te, word_vec, char_vec = make_word_char_features(df_tr["clean_text"], df_te["clean_text"])
    print(f"    Linear feature matrix: train={X_tr.shape}, test={X_te.shape} (word={len(word_vec.vocabulary_)}, char={len(char_vec.vocabulary_)})", flush=True)

    # Separate compact 8k word (1,2) matrix for tree-based models (better regularization + fast convergence)
    tree_vec = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"[a-z0-9_]{2,}",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=8000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_tr_tree = tree_vec.fit_transform(df_tr["clean_text"])
    X_te_tree = tree_vec.transform(df_te["clean_text"])

    # --- 3. Logistic Regression (word+char, alpha tuning + temperature scaling) ---
    print("3/6 Training Logistic Regression (word+char TF-IDF, unweighted & balanced)...", flush=True)
    t0 = time.time()
    in_tr, in_va = train_test_split(np.arange(len(y_tr)), test_size=0.15, stratify=y_tr, random_state=42)

    best_lr_cfg = None
    best_lr_score = -1.0
    for cw in [None, "balanced"]:
        for c_val in [1.0, 2.0, 3.5]:
            clf = LogisticRegression(alpha=1.0 / c_val, class_weight=cw, max_iter=1000, random_state=42)
            clf.fit(X_tr[in_tr], y_tr[in_tr])
            va_probs = clf.predict_proba(X_tr[in_va])
            score = 0.65 * f1_score(y_tr[in_va], va_probs.argmax(axis=1), average="macro") + 0.35 * accuracy_score(y_tr[in_va], va_probs.argmax(axis=1))
            if score > best_lr_score:
                best_lr_score = score
                best_lr_cfg = (cw, c_val)

    lr_unw = LogisticRegression(alpha=0.5, class_weight=None, max_iter=1000, random_state=42)
    lr_unw.fit(X_tr, y_tr)
    m_lr_unw = evaluate_predictions(y_te, lr_unw.predict_proba(X_te))
    m_lr_unw["split"] = "dedup_stratified"
    m_lr_unw["params"] = {"alpha": 0.5, "class_weight": None, "word_ngrams": [1, 2], "char_wb_ngrams": [3, 5]}
    results["models"]["logreg_word_char_unweighted"] = m_lr_unw
    print(f"    LogReg unweighted: acc={m_lr_unw['accuracy']:.4f}  macro_f1={m_lr_unw['macro_f1']:.4f}  ece={m_lr_unw['ece']:.4f}", flush=True)

    best_cw, best_c = best_lr_cfg
    best_alpha = 1.0 / best_c
    lr_cal_fit = LogisticRegression(alpha=best_alpha, class_weight=best_cw, max_iter=1000, random_state=42)
    lr_cal_fit.fit(X_tr[in_tr], y_tr[in_tr])
    va_logits = lr_cal_fit.decision_function(X_tr[in_va])
    temp_T = fit_temperature(va_logits, y_tr[in_va])

    lr_final = LogisticRegression(alpha=best_alpha, class_weight=best_cw, max_iter=1000, random_state=42)
    lr_final.fit(X_tr, y_tr)
    raw_te_probs = lr_final.predict_proba(X_te)
    cal_te_probs = softmax_temp(lr_final.decision_function(X_te), temp_T)
    m_lr = evaluate_predictions(y_te, cal_te_probs)
    m_lr["ece_before_temperature_scaling"] = compute_ece(raw_te_probs, y_te)
    m_lr["temperature"] = round(temp_T, 4)
    m_lr["split"] = "dedup_stratified"
    m_lr["train_seconds"] = round(time.time() - t0, 2)
    m_lr["params"] = {"alpha": round(best_alpha, 4), "class_weight": best_cw, "word_ngrams": [1, 2], "char_wb_ngrams": [3, 5]}
    m_lr["slices"] = compute_slice_metrics(df_te, y_te, cal_te_probs)
    results["models"]["logreg_word_char_calibrated"] = m_lr
    print(f"    LogReg best ({best_cw}, alpha={best_alpha:.3f}, T={temp_T:.3f}): acc={m_lr['accuracy']:.4f}  macro_f1={m_lr['macro_f1']:.4f}  ece={m_lr['ece']:.4f} (was {m_lr['ece_before_temperature_scaling']:.4f})", flush=True)

    # --- 4. Calibrated LinearSVC (word+char TF-IDF) ---
    print("4/6 Training Calibrated LinearSVC (word+char TF-IDF)...", flush=True)
    t0 = time.time()
    svc_base = LinearSVC(C=0.4, class_weight="balanced", random_state=42)
    svc_cal = CalibratedClassifierCV(svc_base, cv=3, method="sigmoid")
    svc_cal.fit(X_tr, y_tr)
    svc_probs = svc_cal.predict_proba(X_te)
    m_svc = evaluate_predictions(y_te, svc_probs)
    m_svc["split"] = "dedup_stratified"
    m_svc["train_seconds"] = round(time.time() - t0, 2)
    m_svc["params"] = {"C": 0.4, "class_weight": "balanced", "calibration": "sigmoid_cv3"}
    m_svc["slices"] = compute_slice_metrics(df_te, y_te, svc_probs)
    results["models"]["calibrated_linear_svc"] = m_svc
    print(f"    LinearSVC: acc={m_svc['accuracy']:.4f}  macro_f1={m_svc['macro_f1']:.4f}  ece={m_svc['ece']:.4f}  ({m_svc['train_seconds']}s)", flush=True)

    # --- 5. Tuned XGBoost with early stopping + sample weighting ---
    print("5/6 Training tuned XGBoost (native .ubj export)...", flush=True)
    t0 = time.time()
    sw_tr = np.sqrt(compute_sample_weight("balanced", y_tr[in_tr]))
    sw_va = np.sqrt(compute_sample_weight("balanced", y_tr[in_va]))
    xgb_tuned = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.25,
        max_bin=64,
        min_child_weight=2,
        reg_lambda=2.0,
        tree_method="hist",
        eval_metric="mlogloss",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=2,
    )
    xgb_tuned.fit(
        X_tr_tree[in_tr], y_tr[in_tr],
        sample_weight=sw_tr,
        eval_set=[(X_tr_tree[in_va], y_tr[in_va])],
        sample_weight_eval_set=[sw_va],
        verbose=False,
    )
    xgb_probs = xgb_tuned.predict_proba(X_te_tree)
    m_xgb = evaluate_predictions(y_te, xgb_probs)
    m_xgb["split"] = "dedup_stratified"
    m_xgb["best_iteration"] = int(xgb_tuned.best_iteration)
    m_xgb["train_seconds"] = round(time.time() - t0, 2)
    m_xgb["params"] = {"max_depth": 5, "learning_rate": 0.1, "features": 8000, "sample_weight": "sqrt_balanced"}
    m_xgb["slices"] = compute_slice_metrics(df_te, y_te, xgb_probs)
    results["models"]["xgb_tuned_word_char"] = m_xgb
    xgb_path = MODELS_DIR / "xgb_model.ubj"
    xgb_tuned.get_booster().save_model(str(xgb_path))
    print(f"    XGB tuned (iter={xgb_tuned.best_iteration}): acc={m_xgb['accuracy']:.4f}  macro_f1={m_xgb['macro_f1']:.4f}  ({m_xgb['train_seconds']}s)", flush=True)

    # --- 6. Tuned LightGBM ---
    print("6/6 Training tuned LightGBM (native .txt export)...", flush=True)
    t0 = time.time()
    from lightgbm import early_stopping as lgb_early_stopping
    sw_all_lgb = np.sqrt(compute_sample_weight("balanced", y_tr[in_tr]))
    lgbm = LGBMClassifier(
        objective="multiclass",
        num_class=NUM_CLASSES,
        n_estimators=320,
        learning_rate=0.09,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.25,
        reg_lambda=2.0,
        min_child_samples=25,
        force_col_wise=True,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    lgbm.fit(
        X_tr_tree[in_tr], y_tr[in_tr],
        sample_weight=sw_all_lgb,
        eval_set=[(X_tr_tree[in_va], y_tr[in_va])],
        eval_sample_weight=[sw_va],
        callbacks=[lgb_early_stopping(20, verbose=False)],
    )
    lgbm_probs = lgbm.predict_proba(X_te_tree)
    m_lgb = evaluate_predictions(y_te, lgbm_probs)
    m_lgb["split"] = "dedup_stratified"
    m_lgb["train_seconds"] = round(time.time() - t0, 2)
    m_lgb["params"] = {"num_leaves": 31, "learning_rate": 0.09, "features": 8000, "sample_weight": "sqrt_balanced"}
    m_lgb["slices"] = compute_slice_metrics(df_te, y_te, lgbm_probs)
    results["models"]["lgbm_tuned_word_char"] = m_lgb
    lgb_path = MODELS_DIR / "lgbm_model.txt"
    lgbm.booster_.save_model(str(lgb_path))
    print(f"    LightGBM: acc={m_lgb['accuracy']:.4f}  macro_f1={m_lgb['macro_f1']:.4f}  ({m_lgb['train_seconds']}s)", flush=True)

    # --- Chronological temporal drift check on our exportable LogReg ---
    tr_c, te_c = splits["chronological"]
    X_tr_c, X_te_c, _, _ = make_word_char_features(
        dedup_df.iloc[tr_c]["clean_text"], dedup_df.iloc[te_c]["clean_text"]
    )
    lr_chrono = LogisticRegression(alpha=best_alpha, class_weight=best_cw, max_iter=1000, random_state=42)
    lr_chrono.fit(X_tr_c, dedup_df["label"].values[tr_c])
    ch_probs = softmax_temp(lr_chrono.decision_function(X_te_c), temp_T)
    m_chrono = evaluate_predictions(dedup_df["label"].values[te_c], ch_probs)
    m_chrono["split"] = "chronological"
    m_chrono["test_date_range"] = {
        "min": dedup_df.iloc[te_c]["created_utc"].min().isoformat(),
        "max": dedup_df.iloc[te_c]["created_utc"].max().isoformat(),
    }
    results["models"]["logreg_chronological_drift"] = m_chrono
    print(f"    Chronological drift test: acc={m_chrono['accuracy']:.4f}  macro_f1={m_chrono['macro_f1']:.4f}")

    # --- Check ensemble blend (LogReg + LinearSVC + XGB) for ceiling reference ---
    ens_probs = 0.45 * cal_te_probs + 0.30 * svc_probs + 0.25 * xgb_probs
    m_ens = evaluate_predictions(y_te, ens_probs)
    m_ens["split"] = "dedup_stratified"
    m_ens["note"] = "Soft-vote blend: 0.45 LogReg + 0.30 Calibrated LinearSVC + 0.25 Tuned XGBoost."
    results["models"]["ensemble_classic_blend"] = m_ens
    print(f"    Classic Ensemble: acc={m_ens['accuracy']:.4f}  macro_f1={m_ens['macro_f1']:.4f}  ece={m_ens['ece']:.4f}")

    # --- Export portable browser JSON model (calibrated LogReg) ---
    # Export a clean balanced-or-best linear model so browser & Python match exactly!
    json_path = MODELS_DIR / "linear_tfidf.json"
    export_meta = {
        "model_name": "logreg_word_char_calibrated",
        "accuracy": m_lr["accuracy"],
        "macro_f1": m_lr["macro_f1"],
        "weighted_f1": m_lr["weighted_f1"],
        "ece": m_lr["ece"],
        "class_weight": str(best_cw),
        "C": best_c,
        "trained_rows": int(len(df_tr)),
        "test_rows": int(len(df_te)),
    }
    export_linear_model(
        output_path=json_path,
        word_vec=word_vec,
        char_vec=char_vec,
        coef=lr_final.coef_,
        intercept=lr_final.intercept_,
        temperature=temp_T,
        metadata=export_meta,
    )
    raw_bytes = json_path.read_bytes()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    print(f"    Exported {json_path.name}: {len(raw_bytes)/1024:.1f} KB raw, {len(gz_bytes)/1024:.1f} KB gzipped")

    # Save real high-confidence error samples from held-out test set for Model Lab transparency
    preds_lr = np.argmax(cal_te_probs, axis=1)
    confs_lr = np.max(cal_te_probs, axis=1)
    wrong_idx = np.where(preds_lr != y_te)[0]
    top_wrong = wrong_idx[np.argsort(-confs_lr[wrong_idx])][:30]
    error_examples = []
    for i in top_wrong:
        error_examples.append(
            {
                "text": str(df_te.iloc[i]["repaired_text"])[:240],
                "true_label": CLASS_NAMES[int(y_te[i])],
                "pred_label": CLASS_NAMES[int(preds_lr[i])],
                "confidence": round(float(confs_lr[i]), 3),
                "date": df_te.iloc[i]["created_utc"].strftime("%Y-%m-%d"),
            }
        )
    results["error_examples"] = error_examples
    results["portable_export"] = {
        "path": "models/linear_tfidf.json",
        "raw_kb": round(len(raw_bytes) / 1024, 1),
        "gzip_kb": round(len(gz_bytes) / 1024, 1),
        "n_word_features": int(len(word_vec.vocabulary_)),
        "n_char_features": int(len(char_vec.vocabulary_)),
    }

    # Save test predictions for offline comparison plots
    np.savez_compressed(
        PROCESSED_DIR / "test_predictions.npz",
        y_true=y_te,
        logreg_probs=cal_te_probs,
        svc_probs=svc_probs,
        xgb_probs=xgb_probs,
        lgbm_probs=lgbm_probs,
    )

    metrics_path = REPORTS_DIR / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved complete benchmark metrics to {metrics_path}")


if __name__ == "__main__":
    main()
