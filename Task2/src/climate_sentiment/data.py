"""Dataset loading, Snowflake timestamps, deduplication, and leakage-free splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .labels import RAW_TO_INDEX, RAW_TO_NAME
from .text import (
    extract_core_text,
    extract_hashtags,
    is_retweet,
    normalize_for_classic,
    normalize_for_transformer,
    repair_text,
)

TWITTER_EPOCH_MS = 1288834974657


def snowflake_to_utc(tweet_id: int | str) -> pd.Timestamp:
    """Decode a Twitter Snowflake ID into a UTC pandas Timestamp."""
    try:
        tid = int(tweet_id)
        ts_ms = TWITTER_EPOCH_MS + (tid >> 22)
        return pd.Timestamp(ts_ms, unit="ms", tz="UTC")
    except (TypeError, ValueError):
        return pd.NaT


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_clean_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the raw climate CSV and add repaired/normalized fields and group metadata."""
    df = pd.read_csv(csv_path)
    expected_cols = {"sentiment", "message", "tweetid"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    df = df.copy()
    df["sentiment"] = df["sentiment"].astype(int)
    df["label"] = df["sentiment"].map(RAW_TO_INDEX).astype(int)
    df["label_name"] = df["sentiment"].map(RAW_TO_NAME)
    df["raw_message"] = df["message"].astype(str)
    df["repaired_text"] = df["raw_message"].map(repair_text)
    df["is_retweet"] = df["raw_message"].map(is_retweet)
    df["has_url"] = df["raw_message"].str.contains(r"https?://|www\.", case=False, regex=True)
    df["has_mojibake"] = df["raw_message"].str.contains(r"[ÃâÂ]", regex=True)
    df["has_corrupt_apostrophe"] = df["raw_message"].str.contains(r"\$q\$", case=False, regex=True)
    df["has_html_entity"] = df["raw_message"].str.contains(r"&(?:amp|lt|gt|quot|#\d+);", regex=True)
    df["core_text"] = df["raw_message"].map(extract_core_text)
    df["clean_text"] = df["raw_message"].map(normalize_for_classic)
    df["transformer_text"] = df["raw_message"].map(normalize_for_transformer)
    df["hashtags"] = df["raw_message"].map(extract_hashtags)
    df["created_utc"] = df["tweetid"].map(snowflake_to_utc)

    # Mark exact-core-text group size & label conflicts
    group_sizes = df.groupby("core_text")["tweetid"].transform("count")
    df["core_group_size"] = group_sizes

    n_unique_labels = df.groupby("core_text")["label"].transform("nunique")
    df["has_label_conflict"] = n_unique_labels > 1

    # Fallback group key for empty core texts so unrelated empties aren't merged
    empty_mask = df["core_text"] == ""
    df.loc[empty_mask, "core_text"] = "__empty_" + df.loc[empty_mask, "tweetid"].astype(str)
    df.loc[empty_mask, "core_group_size"] = 1
    df.loc[empty_mask, "has_label_conflict"] = False

    return df


def build_deduplicated_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse core-text duplicate tweets by majority vote; return (dedup_df, conflicts_df).

    Ties are broken deterministically by keeping the earliest tweet's label.
    Non-empty clean texts only are retained for modeling.
    """
    ordered = df.sort_values("created_utc").reset_index(drop=True)

    # Build a gallery of conflicting core texts (useful for transparency / UI)
    conflict_rows = []
    for core, grp in ordered[ordered["has_label_conflict"]].groupby("core_text"):
        counts = grp["label_name"].value_counts().to_dict()
        examples = grp[["raw_message", "repaired_text", "label_name", "tweetid"]].drop_duplicates("raw_message").head(4)
        conflict_rows.append(
            {
                "core_text": core,
                "n_tweets": int(len(grp)),
                "label_counts": counts,
                "sample_text": examples["repaired_text"].iloc[0],
            }
        )
    conflicts_df = pd.DataFrame(conflict_rows)
    if not conflicts_df.empty:
        conflicts_df = conflicts_df.sort_values("n_tweets", ascending=False).reset_index(drop=True)

    # Majority-vote label per core text (tie -> earliest occurrence)
    def pick_majority_label(series: pd.Series) -> int:
        vc = series.value_counts()
        top_count = vc.iloc[0]
        tied = set(vc[vc == top_count].index.tolist())
        for val in series:
            if val in tied:
                return int(val)
        return int(series.iloc[0])

    grouped_label = ordered.groupby("core_text", sort=False)["label"].agg(pick_majority_label)
    rep = ordered.drop_duplicates("core_text", keep="first").copy()
    rep["label"] = rep["core_text"].map(grouped_label).astype(int)
    idx_to_raw = {0: -1, 1: 0, 2: 1, 3: 2}
    idx_to_name = {0: "Anti", 1: "Neutral", 2: "Pro", 3: "News"}
    rep["sentiment"] = rep["label"].map(idx_to_raw)
    rep["label_name"] = rep["label"].map(idx_to_name)
    rep["was_conflict"] = rep["has_label_conflict"]

    # Drop completely empty normalized texts
    rep = rep[rep["clean_text"].str.len() > 0].reset_index(drop=True)
    return rep, conflicts_df


def make_splits(raw_df: pd.DataFrame, dedup_df: pd.DataFrame, seed: int = 42) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Create three evaluation splits for honest benchmarking:

    1. `random_leaky`: naive stratified 80/20 on full raw_df (reproduces old notebook leak)
    2. `group_honest`: StratifiedGroupKFold (5-fold, fold 0 = 20%) on full raw_df grouped by core_text
    3. `dedup_stratified`: stratified 80/20 on deduplicated unique tweets (primary clean benchmark)
    4. `chronological`: oldest 80% -> newest 20% on deduplicated unique tweets (temporal drift test)
    """
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Leaky random split (same as original notebook)
    idx_raw = np.arange(len(raw_df))
    tr_r, te_r = train_test_split(
        idx_raw, test_size=0.2, stratify=raw_df["label"].values, random_state=seed
    )
    splits["random_leaky"] = (tr_r, te_r)

    # 2. Honest grouped split on full raw_df (no retweet/core_text leakage)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_g, te_g = next(sgkf.split(raw_df, raw_df["label"].values, groups=raw_df["core_text"].values))
    splits["group_honest"] = (tr_g, te_g)

    # 3. Clean deduplicated stratified 80/20 split (primary benchmark)
    idx_dedup = np.arange(len(dedup_df))
    tr_d, te_d = train_test_split(
        idx_dedup, test_size=0.2, stratify=dedup_df["label"].values, random_state=seed
    )
    splits["dedup_stratified"] = (tr_d, te_d)

    # 4. Chronological split on deduplicated tweets (train oldest 80%, test newest 20%)
    chrono_order = np.argsort(dedup_df["created_utc"].dt.tz_convert(None).to_numpy())
    cutoff = int(len(chrono_order) * 0.8)
    splits["chronological"] = (chrono_order[:cutoff], chrono_order[cutoff:])

    return splits
