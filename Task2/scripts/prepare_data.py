"""Step 1: Clean, repair, deduplicate, and audit the raw climate tweet dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from climate_sentiment.data import (  # noqa: E402
    build_deduplicated_dataset,
    file_sha256,
    load_and_clean_dataset,
    make_splits,
)
from climate_sentiment.labels import CLASS_NAMES  # noqa: E402

RAW_CSV = ROOT / "data" / "twitter_sentiment_data.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_PATH = ROOT / "reports" / "data_audit.json"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw dataset: {RAW_CSV}")
    raw_df = load_and_clean_dataset(RAW_CSV)
    dedup_df, conflicts_df = build_deduplicated_dataset(raw_df)
    splits = make_splits(raw_df, dedup_df, seed=42)

    # Measure exact leakage on the naive random split vs honest grouped split
    tr_r, te_r = splits["random_leaky"]
    tr_r_cores = set(raw_df.iloc[tr_r]["core_text"])
    leaked_random = int(raw_df.iloc[te_r]["core_text"].isin(tr_r_cores).sum())

    tr_g, te_g = splits["group_honest"]
    tr_g_cores = set(raw_df.iloc[tr_g]["core_text"])
    leaked_group = int(raw_df.iloc[te_g]["core_text"].isin(tr_g_cores).sum())

    # Optional lightweight language check on a stratified sample (fast & deterministic)
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 42
    sample_texts = dedup_df.sample(n=min(1500, len(dedup_df)), random_state=42)["repaired_text"].tolist()
    non_en = 0
    checked = 0
    for txt in sample_texts:
        if len(txt) < 25:
            continue
        try:
            lang = detect(txt)
            checked += 1
            if lang != "en":
                non_en += 1
        except Exception:
            pass

    raw_counts = raw_df["label_name"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
    dedup_counts = dedup_df["label_name"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
    rt_rate_by_class = {
        name: round(float(raw_df.loc[raw_df["label_name"] == name, "is_retweet"].mean()), 4)
        for name in CLASS_NAMES
    }
    url_rate_by_class = {
        name: round(float(raw_df.loc[raw_df["label_name"] == name, "has_url"].mean()), 4)
        for name in CLASS_NAMES
    }

    # Verify lexical terms honestly (checking 'hoax', 'scam', etc.)
    lower_raw = raw_df["repaired_text"].str.lower()
    lexical_check = {}
    for term in ["hoax", "scam", "fake science", "renewable", "sustainable", "emissions", "carbon"]:
        sub = raw_df[lower_raw.str.contains(rf"\b{term}\b", regex=True)]
        vc = sub["label_name"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
        lexical_check[term] = {"total": int(len(sub)), "counts": {k: int(v) for k, v in vc.items()}}

    audit = {
        "raw_csv_sha256": file_sha256(RAW_CSV),
        "raw_rows": int(len(raw_df)),
        "dedup_rows": int(len(dedup_df)),
        "duplicates_collapsed": int(len(raw_df) - len(dedup_df)),
        "duplicate_pct": round(float((len(raw_df) - len(dedup_df)) / len(raw_df) * 100), 2),
        "exact_raw_duplicates": int(raw_df["raw_message"].duplicated().sum()),
        "conflicting_core_groups": int(len(conflicts_df)),
        "date_range": {
            "min_utc": raw_df["created_utc"].min().isoformat(),
            "max_utc": raw_df["created_utc"].max().isoformat(),
        },
        "data_quality_issues": {
            "retweets": int(raw_df["is_retweet"].sum()),
            "retweet_pct": round(float(raw_df["is_retweet"].mean() * 100), 2),
            "with_urls": int(raw_df["has_url"].sum()),
            "url_pct": round(float(raw_df["has_url"].mean() * 100), 2),
            "with_mojibake": int(raw_df["has_mojibake"].sum()),
            "mojibake_pct": round(float(raw_df["has_mojibake"].mean() * 100), 2),
            "with_corrupt_apostrophe_q": int(raw_df["has_corrupt_apostrophe"].sum()),
            "with_html_entities": int(raw_df["has_html_entity"].sum()),
            "estimated_non_english_pct": round(float(non_en / max(checked, 1) * 100), 2),
            "non_english_sample_checked": checked,
        },
        "split_leakage_audit": {
            "random_split_test_size": int(len(te_r)),
            "random_split_leaked_rows": leaked_random,
            "random_split_leakage_pct": round(float(leaked_random / len(te_r) * 100), 2),
            "group_split_test_size": int(len(te_g)),
            "group_split_leaked_rows": leaked_group,
            "group_split_leakage_pct": round(float(leaked_group / len(te_g) * 100), 2),
        },
        "raw_class_counts": {k: int(v) for k, v in raw_counts.items()},
        "dedup_class_counts": {k: int(v) for k, v in dedup_counts.items()},
        "imbalance_ratio_pro_to_anti_raw": round(float(raw_counts["Pro"] / raw_counts["Anti"]), 2),
        "imbalance_ratio_pro_to_anti_dedup": round(float(dedup_counts["Pro"] / dedup_counts["Anti"]), 2),
        "retweet_rate_by_class": rt_rate_by_class,
        "url_rate_by_class": url_rate_by_class,
        "lexical_reality_check": lexical_check,
        "top_conflicts": conflicts_df.head(20).to_dict(orient="records"),
    }

    # Save parquet datasets locally (gitignored) + small JSON audit committed
    raw_df.to_parquet(PROCESSED_DIR / "raw_repaired.parquet", index=False)
    dedup_df.to_parquet(PROCESSED_DIR / "dedup_tweets.parquet", index=False)
    conflicts_df.to_json(PROCESSED_DIR / "conflicts.json", orient="records", indent=2)
    with AUDIT_PATH.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print(f"Raw rows: {audit['raw_rows']:,} -> Deduplicated: {audit['dedup_rows']:,} ({audit['duplicates_collapsed']:,} collapsed)")
    print(f"Conflicting core groups: {audit['conflicting_core_groups']}")
    print(f"Random split leakage: {leaked_random:,}/{len(te_r):,} ({audit['split_leakage_audit']['random_split_leakage_pct']}%) vs Group split leakage: {leaked_group}")
    print(f"Estimated non-English share (n={checked}): {audit['data_quality_issues']['estimated_non_english_pct']}%")
    print(f"Hoax tweets breakdown: {lexical_check['hoax']}")
    print(f"Saved audit to {AUDIT_PATH}")


if __name__ == "__main__":
    main()
