import pandas as pd

from climate_sentiment.data import build_deduplicated_dataset, make_splits, snowflake_to_utc


def _sample_df():
    rows = []
    base_id = 793124211518832641
    for i in range(60):
        sent = [-1, 0, 1, 2][i % 4]
        msg = f"RT @user{i}: Unique climate message number {i} https://t.co/x{i}"
        if i in (0, 4, 8):
            msg = f"RT @user{i}: Repeated viral climate tweet https://t.co/x{i}"
            sent = 1
        if i == 12:
            msg = "RT @user12: Repeated viral climate tweet https://t.co/z12"
            sent = 0  # conflicting label
        rows.append(
            {
                "sentiment": sent,
                "label": {-1: 0, 0: 1, 1: 2, 2: 3}[sent],
                "label_name": {-1: "Anti", 0: "Neutral", 1: "Pro", 2: "News"}[sent],
                "raw_message": msg,
                "repaired_text": msg,
                "core_text": "repeated viral climate tweet" if i in (0, 4, 8, 12) else f"unique climate message number {i}",
                "clean_text": "repeated viral climate tweet" if i in (0, 4, 8, 12) else f"unique climate message number {i}",
                "tweetid": base_id + i * 100000000000,
                "created_utc": snowflake_to_utc(base_id + i * 100000000000),
                "has_label_conflict": i in (0, 4, 8, 12),
            }
        )
    return pd.DataFrame(rows)


def test_snowflake_decoding():
    ts = snowflake_to_utc(793124211518832641)
    assert ts.year == 2016
    assert ts.tz is not None


def test_group_split_has_zero_core_text_leakage():
    raw_df = _sample_df()
    dedup_df, conflicts_df = build_deduplicated_dataset(raw_df)
    assert len(dedup_df) == len(raw_df) - 3
    assert len(conflicts_df) == 1
    assert conflicts_df.iloc[0]["n_tweets"] == 4

    splits = make_splits(raw_df, dedup_df, seed=42)
    tr_g, te_g = splits["group_honest"]
    assert set(raw_df.iloc[tr_g]["core_text"]).isdisjoint(set(raw_df.iloc[te_g]["core_text"]))

    tr_c, te_c = splits["chronological"]
    assert dedup_df.iloc[tr_c]["created_utc"].max() <= dedup_df.iloc[te_c]["created_utc"].min()
