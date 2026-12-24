from climate_sentiment.text import (
    extract_core_text,
    extract_hashtags,
    is_retweet,
    normalize_for_classic,
    normalize_for_transformer,
    repair_text,
    split_hashtag,
)


def test_repair_mojibake_and_corrupt_apostrophe():
    raw = "RT @user: It$q$s &amp; we$q$re watching httÃ¢â‚¬Â¦"
    fixed = repair_text(raw)
    assert "$q$" not in fixed
    assert "&amp;" not in fixed
    assert "Ã" not in fixed
    assert "It's" in fixed
    assert "we're" in fixed
    assert fixed.endswith("...")


def test_classic_preserves_negation_and_removes_rt_and_amp():
    txt = "RT @News: Climate change is NOT a hoax &amp; we don$q$t ignore #BeforeTheFlood!"
    cleaned = normalize_for_classic(txt)
    tokens = cleaned.split()
    assert "rt" not in tokens
    assert "amp" not in tokens
    assert "not" in tokens
    assert "hoax" in tokens
    assert "before" in tokens and "flood" in tokens
    assert "__excl__" in tokens
    assert "__user__" not in tokens  # leading RT @News stripped


def test_case_insensitive_stopwords_and_hashtag_parity():
    t1 = "The Renewable energy transition is working #ActOnClimate"
    t2 = "the renewable energy transition is working #actonclimate"
    assert "act" in normalize_for_classic(t1)
    assert "climate" in normalize_for_classic(t1)
    assert "renewable" in normalize_for_classic(t1)
    assert "renewable" in normalize_for_classic(t2)


def test_split_hashtag():
    assert split_hashtag("BeforeTheFlood") == "Before The Flood"
    assert split_hashtag("COP22") == "COP22"
    assert split_hashtag("ActOnClimate") == "Act On Climate"


def test_extract_hashtags_lowercased_and_clean():
    raw = "Join #ClimateChange and #climatechange + #COP22 https://example.com/#anchor"
    tags = extract_hashtags(raw)
    assert tags == ["climatechange", "climatechange", "cop22"]


def test_core_text_collapses_retweets_and_urls():
    a = "RT @Alice: Climate change is real! https://t.co/abc123"
    b = "RT @Bob: Climate change is real! https://t.co/xyz789"
    assert extract_core_text(a) == extract_core_text(b)
    assert is_retweet(a) is True
    assert is_retweet("Climate change is real") is False


def test_transformer_normalization_keeps_casing_and_punctuation():
    raw = "RT @NatGeo: Wow! #BeforeTheFlood is AMAZING https://t.co/abc @LeoDiCaprio"
    norm = normalize_for_transformer(raw)
    assert norm.startswith("Wow!")
    assert "@user" in norm
    assert "http" in norm
    assert "AMAZING" in norm
