"""Single source of truth for climate tweet text repair, normalization, and tokenization.

The classic linear model exporter and TypeScript browser runtime mirror
`normalize_for_classic` and `extract_classic_tokens` verbatim so Python and
browser predictions match closely with zero train-serve skew.
"""

from __future__ import annotations

import html
import re
import unicodedata

import ftfy

# Common English contractions normalized while preserving negations.
# Applied after `$q$` -> `'` and curly-apostrophe normalization.
CONTRACTIONS: dict[str, str] = {
    "can't": "can not",
    "cannot": "can not",
    "won't": "will not",
    "shan't": "shall not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "mustn't": "must not",
    "ain't": "is not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "here's": "here is",
    "what's": "what is",
    "who's": "who is",
    "he's": "he is",
    "she's": "she is",
    "we're": "we are",
    "they're": "they are",
    "you're": "you are",
    "i'm": "i am",
    "we've": "we have",
    "they've": "they have",
    "you've": "you have",
    "i've": "i have",
    "we'll": "we will",
    "they'll": "they will",
    "you'll": "you will",
    "i'll": "i will",
    "let's": "let us",
    "y'all": "you all",
    "im": "i am",
    "dont": "do not",
    "doesnt": "does not",
    "didnt": "did not",
    "isnt": "is not",
    "arent": "are not",
    "wasnt": "was not",
    "werent": "were not",
    "cant": "can not",
    "wont": "will not",
    "shouldnt": "should not",
    "wouldnt": "would not",
    "couldnt": "could not",
    "havent": "have not",
    "hasnt": "has not",
}

_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)
_RT_PREFIX_RE = re.compile(r"^\s*RT\s+@\w+:?\s*", flags=re.IGNORECASE)
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|\bhtt[ps]*(?:…|\.{2,})|\bhttps?:?(?:…|\.{2,}))", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
_CAMEL_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_ELLIPSIS_RE = re.compile(r"(?:…|\.{3,})")
_MULTI_SPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_NON_TOKEN_RE = re.compile(r"[^a-z0-9_ ]+")
_ELONGATED_RE = re.compile(r"([a-z])\1{2,}")

# Classic model regex matches lowercase alphanumeric/underscore tokens >= 2 chars
# plus explicit special marker tokens like __url__, __user__, __excl__, __quest__.
CLASSIC_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")

# Distinctive display words excluded only from lexical visualization plots (not classification)
VIZ_STOPWORDS: frozenset[str] = frozenset(
    {
        "__url__", "__user__", "__excl__", "__quest__", "rt", "amp",
        "the", "and", "for", "that", "this", "with", "you", "are", "from", "have",
        "has", "was", "were", "will", "would", "could", "should", "been", "being",
        "not", "but", "what", "when", "where", "who", "how", "why", "all", "can",
        "just", "our", "out", "your", "their", "they", "them", "his", "her", "she",
        "its", "into", "over", "about", "more", "some", "than", "then", "also",
        "one", "two", "now", "new", "via", "get", "got", "going", "say", "says",
        "said", "like", "know", "think", "see", "make", "made", "still", "even",
        "very", "too", "only", "back", "there", "here", "does", "did", "doing",
        "don", "had", "hasn", "haven", "isn", "aren", "wasn", "weren", "wouldn",
        "couldn", "shouldn", "must", "may", "might", "much", "many", "most",
        "any", "each", "every", "both", "few", "own", "same", "other", "such",
        "no", "nor", "yes", "yet", "off", "down", "way", "day", "year", "years",
        "time", "today", "people", "world", "want", "need", "let", "really",
        "climate", "change", "global", "warming", "climatechange", "globalwarming",
        "http", "https", "htt", "co", "com", "www",
    }
)


def split_hashtag(tag: str) -> str:
    """Split CamelCase hashtags while keeping lowercase words intact."""
    s = tag.replace("_", " ")
    s = _CAMEL_2_RE.sub(r"\1 \2", s)
    s = _CAMEL_1_RE.sub(r"\1 \2", s)
    return s.strip()


def repair_text(raw: str) -> str:
    """Repair dataset encoding artifacts without destroying sentiment cues."""
    if not isinstance(raw, str):
        raw = "" if raw is None else str(raw)
    # Dataset stores corrupted apostrophes as `$q$` in ~2,000 tweets.
    text = raw.replace("$q$", "'").replace("$Q$", "'")
    # Fix double/triple-encoded UTF-8 mojibake (e.g. `httÃ¢â‚¬Â¦` -> `htt…`).
    text = ftfy.fix_text(text, normalization="NFKC")
    # Unescape HTML entities (e.g. `&amp;` -> `&`, `&quot;` -> `"`).
    text = html.unescape(text)
    # Second pass catches rare mojibake inside unescaped entities.
    text = ftfy.fix_text(text, normalization="NFKC")
    text = _CONTROL_RE.sub("", text)
    # Unify curly quotes / apostrophes to ASCII.
    text = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    # Strip residual triple-encoded quote bytes (e.g. `â€\uf19d`) & private-use chars.
    text = re.sub(r"â€[\u0080-\u00ff\ue000-\uf8ff]?", '"', text)
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    # Collapse residual encoding noise markers if any remain.
    text = text.replace("\ufffd", " ")
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def is_retweet(raw: str) -> bool:
    """Return True if the raw tweet begins with an `RT @user` prefix."""
    return bool(_RT_PREFIX_RE.match(raw or ""))


def extract_hashtags(raw: str) -> list[str]:
    """Extract clean, lowercased hashtags from repaired tweet text."""
    repaired = repair_text(raw)
    # Remove URLs before extracting so `#anchor` fragments don't pollute hashtags.
    no_urls = _URL_RE.sub(" ", repaired)
    tags: list[str] = []
    for match in _HASHTAG_RE.findall(no_urls):
        clean = match.lower()
        # Filter single-char or non-ASCII mojibake remnants.
        if len(clean) >= 2 and re.match(r"^[a-z][a-z0-9_]*$", clean):
            tags.append(clean)
    return tags


def extract_core_text(raw: str) -> str:
    """Canonical deduplication key: repairs text, drops RT prefix, URLs, and extra spaces."""
    repaired = repair_text(raw)
    text = _RT_PREFIX_RE.sub("", repaired)
    text = _URL_RE.sub(" ", text)
    text = _ELLIPSIS_RE.sub(" ", text)
    text = text.lower()
    text = _NON_TOKEN_RE.sub(" ", text.replace("&", " and "))
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def normalize_for_transformer(raw: str) -> str:
    """Light normalization suited for Twitter-pretrained transformers (RoBERTa/DeBERTa).

    Matches the `cardiffnlp/twitter-roberta-base-sentiment-latest` convention:
    repaired text, RT prefix dropped, `@user` and `http` placeholders, punctuation
    and casing/emojis preserved so sarcasm and emphasis remain visible.
    """
    text = repair_text(raw)
    text = _RT_PREFIX_RE.sub("", text)
    text = _URL_RE.sub("http", text)
    text = _MENTION_RE.sub("@user", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def _expand_contractions(text: str) -> str:
    return _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0).lower()], text)


def normalize_for_classic(raw: str) -> str:
    """Deterministic tweet normalization shared by Python training and TS web inference.

    Preserves negation, hashtag meaning (split CamelCase), URL/mention presence,
    and exclamation/question cues while stripping RT prefixes, mojibake, and `&`.
    """
    text = repair_text(raw)
    text = _RT_PREFIX_RE.sub("", text)
    # Remove any standalone leading `rt` marker after repair
    text = re.sub(r"^\s*rt\s+", "", text, flags=re.IGNORECASE)
    text = _URL_RE.sub(" __url__ ", text)
    text = _MENTION_RE.sub(" __user__ ", text)
    # Replace hashtags with split readable words (e.g. #BeforeTheFlood -> before the flood)
    text = _HASHTAG_RE.sub(lambda m: " " + split_hashtag(m.group(1)) + " ", text)
    text = text.replace("&", " ")
    text = _ELLIPSIS_RE.sub(" ", text)
    # Encode emphasis markers before stripping punctuation
    text = re.sub(r"!+", " __excl__ ", text)
    text = re.sub(r"\?+", " __quest__ ", text)
    # Expand contractions before stripping apostrophes so negations stay intact
    text = _expand_contractions(text)
    text = text.lower()
    # Fold accented Latin chars to ASCII for consistent vocab matching
    text = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )
    text = text.replace("'", "")
    text = _NON_TOKEN_RE.sub(" ", text)
    # Collapse 3+ repeated letters (e.g. "sooooo" -> "soo", "hoaxxxx" -> "hoaxx")
    text = _ELONGATED_RE.sub(r"\1\1", text)
    # Drop stray standalone "rt" tokens only if flanked by spaces? No, keep deterministic:
    tokens = [tok for tok in CLASSIC_TOKEN_RE.findall(text) if tok != "rt" and tok != "amp"]
    return " ".join(tokens)


def extract_word_ngrams(normalized_text: str, ngram_max: int = 2) -> list[str]:
    """Extract word n-grams using the exact same rules as the TypeScript runtime."""
    tokens = normalized_text.split()
    out: list[str] = list(tokens)
    if ngram_max >= 2:
        for i in range(len(tokens) - 1):
            out.append(f"{tokens[i]} {tokens[i + 1]}")
    if ngram_max >= 3:
        for i in range(len(tokens) - 2):
            out.append(f"{tokens[i]} {tokens[i + 1]} {tokens[i + 2]}")
    return out
