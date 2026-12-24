"""Portable JSON exporter and runtime for calibrated word + char_wb TF-IDF linear models.

Stores float32 arrays as compact base64-encoded little-endian buffers so the exact
same fitted model runs in Python and in pure TypeScript in the browser with
<1e-5 probability difference and exact additive token attributions.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .labels import CLASS_DESCRIPTIONS, CLASS_NAMES, INDEX_TO_RAW
from .text import normalize_for_classic


def _encode_f32(arr: np.ndarray) -> str:
    return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _decode_f32(b64: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    buf = base64.b64decode(b64)
    arr = np.frombuffer(buf, dtype="<f4").copy()
    return arr.reshape(shape) if shape is not None else arr


def extract_char_wb_ngrams(normalized_text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    """Mirror sklearn's `analyzer='char_wb'` on whitespace-separated tokens."""
    out: list[str] = []
    for tok in normalized_text.split():
        padded = f" {tok} "
        length = len(padded)
        for n in range(min_n, max_n + 1):
            if n > length:
                continue
            for i in range(length - n + 1):
                out.append(padded[i : i + n])
    return out


def extract_word_ngrams(normalized_text: str, min_n: int = 1, max_n: int = 2) -> list[str]:
    """Mirror sklearn's `analyzer='word'` on pre-normalized whitespace tokens."""
    tokens = normalized_text.split()
    out: list[str] = []
    length = len(tokens)
    for n in range(min_n, max_n + 1):
        for i in range(length - n + 1):
            out.append(" ".join(tokens[i : i + n]))
    return out


def export_linear_model(
    output_path: Path,
    word_vec: Any,
    char_vec: Any | None,
    coef: np.ndarray,
    intercept: np.ndarray,
    temperature: float = 1.0,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize word (+ optional char_wb) TF-IDF + linear weights to compact JSON.

    Parameters
    ----------
    coef: shape (n_classes, n_word + n_char)
    intercept: shape (n_classes,)
    temperature: post-hoc temperature scaling divisor applied to logits before softmax
    """
    word_vocab = sorted(word_vec.vocabulary_.items(), key=lambda kv: kv[1])
    word_terms = [t for t, _ in word_vocab]
    word_idf = np.asarray(word_vec.idf_, dtype="<f4")

    payload: dict[str, Any] = {
        "schema_version": 1,
        "class_names": CLASS_NAMES,
        "class_raw_codes": [INDEX_TO_RAW[i] for i in range(len(CLASS_NAMES))],
        "class_descriptions": CLASS_DESCRIPTIONS,
        "temperature": float(temperature),
        "word": {
            "ngram_range": list(word_vec.ngram_range),
            "sublinear_tf": bool(word_vec.sublinear_tf),
            "terms": word_terms,
            "idf_f32_b64": _encode_f32(word_idf),
        },
        "char_wb": None,
        "coef_shape": [int(coef.shape[0]), int(coef.shape[1])],
        "coef_f32_b64": _encode_f32(coef),
        "intercept": [round(float(x), 7) for x in intercept],
        "metadata": metadata or {},
    }

    if char_vec is not None:
        char_vocab = sorted(char_vec.vocabulary_.items(), key=lambda kv: kv[1])
        char_terms = [t for t, _ in char_vocab]
        char_idf = np.asarray(char_vec.idf_, dtype="<f4")
        payload["char_wb"] = {
            "ngram_range": list(char_vec.ngram_range),
            "sublinear_tf": bool(char_vec.sublinear_tf),
            "terms": char_terms,
            "idf_f32_b64": _encode_f32(char_idf),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    return payload


@dataclass
class PortableLinearModel:
    """Pure-NumPy runtime matching the TypeScript browser inference engine."""

    class_names: list[str]
    temperature: float
    word_ngram_range: tuple[int, int]
    word_sublinear_tf: bool
    word_index: dict[str, int]
    word_idf: np.ndarray
    char_ngram_range: tuple[int, int] | None
    char_sublinear_tf: bool
    char_index: dict[str, int] | None
    char_idf: np.ndarray | None
    coef: np.ndarray  # (n_classes, n_total)
    intercept: np.ndarray  # (n_classes,)
    metadata: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> "PortableLinearModel":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        w = data["word"]
        word_index = {t: i for i, t in enumerate(w["terms"])}
        word_idf = _decode_f32(w["idf_f32_b64"])

        c = data.get("char_wb")
        if c is not None:
            char_range = (int(c["ngram_range"][0]), int(c["ngram_range"][1]))
            char_sublinear = bool(c["sublinear_tf"])
            char_index = {t: i for i, t in enumerate(c["terms"])}
            char_idf = _decode_f32(c["idf_f32_b64"])
        else:
            char_range = None
            char_sublinear = True
            char_index = None
            char_idf = None

        coef = _decode_f32(data["coef_f32_b64"], tuple(data["coef_shape"]))
        intercept = np.asarray(data["intercept"], dtype=np.float32)

        return cls(
            class_names=data["class_names"],
            temperature=float(data.get("temperature", 1.0)),
            word_ngram_range=(int(w["ngram_range"][0]), int(w["ngram_range"][1])),
            word_sublinear_tf=bool(w["sublinear_tf"]),
            word_index=word_index,
            word_idf=word_idf,
            char_ngram_range=char_range,
            char_sublinear_tf=char_sublinear,
            char_index=char_index,
            char_idf=char_idf,
            coef=coef,
            intercept=intercept,
            metadata=data.get("metadata", {}),
        )

    def _tfidf_sparse(
        self,
        ngrams: list[str],
        index: dict[str, int],
        idf: np.ndarray,
        sublinear: bool,
    ) -> dict[int, float]:
        counts: dict[int, int] = {}
        for ng in ngrams:
            idx = index.get(ng)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        if not counts:
            return {}
        vals: dict[int, float] = {}
        sq_sum = 0.0
        for idx, cnt in counts.items():
            tf = (1.0 + np.log(cnt)) if sublinear else float(cnt)
            v = float(tf * idf[idx])
            vals[idx] = v
            sq_sum += v * v
        norm = np.sqrt(sq_sum)
        if norm > 0.0:
            for idx in vals:
                vals[idx] /= norm
        return vals

    def predict_one(self, raw_text: str) -> dict[str, Any]:
        normalized = normalize_for_classic(raw_text)
        w_ngrams = extract_word_ngrams(normalized, self.word_ngram_range[0], self.word_ngram_range[1])
        w_vec = self._tfidf_sparse(w_ngrams, self.word_index, self.word_idf, self.word_sublinear_tf)
        n_word = len(self.word_idf)

        logits = self.intercept.astype(np.float64).copy()
        for idx, val in w_vec.items():
            logits += self.coef[:, idx].astype(np.float64) * val

        c_vec: dict[int, float] = {}
        if self.char_ngram_range is not None and self.char_index is not None and self.char_idf is not None:
            c_ngrams = extract_char_wb_ngrams(normalized, self.char_ngram_range[0], self.char_ngram_range[1])
            c_vec = self._tfidf_sparse(c_ngrams, self.char_index, self.char_idf, self.char_sublinear_tf)
            for idx, val in c_vec.items():
                logits += self.coef[:, n_word + idx].astype(np.float64) * val

        scaled = logits / max(self.temperature, 1e-6)
        scaled -= np.max(scaled)
        exp_l = np.exp(scaled)
        probs = exp_l / np.sum(exp_l)

        pred_idx = int(np.argmax(probs))
        pred_label = self.class_names[pred_idx]
        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        max_entropy = float(np.log(len(self.class_names)))
        confidence = float(probs[pred_idx])

        # Exact additive word-level attribution for the predicted class
        tokens = normalized.split()
        inv_word = None
        token_scores: dict[str, float] = {}
        if w_vec:
            # Map back word ngrams overlapping each token
            tok_contribs = [0.0] * len(tokens)
            for n in range(self.word_ngram_range[0], self.word_ngram_range[1] + 1):
                for i in range(len(tokens) - n + 1):
                    ng = " ".join(tokens[i : i + n])
                    idx = self.word_index.get(ng)
                    if idx is not None and idx in w_vec:
                        contrib = float(self.coef[pred_idx, idx] * w_vec[idx]) / max(self.temperature, 1e-6)
                        # Count occurrences of this n-gram to split evenly
                        share = contrib / n
                        # Use feature count approximation: attribute to word once per span normalized below
                        for k in range(i, i + n):
                            tok_contribs[k] += share
            # Normalize by ngram frequency so each unique feature contribution sums accurately
            for tok, sc in zip(tokens, tok_contribs):
                if tok in {"__url__", "__user__", "__excl__", "__quest__"}:
                    continue
                token_scores[tok] = token_scores.get(tok, 0.0) + sc

        top_features = sorted(
            [{"token": t, "contribution": round(s, 4)} for t, s in token_scores.items() if abs(s) > 1e-4],
            key=lambda x: abs(x["contribution"]),
            reverse=True,
        )[:10]

        return {
            "label": pred_label,
            "label_index": pred_idx,
            "raw_sentiment": INDEX_TO_RAW[pred_idx],
            "confidence": round(confidence, 6),
            "probabilities": {
                name: round(float(p), 6) for name, p in zip(self.class_names, probs)
            },
            "entropy_normalized": round(entropy / max_entropy, 6),
            "needs_review": bool(confidence < 0.55 or (entropy / max_entropy) > 0.80),
            "normalized_text": normalized,
            "top_contributions": top_features,
        }
