"""CLI and Python API for sentiment prediction using the portable JSON model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .model_export import PortableLinearModel

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "linear_tfidf.json"


class SentimentPredictor:
    """Predict climate tweet sentiment with calibrated probabilities and token explanations."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Portable model not found at {path}. "
                "Run `python scripts/train_and_evaluate.py` first."
            )
        self.model = PortableLinearModel.load(path)

    def predict(self, text: str) -> dict[str, Any]:
        return self.model.predict_one(text)

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        return [self.model.predict_one(t) for t in texts]


def predict_sentiment(text: str, model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Convenience one-shot prediction helper."""
    return SentimentPredictor(model_path).predict(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict climate tweet sentiment.")
    parser.add_argument("text", help="Tweet text to analyze.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to linear_tfidf.json")
    parser.add_argument("--json", action="store_true", help="Print full JSON result")
    args = parser.parse_args()

    result = predict_sentiment(args.text, args.model)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    review = " [low confidence — review]" if result["needs_review"] else ""
    print(f"Prediction: {result['label']} ({result['confidence'] * 100:.1f}%){review}")
    probs = "  ".join(f"{k}: {v * 100:.1f}%" for k, v in result["probabilities"].items())
    print(f"Probabilities: {probs}")
    if result["top_contributions"]:
        top = ", ".join(f"{c['token']} ({c['contribution']:+.3f})" for c in result["top_contributions"][:6])
        print(f"Key signals: {top}")


if __name__ == "__main__":
    main()
