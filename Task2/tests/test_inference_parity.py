"""Verify exact parity between Python PortableLinearModel and TypeScript browser runtime."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from climate_sentiment.model_export import PortableLinearModel

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "linear_tfidf.json"
WEB_DIR = ROOT / "web"

SAMPLE_TWEETS = [
    "Renewable energy is dropping in cost faster than ever—clean grids are the future!",
    "Global warming is a total hoax and scam pushed by politicians.",
    "Imagine still calling climate change a hoax when record heatwaves break every summer.",
    "RT @NatGeoChannel: Watch #BeforeTheFlood right here! https://t.co/LkDehj3tNn",
    "UN climate report warns emissions must drop this decade https://example.org/report",
    "Climate change is NOT a myth, and we don$q$t ignore science &amp; data.",
    "It is snowing outside in January so clearly global warming is cancelled LOL",
    "Writing a literature review on climate policy models for class tomorrow.",
]


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Run train_and_evaluate.py first")
def test_python_and_ts_inference_parity():
    py_model = PortableLinearModel.load(MODEL_PATH)
    py_outputs = [py_model.predict_one(t) for t in SAMPLE_TWEETS]

    # Compile the real TS inference files with Vite's bundled `tsc` into a temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        subprocess.run(
            [
                str(WEB_DIR / "node_modules" / ".bin" / "tsc"),
                str(WEB_DIR / "src" / "lib" / "sentimentEngine.ts"),
                "--outDir",
                str(out_dir),
                "--module",
                "commonjs",
                "--target",
                "es2022",
                "--skipLibCheck",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        runner = f"""
const fs = require('node:fs');
const {{ BrowserSentimentEngine }} = require({json.dumps(str(out_dir / "sentimentEngine.js"))});
const modelJson = JSON.parse(fs.readFileSync({json.dumps(str(MODEL_PATH))}, 'utf8'));
const engine = new BrowserSentimentEngine(modelJson);
const tweets = {json.dumps(SAMPLE_TWEETS)};
console.log(JSON.stringify(tweets.map(t => engine.predict(t))));
"""
        proc = subprocess.run(
            ["node", "-e", runner],
            check=True,
            capture_output=True,
            text=True,
        )
        ts_outputs = json.loads(proc.stdout)

    assert len(ts_outputs) == len(py_outputs)
    for tweet, py_o, ts_o in zip(SAMPLE_TWEETS, py_outputs, ts_outputs):
        assert ts_o["normalizedText"] == py_o["normalized_text"], (
            f"Normalization mismatch on {tweet!r}: py={py_o['normalized_text']!r} ts={ts_o['normalizedText']!r}"
        )
        assert ts_o["label"] == py_o["label"], (
            f"Label mismatch on {tweet!r}: py={py_o['label']} ts={ts_o['label']}"
        )
        for cls, py_p in py_o["probabilities"].items():
            ts_p = ts_o["probabilities"][cls]
            assert abs(ts_p - py_p) < 1e-4, (
                f"Prob mismatch on {tweet!r} [{cls}]: py={py_p} ts={ts_p}"
            )
