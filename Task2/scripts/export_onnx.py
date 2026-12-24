"""Export a fine-tuned transformer checkpoint to INT8 quantized ONNX for Transformers.js.

After exporting, upload `models/onnx/` to a public Hugging Face repo (so Cloudflare
Pages stays well under its 25 MiB per-file limit) and point `VITE_HF_MODEL_ID` in
`Task2/web/.env` to your repo ID to unlock Deep Transformer Mode in the web app.

Usage:
    python scripts/export_onnx.py --model-dir models/transformer/best --out-dir models/onnx
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("models/onnx"))
    args = parser.parse_args()

    fp32_dir = args.out_dir / "_fp32"
    onnx_dir = args.out_dir / "onnx"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    print("Exporting PyTorch checkpoint to ONNX...")
    ort_model = ORTModelForSequenceClassification.from_pretrained(str(args.model_dir), export=True)
    ort_model.save_pretrained(str(fp32_dir))

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    tokenizer.save_pretrained(str(args.out_dir))

    print("Applying dynamic INT8 quantization (AVX2 / WASM friendly)...")
    quantizer = ORTQuantizer.from_pretrained(str(fp32_dir))
    qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=str(onnx_dir), quantization_config=qconfig)

    # Copy configs and temperature metadata
    for fname in ["config.json", "eval_summary.json"]:
        src = args.model_dir / fname
        if src.exists():
            shutil.copy2(src, args.out_dir / fname)

    # Rename quantized model file to standard Transformers.js layout
    q_file = onnx_dir / "model_quantized.onnx"
    if q_file.exists():
        size_mb = q_file.stat().st_size / (1024 * 1024)
        print(f"Quantized model ready: {q_file} ({size_mb:.1f} MB)")

    shutil.rmtree(fp32_dir, ignore_errors=True)
    print(f"Done! Upload {args.out_dir} to Hugging Face Hub and set VITE_HF_MODEL_ID.")


if __name__ == "__main__":
    main()
