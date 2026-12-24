"""Optional GPU script: Fine-tune cardiffnlp/twitter-roberta-base-sentiment-latest.

Designed for your laptop CUDA GPU or Google Colab T4. Uses lightly normalized
raw tweets (`transformer_text`), leakage-free deduplicated splits, class-weighted
cross-entropy loss, macro-F1 checkpointing, and post-hoc temperature scaling.

Usage:
    pip install -r requirements-gpu.txt
    python scripts/prepare_data.py
    python scripts/train_transformer.py --epochs 4 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from climate_sentiment.data import make_splits  # noqa: E402
from climate_sentiment.labels import CLASS_NAMES, NUM_CLASSES  # noqa: E402


class WeightedTrainer(Trainer):
    """Hugging Face Trainer with class-weighted cross-entropy loss."""

    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "weighted_f1": float(f1_score(labels, preds, average="weighted")),
    }


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    def nll(t: float) -> float:
        z = logits / max(t, 1e-6)
        z -= np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        p = np.clip(e / np.sum(e, axis=1, keepdims=True), 1e-12, 1.0)
        return float(log_loss(y_true, p, labels=list(range(NUM_CLASSES))))

    return float(minimize_scalar(nll, bounds=(0.3, 4.0), method="bounded").x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        default="cardiffnlp/twitter-roberta-base-sentiment-latest",
        help="Hugging Face checkpoint pretrained on tweets.",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--weight-power", type=float, default=0.5, help="0=unweighted, 0.5=sqrt-balanced, 1=full balanced")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "transformer")
    args = parser.parse_args()

    raw_df = pd.read_parquet(ROOT / "data" / "processed" / "raw_repaired.parquet")
    dedup_df = pd.read_parquet(ROOT / "data" / "processed" / "dedup_tweets.parquet")
    tr_idx, te_idx = make_splits(raw_df, dedup_df, seed=42)["dedup_stratified"]

    full_train = dedup_df.iloc[tr_idx].reset_index(drop=True)
    test_df = dedup_df.iloc[te_idx].reset_index(drop=True)
    in_tr, in_va = train_test_split(
        np.arange(len(full_train)), test_size=0.12, stratify=full_train["label"].values, random_state=42
    )
    train_df = full_train.iloc[in_tr].reset_index(drop=True)
    val_df = full_train.iloc[in_va].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def make_hf_ds(frame: pd.DataFrame) -> Dataset:
        ds = Dataset.from_pandas(frame[["transformer_text", "label"]].rename(columns={"label": "labels"}))
        return ds.map(
            lambda b: tokenizer(b["transformer_text"], truncation=True, max_length=args.max_length),
            batched=True,
            remove_columns=["transformer_text"],
        )

    ds_train = make_hf_ds(train_df)
    ds_val = make_hf_ds(val_df)
    ds_test = make_hf_ds(test_df)

    # Compute moderated class weights so minority Anti/Neutral recall rises without collapsing Pro precision
    cw_raw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=train_df["label"].values)
    cw_scaled = np.power(cw_raw, args.weight_power)
    cw_tensor = torch.tensor(cw_scaled, dtype=torch.float32)

    id2label = {i: name for i, name in enumerate(CLASS_NAMES)}
    label2id = {name: i for i, name in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_CLASSES,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        seed=42,
    )

    trainer = WeightedTrainer(
        class_weights=cw_tensor,
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    # Post-hoc temperature scaling on validation logits
    val_out = trainer.predict(ds_val)
    temp_T = fit_temperature(val_out.predictions, val_out.label_ids)

    test_out = trainer.predict(ds_test)
    z = test_out.predictions / temp_T
    z -= np.max(z, axis=1, keepdims=True)
    probs = np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    y_test = test_out.label_ids

    best_dir = args.output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    summary = {
        "model_name": args.model_name,
        "temperature": round(temp_T, 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_test, preds, average="weighted")), 4),
        "weight_power": args.weight_power,
        "class_names": CLASS_NAMES,
    }
    with (best_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved best transformer model & metrics:", summary)


if __name__ == "__main__":
    main()
