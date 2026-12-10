"""Fine-tune DistilBERT for text classification using the Hugging Face Trainer API."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import evaluate
import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config import ProjectConfig
from src.data import load_and_prepare_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_compute_metrics():
    """Create a compute_metrics function returning accuracy and weighted/macro F1."""
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]
        f1_weighted = f1_metric.compute(
            predictions=predictions, references=labels, average="weighted"
        )["f1"]
        f1_macro = f1_metric.compute(
            predictions=predictions, references=labels, average="macro"
        )["f1"]
        return {
            "accuracy": round(float(accuracy), 4),
            "f1": round(float(f1_weighted), 4),
            "f1_macro": round(float(f1_macro), 4),
        }

    return compute_metrics


def train(config: ProjectConfig, push_to_hub: bool = False) -> dict[str, Any]:
    """Run DistilBERT fine-tuning, evaluation, and artifact saving."""
    set_seed(config.seed)
    use_fp16 = torch.cuda.is_available()
    logger.info("CUDA available: %s (fp16=%s)", torch.cuda.is_available(), use_fp16)

    tokenized_ds, tokenizer, data_collator, id2label, label2id = load_and_prepare_data(config)

    logger.info("Initializing model '%s' with %d labels...", config.model_name, len(id2label))
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.num_train_epochs,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=use_fp16,
        report_to="none",
        push_to_hub=push_to_hub,
        hub_model_id=config.hub_model_id,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=build_compute_metrics(),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    try:
        train_result = trainer.train()
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "CUDA out of memory during training. Try lowering --train-batch-size "
            "or --max-length, or enabling gradient accumulation."
        ) from exc

    logger.info("Evaluating best checkpoint on validation split...")
    val_metrics = trainer.evaluate(eval_dataset=tokenized_ds["validation"])

    test_metrics: dict[str, Any] = {}
    if "test" in tokenized_ds:
        logger.info("Evaluating best checkpoint on test split...")
        test_metrics = trainer.evaluate(
            eval_dataset=tokenized_ds["test"], metric_key_prefix="test"
        )

    best_model_dir = output_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    logger.info("Saved best model and tokenizer to %s", best_model_dir)

    summary = {
        "train_runtime_sec": round(float(train_result.metrics.get("train_runtime", 0.0)), 2),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "labels": id2label,
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if push_to_hub:
        if not config.hub_model_id:
            raise ValueError("--hub-model-id must be set when using --push-to-hub.")
        try:
            trainer.push_to_hub(commit_message="Upload fine-tuned DistilBERT classifier")
        except Exception as exc:
            raise RuntimeError(
                "Failed to push model to Hugging Face Hub. "
                "Verify HF_TOKEN / `huggingface-cli login` and repo permissions."
            ) from exc

    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for text classification.")
    parser.add_argument("--dataset-name", default=ProjectConfig.dataset_name)
    parser.add_argument("--output-dir", default=str(ProjectConfig.output_dir))
    parser.add_argument("--epochs", type=int, default=ProjectConfig.num_train_epochs)
    parser.add_argument("--train-batch-size", type=int, default=ProjectConfig.train_batch_size)
    parser.add_argument("--learning-rate", type=float, default=ProjectConfig.learning_rate)
    parser.add_argument("--max-length", type=int, default=ProjectConfig.max_length)
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ProjectConfig(
        dataset_name=args.dataset_name,
        output_dir=Path(args.output_dir),
        num_train_epochs=args.epochs,
        train_batch_size=args.train_batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        hub_model_id=args.hub_model_id,
    )
    summary = train(config, push_to_hub=args.push_to_hub)
    logger.info("Training complete. Metrics summary:\n%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
