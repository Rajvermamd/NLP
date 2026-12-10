"""Inference utilities with input validation and truncation reporting."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import ProjectConfig

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_MODEL_DIR = ProjectConfig.output_dir / "best_model"


@dataclass(frozen=True)
class PredictionResult:
    """Structured classification output for a single input text."""

    label: str
    confidence: float
    scores: Dict[str, float]
    was_truncated: bool


def resolve_model_source(model_source: str | Path | None = None) -> str:
    """Resolve the model path or Hugging Face Hub ID with clear error messages."""
    candidate = model_source or os.getenv("MODEL_ID")
    if candidate:
        return str(candidate)

    if DEFAULT_LOCAL_MODEL_DIR.exists():
        return str(DEFAULT_LOCAL_MODEL_DIR)

    raise FileNotFoundError(
        f"No fine-tuned model found at '{DEFAULT_LOCAL_MODEL_DIR}' and MODEL_ID is not set. "
        "Run `python -m src.train` first or set the MODEL_ID environment variable to a Hub repo."
    )


class TextClassifier:
    """Thread-safe wrapper around a fine-tuned DistilBERT sequence classifier."""

    def __init__(self, model_source: str | Path | None = None, max_length: int = 256) -> None:
        self.model_source = resolve_model_source(model_source)
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info("Loading classifier from '%s' on %s...", self.model_source, self.device)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_source)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_source)
        except Exception as exc:
            raise RuntimeError(
                f"Unable to load model/tokenizer from '{self.model_source}'."
            ) from exc

        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> PredictionResult:
        """Validate input text and return class probabilities."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        cleaned = text.strip()
        raw_token_count = len(self.tokenizer.encode(cleaned, add_special_tokens=True))
        was_truncated = raw_token_count > self.max_length

        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

        id2label = self.model.config.id2label
        scores = {
            str(id2label.get(idx, idx)): round(float(prob), 4)
            for idx, prob in enumerate(probs)
        }
        top_label = max(scores, key=scores.get)
        return PredictionResult(
            label=top_label,
            confidence=scores[top_label],
            scores=scores,
            was_truncated=was_truncated,
        )
