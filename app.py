"""Gradio demo for Hugging Face Spaces."""

from __future__ import annotations

import logging
from typing import Dict

import gradio as gr

from src.config import ProjectConfig
from src.predict import TextClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_CLASSIFIER: TextClassifier | None = None
_LOAD_ERROR: str | None = None


def get_classifier() -> TextClassifier:
    """Lazy-load and cache the classifier so startup errors are surfaced cleanly."""
    global _CLASSIFIER, _LOAD_ERROR
    if _CLASSIFIER is not None:
        return _CLASSIFIER
    if _LOAD_ERROR is not None:
        raise RuntimeError(_LOAD_ERROR)

    try:
        _CLASSIFIER = TextClassifier(max_length=ProjectConfig.max_length)
        return _CLASSIFIER
    except Exception as exc:
        _LOAD_ERROR = str(exc)
        logger.exception("Failed to initialize TextClassifier")
        raise RuntimeError(_LOAD_ERROR) from exc


def classify_text(text: str) -> Dict[str, float]:
    """Gradio prediction callback with input validation and truncation warning."""
    if not text or not text.strip():
        raise gr.Error("Please enter some text before submitting.")

    try:
        classifier = get_classifier()
        result = classifier.predict(text)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"Model inference failed: {exc}") from exc

    if result.was_truncated:
        gr.Warning(
            f"Input exceeded {ProjectConfig.max_length} tokens and was truncated for classification."
        )

    return result.scores


EXAMPLES = [
    ["I finally got the promotion I worked so hard for all year!"],
    ["I feel completely overwhelmed and hopeless about tomorrow."],
    ["Wait, did they actually announce the winners already? I had no idea!"],
    ["It is so frustrating when people ignore basic instructions."],
    ["Walking alone through that dark alley made my heart race."],
]


def build_demo() -> gr.Interface:
    """Construct the Gradio Interface for Hugging Face Spaces."""
    return gr.Interface(
        fn=classify_text,
        inputs=gr.Textbox(
            lines=4,
            placeholder="Enter a sentence or short paragraph to classify...",
            label="Input Text",
        ),
        outputs=gr.Label(num_top_classes=6, label="Predicted Emotion Probabilities"),
        title="DistilBERT Text Classifier",
        description=(
            "Fine-tuned `distilbert-base-uncased` using the Hugging Face `Trainer` API "
            "on `dair-ai/emotion`. Set `MODEL_ID` in Space variables or train locally first."
        ),
        examples=EXAMPLES,
        flagging_mode="never",
    )


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
