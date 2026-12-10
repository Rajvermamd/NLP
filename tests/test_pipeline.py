"""Unit and smoke tests for data validation, model resolution, and inference."""

from __future__ import annotations

import pytest
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

from src.config import ProjectConfig
from src.data import extract_label_mappings, validate_dataset
from src.predict import TextClassifier, resolve_model_source


def _make_dummy_dataset() -> DatasetDict:
    features = Features(
        {
            "text": Value("string"),
            "label": ClassLabel(names=["sadness", "joy"]),
        }
    )
    train_ds = Dataset.from_dict(
        {"text": ["I am happy", "I am sad"], "label": [1, 0]},
        features=features,
    )
    val_ds = Dataset.from_dict(
        {"text": ["Great day"], "label": [1]},
        features=features,
    )
    return DatasetDict({"train": train_ds, "validation": val_ds})


def test_validate_dataset_passes() -> None:
    ds = _make_dummy_dataset()
    validate_dataset(ds, ProjectConfig())


def test_validate_dataset_missing_split_raises() -> None:
    ds = _make_dummy_dataset()
    del ds["validation"]
    with pytest.raises(ValueError, match="missing 'validation' split"):
        validate_dataset(ds, ProjectConfig())


def test_extract_label_mappings() -> None:
    ds = _make_dummy_dataset()
    id2label, label2id = extract_label_mappings(ds)
    assert id2label == {0: "sadness", 1: "joy"}
    assert label2id == {"sadness": 0, "joy": 1}


def test_resolve_model_source_uses_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_ID", "user/distilbert-emotion")
    assert resolve_model_source() == "user/distilbert-emotion"


def test_resolve_model_source_missing_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.delenv("MODEL_ID", raising=False)
    monkeypatch.setattr("src.predict.DEFAULT_LOCAL_MODEL_DIR", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="No fine-tuned model found"):
        resolve_model_source()


def test_predict_rejects_empty_text() -> None:
    classifier = TextClassifier.__new__(TextClassifier)
    with pytest.raises(ValueError, match="non-empty string"):
        classifier.predict("   ")
