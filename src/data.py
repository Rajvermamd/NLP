"""Dataset loading, validation, and tokenization utilities."""

from __future__ import annotations

import logging
from typing import Tuple

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding, PreTrainedTokenizerBase

from src.config import ProjectConfig

logger = logging.getLogger(__name__)


def extract_label_mappings(
    dataset: DatasetDict, label_column: str = "label"
) -> Tuple[dict[int, str], dict[str, int]]:
    """Extract id2label and label2id mappings from a Hugging Face DatasetDict."""
    train_split = dataset["train"]
    feature = train_split.features.get(label_column)

    if feature is not None and hasattr(feature, "names"):
        names = list(feature.names)
        id2label = {idx: name for idx, name in enumerate(names)}
        label2id = {name: idx for idx, name in enumerate(names)}
        return id2label, label2id

    unique_labels = sorted(set(train_split[label_column]))
    id2label = {int(lbl): str(lbl) for lbl in unique_labels}
    label2id = {str(lbl): int(lbl) for lbl in unique_labels}
    return id2label, label2id


def validate_dataset(dataset: DatasetDict, config: ProjectConfig) -> None:
    """Validate required splits and columns exist in the loaded dataset."""
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected DatasetDict, got {type(dataset).__name__}")

    for required_split in ("train", "validation"):
        if required_split not in dataset:
            raise ValueError(
                f"Dataset '{config.dataset_name}' is missing '{required_split}' split. "
                f"Available splits: {list(dataset.keys())}"
            )
        columns = dataset[required_split].column_names
        for col in (config.text_column, config.label_column):
            if col not in columns:
                raise ValueError(
                    f"Split '{required_split}' is missing column '{col}'. "
                    f"Available columns: {columns}"
                )


def load_and_prepare_data(
    config: ProjectConfig,
) -> Tuple[DatasetDict, PreTrainedTokenizerBase, DataCollatorWithPadding, dict[int, str], dict[str, int]]:
    """Load dataset, filter empty texts, tokenize, and return collator + label maps."""
    logger.info("Loading dataset '%s'...", config.dataset_name)
    try:
        dataset = load_dataset(config.dataset_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load dataset '{config.dataset_name}'. "
            "Check network access or dataset identifier."
        ) from exc

    validate_dataset(dataset, config)

    # Filter out null or whitespace-only text rows before tokenization
    def _is_valid_row(example: dict) -> bool:
        text = example.get(config.text_column)
        return isinstance(text, str) and bool(text.strip())

    dataset = dataset.filter(_is_valid_row)
    id2label, label2id = extract_label_mappings(dataset, config.label_column)

    logger.info("Loading tokenizer '%s'...", config.model_name)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    def _tokenize(batch: dict) -> dict:
        return tokenizer(
            batch[config.text_column],
            truncation=True,
            max_length=config.max_length,
        )

    tokenized_dataset = dataset.map(
        _tokenize,
        batched=True,
        remove_columns=[config.text_column],
        desc="Tokenizing dataset",
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    return tokenized_dataset, tokenizer, data_collator, id2label, label2id
