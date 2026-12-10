"""Centralized configuration for fine-tuning and inference."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Configuration values for dataset, model, training, and deployment."""

    model_name: str = "distilbert-base-uncased"
    dataset_name: str = "dair-ai/emotion"
    text_column: str = "text"
    label_column: str = "label"
    max_length: int = 256

    # Training hyperparameters
    output_dir: Path = Path("artifacts/distilbert-emotion")
    learning_rate: float = 2e-5
    train_batch_size: int = 16
    eval_batch_size: int = 32
    num_train_epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42

    # Optional Hugging Face Hub repo ID (e.g. "username/distilbert-emotion")
    hub_model_id: str | None = None
