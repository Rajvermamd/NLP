---
title: DistilBERT Emotion Classifier
emoji: 🎭
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# DistilBERT Text Classification — Beginner-to-Advanced NLP Guide

This project fine-tunes **DistilBERT** (`distilbert-base-uncased`) on the **Emotion** dataset (`dair-ai/emotion`) using the Hugging Face `Trainer` API and deploys an interactive **Gradio** web app on **Hugging Face Spaces**.

This guide is written for **complete beginners up to advanced learners**—explaining every package, every NLP term, how to configure, how datasets work, how to train, and how to predict.

---

## 1. Packages We Use (And Why)

| Package | What It Does in Plain English |
| :--- | :--- |
| **`transformers`** | Hugging Face's main library. Gives us `AutoTokenizer`, `AutoModelForSequenceClassification`, `DataCollatorWithPadding`, `TrainingArguments`, and `Trainer`. |
| **`datasets`** | Downloads and caches datasets (like `dair-ai/emotion`) with one line (`load_dataset`) and runs fast batch tokenization (`.map()`). |
| **`evaluate`** | Computes standard ML metrics (`accuracy`, `f1`) cleanly without writing formulas by hand. |
| **`scikit-learn`** | Required under the hood by `evaluate` to calculate F1 scores. |
| **`torch` (PyTorch)** | The deep learning engine that runs matrix math, GPU acceleration (`cuda`), backpropagation, and `softmax`. |
| **`accelerate`** | Required by Hugging Face `Trainer` to manage CPU/GPU devices and mixed precision (`fp16`) automatically. |
| **`gradio`** | Turns our Python `predict()` function into a shareable web UI (`app.py`) with text boxes, probability bars, and example buttons. |
| **`huggingface-hub`** | Lets us log in and upload (`--push-to-hub`) our trained model to Hugging Face Hub so Spaces can load it. |
| **`pytest`** | Runs automated tests (`tests/test_pipeline.py`) to verify data validation and error handling. |

---

## 2. NLP Terminology Explained (Basic to Advanced)

### Basic Level
- **Dataset & Splits (`train`, `validation`, `test`):**
  - **Train set:** Examples the model studies to learn patterns (updating its weights).
  - **Validation set:** Examples checked after every epoch to tune/pick the best checkpoint (the model does *not* train on these).
  - **Test set:** Unseen examples checked only at the end to report the final honest score.
- **Tokenizer:**
  Computers cannot read words—they only understand numbers. A **tokenizer** splits text into smaller pieces (tokens) and maps each piece to a number ID from the model's vocabulary.
  - DistilBERT uses **WordPiece tokenization**, which splits rare words into common subwords (e.g., `"unhappily"` → `["un", "##happily"]`) so it never gets stuck on unknown words.
  - Special tokens added automatically:
    - **`[CLS]`** at the start of the sentence (its output vector represents the whole sentence for classification).
    - **`[SEP]`** at the end of the sentence.
  - **`attention_mask`:** A list of `1`s and `0`s (`1` = real word token, `0` = empty padding token) so the model ignores padding.
- **Epoch:**
  **1 epoch = 1 complete pass** through the entire training dataset. In our config, `num_train_epochs=3` means the model sees every training sentence 3 times.
- **Batch Size:**
  Instead of feeding 1 sentence at a time (too slow) or all 16,000 sentences at once (crashes memory), we feed small groups called **batches** (e.g., `train_batch_size=16` sentences per step).

### Intermediate Level
- **Dynamic Padding (`DataCollatorWithPadding`):**
  Sentences in a batch have different lengths. Instead of padding every sentence in the whole dataset to `max_length=256`, `DataCollatorWithPadding` pads each batch only to the length of the longest sentence in *that* batch—saving memory and speeding up training.
- **`max_length` & Truncation:**
  DistilBERT can read at most 512 tokens. We set `max_length=256` with `truncation=True` so longer inputs are safely cut at 256 tokens instead of crashing.
- **Learning Rate (`2e-5`):**
  Controls how big each weight update step is. Since DistilBERT is already pre-trained, we use a tiny learning rate (`0.00002`) so we gently adapt it without erasing its existing English knowledge.
- **Accuracy vs. Precision, Recall, and F1 Score:**
  - **Accuracy:** `% of all predictions that were right`. Good when classes are balanced, misleading when one class dominates.
  - **Precision:** Out of everything the model predicted as `joy`, how many were actually `joy`?
  - **Recall:** Out of all true `joy` examples, how many did the model find?
  - **F1 Score:** The harmonic mean of Precision and Recall: `2 * (Precision * Recall) / (Precision + Recall)`. It balances both.
    - **Macro F1:** Averages F1 equally across all 6 classes (treats rare classes just as importantly as common ones).
    - **Weighted F1:** Averages F1 weighted by how many examples each class has.

### Advanced Level
- **Logits & Softmax:**
  The model outputs raw, unnormalized scores called **logits** (one number per class). **Softmax** converts logits into probabilities between `0` and `1` that add up to `1.0` (`100%`).
- **Warmup Ratio (`0.1`) & Weight Decay (`0.01`):**
  - **Warmup:** Gradually ramps up the learning rate for the first 10% of steps so early gradients don't destabilize the model.
  - **Weight Decay:** Penalizes overly large weights to reduce overfitting.
- **Overfitting & Early Stopping (`EarlyStoppingCallback`):**
  When training loss keeps dropping but validation loss starts rising, the model is memorizing rather than generalizing (**overfitting**). `EarlyStoppingCallback` stops training if validation F1 stops improving, and `load_best_model_at_end=True` restores the best checkpoint.
- **Mixed Precision (`fp16`):**
  Uses 16-bit floats instead of 32-bit floats on NVIDIA GPUs, cutting VRAM usage and speeding up training with minimal accuracy change.

---

## 3. How to Configure (`src/config.py`)

All settings live in one dataclass, `ProjectConfig`, inside `src/config.py`:

```python
@dataclass(frozen=True)
class ProjectConfig:
    model_name: str = "distilbert-base-uncased"   # Base Hugging Face model
    dataset_name: str = "dair-ai/emotion"         # Hugging Face dataset ID
    text_column: str = "text"                     # Column containing input sentences
    label_column: str = "label"                   # Column containing integer class IDs
    max_length: int = 256                         # Max tokens per input

    output_dir: Path = Path("artifacts/distilbert-emotion")
    learning_rate: float = 2e-5
    train_batch_size: int = 16
    eval_batch_size: int = 32
    num_train_epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    hub_model_id: str | None = None               # e.g. "your-name/distilbert-emotion"
```

- **To change defaults permanently:** Edit values in `src/config.py`.
- **To override temporarily without editing code:** Pass CLI flags to `python -m src.train` (see Section 5).

---

## 4. How the Dataset Works (`src/data.py`)

You **do not** need to download CSV files manually. `src/data.py` handles everything automatically:

1. **Download:** `load_dataset(config.dataset_name)` fetches `dair-ai/emotion` from Hugging Face Hub (public, no login needed) and caches it locally.
2. **Validate (`validate_dataset`):** Checks that `train` and `validation` splits exist and contain `text` and `label` columns.
3. **Clean:** Filters out null or whitespace-only text rows.
4. **Extract Labels (`extract_label_mappings`):** Reads `id2label` (`{0: "sadness", 1: "joy", ...}`) and `label2id` (`{"sadness": 0, ...}`).
5. **Tokenize & Collate:** Tokenizes text in batches and creates `DataCollatorWithPadding` for dynamic batch padding.

> **Using another Hugging Face dataset?**
> Pass `--dataset-name <hf-dataset-id>` (as long as it has `train`/`validation` splits and `text`/`label` columns, or update `text_column`/`label_column` in `src/config.py`).

---

## 5. How to Train (`src/train.py`)

### Step 1: Set Up Environment (First Time Only)
On Windows, install inside a local `.venv` so paths stay short:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Run Unit Tests
```powershell
pytest -v
```

### Step 3: Run Training
Basic run (downloads model + dataset automatically, trains for 3 epochs, saves locally):
```powershell
python -m src.train
```

Customize hyperparameters with CLI flags:
```powershell
python -m src.train `
  --dataset-name dair-ai/emotion `
  --epochs 3 `
  --train-batch-size 16 `
  --learning-rate 2e-5 `
  --max-length 256 `
  --output-dir artifacts/distilbert-emotion
```

Train and upload directly to Hugging Face Hub (login required only for uploading):
```powershell
huggingface-cli login
python -m src.train --hub-model-id "<your-username>/distilbert-emotion" --push-to-hub
```

### What Training Outputs
Everything is saved in `artifacts/distilbert-emotion/`:
- `best_model/` — Best model weights, tokenizer files, and `config.json` (with `id2label` / `label2id`).
- `metrics.json` — Training runtime plus validation & test `accuracy`, weighted `f1`, and `f1_macro`.

*(Tip: Training on CPU works for testing, or use `--epochs 1`. For fast 3-epoch training, run the same command in a free Google Colab T4 GPU runtime.)*

---

## 6. How to Predict (`src/predict.py` & `app.py`)

### Option A: Predict Using the Gradio Web App (`app.py`)
After training finishes (`artifacts/distilbert-emotion/best_model/` exists), run:
```powershell
python app.py
```
Open the URL printed in the terminal (usually `http://127.0.0.1:7860`).
- Empty/whitespace input shows a clean `gr.Error`.
- Inputs longer than `256` tokens show a `gr.Warning` letting you know the text was truncated.

To load a model directly from Hugging Face Hub instead of local disk:
```powershell
$env:MODEL_ID = "<your-username>/distilbert-emotion"
python app.py
```

### Option B: Predict Directly in Python (`src/predict.py`)
```python
from src.predict import TextClassifier

classifier = TextClassifier()  # Uses MODEL_ID env var or artifacts/distilbert-emotion/best_model
result = classifier.predict("I am so excited to start this project!")

print(result.label)          # e.g. "joy"
print(result.confidence)     # e.g. 0.9942
print(result.scores)         # {"sadness": 0.001, "joy": 0.9942, ...}
print(result.was_truncated)  # False
```

---

## 7. Project Folder & Function Reference

```text
NLP/
├── src/
│   ├── __init__.py         # Marks src/ as a Python package
│   ├── config.py           # ProjectConfig dataclass (all hyperparameters & paths)
│   ├── data.py             # validate_dataset, extract_label_mappings, load_and_prepare_data
│   ├── train.py            # build_compute_metrics, train, parse_args, main
│   └── predict.py          # PredictionResult, resolve_model_source, TextClassifier.predict
├── tests/
│   └── test_pipeline.py    # Unit tests for dataset validation, label maps & error handling
├── artifacts/              # Created by training (gitignored; upload models to HF Hub instead)
├── app.py                  # get_classifier, classify_text, build_demo (Gradio UI)
├── requirements.txt        # Pinned dependencies for local & HF Spaces
├── pyproject.toml          # Configures pytest pythonpath = ["."]
├── viva_prep.txt           # 26 Basic-to-Advanced viva Q&As (plain text)
└── README.md               # This guide + HF Spaces YAML header
```

---

## 8. Why Used vs. Why NOT Used (Design Decisions)

| Choice Made | Why We Used It | Why We Did NOT Use the Alternative |
| :--- | :--- | :--- |
| **`distilbert-base-uncased`** | 40% smaller and 60% faster than BERT while keeping ~97% of its accuracy; runs well on free Colab GPUs and CPU Spaces. | **Full BERT-base** is slower; **GPT/LLMs** are decoder-only (built for text generation, heavier and slower for 6-class classification). |
| **Hugging Face `Trainer` API** | Handles training loop, `AdamW`, warmup, `fp16`, checkpointing, early stopping, and Hub upload cleanly. | **Raw PyTorch loop** requires 100+ lines of boilerplate and is more error-prone. |
| **`DataCollatorWithPadding`** | **Dynamic padding** pads each batch only to its longest sentence, saving memory and time. | **Static `padding="max_length"`** pads every short sentence to 256 tokens, wasting compute. |
| **`dair-ai/emotion` (6 classes)** | Multi-class problem demonstrates `id2label`/`label2id` mapping and Macro/Weighted F1 clearly. | **Binary datasets** only show 0/1 classification and don't showcase multi-class probability bars. |
| **`id2label` & `label2id` in config** | Saves label names inside the model's `config.json` so `app.py` never hardcodes labels. | **Hardcoding labels in `app.py`** breaks if you retrain on another dataset. |
| **Gradio (`app.py`)** | Built-in ML UI components (`gr.Label`, examples, warnings) and native hosting on Hugging Face Spaces. | **Flask/FastAPI + React** requires separate frontend/backend code and manual hosting. |

---

## 9. Deploy to Hugging Face Spaces

1. Create a new **Gradio** Space on Hugging Face (**CPU basic** is free).
2. Push `app.py`, `src/`, `requirements.txt`, and `README.md` to your Space repository (do **not** push `.venv/` or `artifacts/`).
3. In your Space **Settings → Variables and secrets**, add a **Variable**:
   - **Name:** `MODEL_ID`
   - **Value:** `<your-username>/distilbert-emotion`
4. Open the live Space and test normal text, empty input (error message), and long text (truncation warning).
