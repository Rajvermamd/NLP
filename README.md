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

# DistilBERT Text Classification — Complete NLP Learning & Project Guide

Welcome! This project is a complete, beginner-friendly NLP pipeline that fine-tunes **DistilBERT** (`distilbert-base-uncased`) on the **Emotion** dataset (`dair-ai/emotion`) using the Hugging Face `Trainer` API, and deploys it as an interactive **Gradio** web app on **Hugging Face Spaces**.

It is written so anyone learning NLP can understand **what each folder does**, **what every function does**, **why each tool was chosen**, and **why alternatives were not used**.

---

## 1. Simple NLP Learning Steps (How This Project Works)

If you are new to NLP, follow these 6 steps—this project implements them in order:

1. **Get & Clean Data (`src/data.py`):**
   Download labeled text examples (e.g., `"I feel so happy today"` → `joy`), check that the required splits (`train`, `validation`) exist, and remove empty or broken rows.
2. **Tokenize Text (`src/data.py`):**
   Models only understand numbers, not words. A **Tokenizer** splits text into subword tokens (WordPiece), adds special tokens (`[CLS]` at the start, `[SEP]` at the end), and converts them to integer IDs (`input_ids`) plus an `attention_mask` (`1` for real tokens, `0` for padding).
3. **Batch & Pad Efficiently (`DataCollatorWithPadding`):**
   Sentences have different lengths. Instead of padding every sentence to 256 tokens up front, we pad each batch dynamically to the longest sentence in *that* batch.
4. **Fine-Tune a Pre-Trained Model (`src/train.py`):**
   Load `distilbert-base-uncased` (which already understands English) with a classification head on top, and train it for 3 epochs on our 6 emotion classes using Hugging Face `Trainer`.
5. **Evaluate & Save the Best Checkpoint (`src/train.py`):**
   After every epoch, measure **Accuracy**, **Weighted F1**, and **Macro F1** on the validation set. Save the best-performing model (`best_model/`) and scores (`metrics.json`).
6. **Serve Predictions in a Web UI (`src/predict.py` + `app.py`):**
   Load the saved model, validate user input, run `softmax` to get class probabilities, and display them in a Gradio web app.

---

## 2. Folder & File Structure (Why Each Exists)

```text
NLP/
├── src/                    # Core Python package (keeps logic modular & testable)
│   ├── __init__.py         # Marks src/ as a Python package
│   ├── config.py           # All settings & hyperparameters in one place
│   ├── data.py             # Dataset loading, validation, cleaning & tokenization
│   ├── train.py            # Model training, evaluation & Hugging Face Hub upload
│   └── predict.py          # Reusable inference class with input validation
├── tests/                  # Automated unit tests
│   └── test_pipeline.py    # Verifies validation, label maps & error handling
├── artifacts/              # Created automatically when you train
│   └── distilbert-emotion/
│       ├── best_model/     # Saved model weights + tokenizer + label config
│       └── metrics.json    # Validation & test scores
├── app.py                  # Gradio web interface (entry point for HF Spaces)
├── requirements.txt        # Exact Python libraries needed locally & on Spaces
├── pyproject.toml          # Tells pytest where to find src/
├── viva_prep.txt           # Plain-text Q&A (Basic to Advanced) for viva prep
└── README.md               # This guide + Hugging Face Spaces YAML header
```

### Why Separate `src/`, `tests/`, and `app.py` Instead of One Big Script?
- **Maintainability:** Changing a hyperparameter only touches `src/config.py`; changing the UI only touches `app.py`.
- **Reusability:** Both `app.py` and `tests/` import `src/predict.py` without duplicating inference code.
- **Testability:** Keeping functions small lets `pytest` test data validation and error handling without running a full GPU training job.

---

## 3. File-by-File & Function-by-Function Guide

### `src/config.py`
- **`ProjectConfig` (frozen dataclass):** Stores `model_name` (`distilbert-base-uncased`), `dataset_name` (`dair-ai/emotion`), `max_length` (`256`), `learning_rate` (`2e-5`), batch sizes, `num_train_epochs` (`3`), `weight_decay` (`0.01`), `warmup_ratio` (`0.1`), `seed` (`42`), and `output_dir`.
  - *Why frozen?* Prevents accidental edits to config values mid-run.

### `src/data.py`
- **`validate_dataset(dataset, config)`:** Checks that `dataset` is a `DatasetDict` and contains `train` and `validation` splits with `text` and `label` columns. Fails fast with a clear error if a wrong dataset is passed.
- **`extract_label_mappings(dataset, label_column)`:** Builds `id2label` (`{0: "sadness", 1: "joy", ...}`) and `label2id` (`{"sadness": 0, ...}`) dictionaries from the dataset's `ClassLabel` feature.
- **`load_and_prepare_data(config)`:**
  1. Downloads/loads the dataset via `load_dataset`.
  2. Calls `validate_dataset`.
  3. Filters out null or whitespace-only rows.
  4. Loads `AutoTokenizer.from_pretrained(config.model_name)`.
  5. Tokenizes in batches (`truncation=True`, `max_length=256`).
  6. Creates `DataCollatorWithPadding(tokenizer=tokenizer)` for dynamic batch padding.

### `src/train.py`
- **`build_compute_metrics()`:** Uses Hugging Face `evaluate` to compute `accuracy`, weighted `f1`, and `f1_macro` from model logits.
- **`train(config, push_to_hub=False)`:**
  1. Sets random seed (`set_seed(config.seed)`) for reproducible results.
  2. Auto-detects GPU (`fp16=torch.cuda.is_available()`).
  3. Loads `AutoModelForSequenceClassification` with `num_labels`, `id2label`, and `label2id`.
  4. Configures `TrainingArguments` (evaluates & saves every epoch, keeps `save_total_limit=2`, selects best checkpoint by `f1` via `load_best_model_at_end=True`).
  5. Runs `Trainer.train()` with `EarlyStoppingCallback(early_stopping_patience=2)` and catches `torch.cuda.OutOfMemoryError` with helpful advice.
  6. Evaluates on `validation` and `test` splits, saves `best_model/` and `metrics.json`, and optionally pushes to Hugging Face Hub.
- **`parse_args()` & `main()`:** Provides a CLI interface (`python -m src.train --epochs 3 ...`).

### `src/predict.py`
- **`PredictionResult`:** Structured dataclass holding `label`, `confidence`, `scores` (all class probabilities), and `was_truncated` (`True` if input exceeded `max_length` tokens).
- **`resolve_model_source(model_source=None)`:** Checks `model_source` argument → `MODEL_ID` environment variable → local `artifacts/distilbert-emotion/best_model`. Raises a clear `FileNotFoundError` if none exist.
- **`TextClassifier`:**
  - `__init__`: Loads tokenizer and model onto GPU (if available) or CPU in `eval()` mode.
  - `predict(text)`: Rejects empty/non-string text (`ValueError`), checks if token count exceeds `max_length`, runs inference inside `with torch.no_grad():`, applies `torch.softmax`, and returns `PredictionResult`.

### `app.py`
- **`get_classifier()`:** Lazy-loads and caches a single `TextClassifier` instance so the model is not reloaded on every user click.
- **`classify_text(text)`:** Gradio callback. Rejects empty input with `gr.Error`, shows a `gr.Warning` if text was truncated, and returns class probability scores.
- **`build_demo()`:** Builds the `gr.Interface` with a textbox, `gr.Label(num_top_classes=6)` probability bars, and 5 curated example sentences.

### `tests/test_pipeline.py`
- Uses `pytest` and a tiny in-memory dummy dataset to verify `validate_dataset`, `extract_label_mappings`, `resolve_model_source`, and empty-text rejection in `TextClassifier.predict`—fast and requires no GPU or internet.

---

## 4. Why Used vs. Why NOT Used (Design Decisions)

| Choice Made | Why We Used It | Why We Did NOT Use the Alternative |
| :--- | :--- | :--- |
| **`distilbert-base-uncased`** | 40% smaller and 60% faster than BERT while keeping ~97% of its accuracy; runs well on free Colab GPUs and CPU Spaces. | **Full BERT-base** is slower and heavier; **GPT/LLMs** are decoder-only (built for text generation, overkill and expensive for 6-class classification). |
| **Hugging Face `Trainer` API** | Handles training loop, `AdamW`, LR warmup, `fp16`, checkpointing, early stopping, and Hub upload in clean, standard code. | **Raw PyTorch loop** requires 100+ lines of boilerplate (manual optimizer, scheduler, eval loop, checkpointing) and is more error-prone. |
| **`DataCollatorWithPadding`** | **Dynamic padding** pads each batch only to its longest sentence, saving memory and speeding up training. | **Static `padding="max_length"`** pads every short sentence to 256 tokens, wasting compute on `[PAD]` tokens. |
| **`dair-ai/emotion` (6 classes)** | Multi-class problem demonstrates `id2label`/`label2id` mapping and F1 metrics much better than 2-class sentiment. | **Binary datasets (e.g., IMDb)** only show 0/1 classification and don't showcase multi-class probability bars in Gradio. |
| **`id2label` & `label2id` in model** | Saves label names inside `config.json` so inference code never needs hardcoded label lists. | **Hardcoding labels in `app.py`** breaks if you retrain on a different dataset or class order. |
| **Accuracy + Weighted & Macro F1** | Macro F1 exposes poor performance on rare classes; Weighted F1 reflects overall distribution. | **Accuracy alone** can look high on imbalanced datasets even when the model ignores minority classes. |
| **`EarlyStoppingCallback` + `load_best_model_at_end`** | Automatically restores the checkpoint with the highest validation F1 and stops if validation stops improving. | **Using the last epoch** risks deploying an overfitted checkpoint. |
| **Gradio (`app.py`)** | Built-in ML components (`gr.Label`, examples, warnings) and native zero-config hosting on Hugging Face Spaces. | **Flask/FastAPI + React** requires separate frontend/backend code and manual hosting setup. |

---

## 5. How to Run Everything Step-by-Step

### Step 1: Create a Virtual Environment & Install Dependencies
On Windows, use a local `.venv` inside the project folder so paths stay short (avoids Windows Long Path errors with `torch`):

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

### Step 3: Fine-Tune DistilBERT
No Hugging Face login is required to download `distilbert-base-uncased` or `dair-ai/emotion`:

```powershell
# Local run (CPU works, or use Google Colab T4 GPU for ~3-5 min training)
python -m src.train --epochs 3 --train-batch-size 16
```

To push your fine-tuned model to Hugging Face Hub (login required only for uploading):

```powershell
huggingface-cli login
python -m src.train --hub-model-id "<your-username>/distilbert-emotion" --push-to-hub
```

### Step 4: Run the Gradio App Locally
```powershell
python app.py
```
Open the URL printed in the terminal (usually `http://127.0.0.1:7860`).

### Step 5: Deploy to Hugging Face Spaces
1. Create a new **Gradio** Space on Hugging Face (CPU basic is free).
2. Upload/push `app.py`, `src/`, `requirements.txt`, and `README.md`.
3. In the Space **Settings → Variables and secrets**, add a **Variable**:
   - **Name:** `MODEL_ID`
   - **Value:** `<your-username>/distilbert-emotion`
4. Open your live Space and test normal sentences, empty text (error handling), and long paragraphs (truncation warning).

---

## 6. Viva Preparation
See [viva_prep.txt](viva_prep.txt) for 26 Basic-to-Advanced panel viva questions, model answers, and live troubleshooting scenarios.
