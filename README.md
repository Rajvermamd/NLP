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

# 🎭 DistilBERT Text Classification — Complete Deep-Dive NLP Guide

This repository is a complete, production-structured NLP project that fine-tunes **DistilBERT** (`distilbert-base-uncased`) on the **Emotion** dataset (`dair-ai/emotion`) using the Hugging Face `Trainer` API and deploys an interactive **Gradio** web application on **Hugging Face Spaces**.

This guide is written as a **complete end-to-end learning resource**—starting from the absolute basics of NLP, moving through every folder, file, function, and hyperparameter in this codebase, and finishing with Transformer internals, evaluation math, and production troubleshooting.

---

## Table of Contents
1. [Visual Big Picture: End-to-End Architecture](#1-visual-big-picture-end-to-end-architecture)
2. [How Transformers & DistilBERT Work (Basic → Advanced)](#2-how-transformers--distilbert-work-basic--advanced)
3. [Tokenization & Data Pipeline Deep Dive (`src/data.py`)](#3-tokenization--data-pipeline-deep-dive-srcdatapy)
4. [Training, Hyperparameters & Metrics Deep Dive (`src/config.py` & `src/train.py`)](#4-training-hyperparameters--metrics-deep-dive-srcconfigpy--srctrainpy)
5. [Inference, Error Handling & Gradio UI Deep Dive (`src/predict.py` & `app.py`)](#5-inference-error-handling--gradio-ui-deep-dive-srcpredictpy--apppy)
6. [Testing Deep Dive (`tests/test_pipeline.py`)](#6-testing-deep-dive-teststest_pipelinepy)
7. [Packages Used & Design Decisions (Why Used vs. Why NOT Used)](#7-packages-used--design-decisions-why-used-vs-why-not-used)
8. [Step-by-Step Setup, Training, Prediction & Deployment](#8-step-by-step-setup-training-prediction--deployment)
9. [Common Errors & Troubleshooting](#9-common-errors--troubleshooting)

---

## 1. Visual Big Picture: End-to-End Architecture

Every NLP classification system follows two main lifecycles: **Training (Offline)** and **Prediction (Online in Gradio)**.

```mermaid
flowchart TB
    subgraph TRAIN ["1. Training Pipeline (src/train.py)"]
        direction LR
        D1["dair-ai/emotion<br/>16k train / 2k val / 2k test"] --> D2["Validate & Clean<br/>(src/data.py)"]
        D2 --> D3["WordPiece Tokenizer<br/>+ Dynamic Padding"]
        D3 --> D4["DistilBERT +<br/>6-Class Head"]
        D4 --> D5["Trainer API<br/>3 Epochs + EarlyStopping"]
        D5 --> D6["Save best_model/<br/>& metrics.json"]
    end

    subgraph PREDICT ["2. Prediction Pipeline (app.py + src/predict.py)"]
        direction LR
        P1["User Input<br/>in Gradio UI"] --> P2["Validate Non-Empty<br/>& Check Length"]
        P2 --> P3["Tokenize<br/>(max_length=256)"]
        P3 --> P4["Load best_model/<br/>or HF Hub MODEL_ID"]
        P4 --> P5["Softmax<br/>Probabilities"]
        P5 --> P6["Display Top-6<br/>Emotion Bars"]
    end

    D6 -.->|"Saved locally or pushed to HF Hub"| P4
```

---

## 2. How Transformers & DistilBERT Work (Basic → Advanced)

### 2.1 Basic Level: Why Transformers?
Before Transformers (2017), NLP models like **RNNs** and **LSTMs** read sentences one word at a time from left to right. That had two big problems:
1. **Slow training:** You couldn't parallelize across words in a sentence.
2. **Forgetting long context:** By the end of a long paragraph, early words were partially forgotten.

**Transformers** process **all words in a sentence simultaneously** using **Self-Attention**, allowing every word to directly look at every other word in the sentence regardless of distance.

### 2.2 Intermediate Level: Encoder vs. Decoder Models
| Architecture | Attention Direction | Best Used For | Examples |
| :--- | :--- | :--- | :--- |
| **Encoder-Only** | Bidirectional (looks left & right) | Text classification, NER, search embeddings | BERT, **DistilBERT**, RoBERTa |
| **Decoder-Only** | Causal (looks left only) | Text generation, chat, code completion | GPT, Llama, Claude |
| **Encoder-Decoder** | Bidirectional encoder + causal decoder | Translation, summarization | T5, BART |

**Why Encoder-Only for this project?**
When classifying `"I am not happy at all"`, the word `"not"` modifies `"happy"`. Bidirectional attention lets every token attend to both past and future tokens, giving a rich sentence representation for classification while being much smaller and faster than generative LLMs.

### 2.3 Advanced Level: Inside a DistilBERT Layer & Knowledge Distillation
When a tokenized sentence enters `distilbert-base-uncased`:
1. **Embeddings Layer:** Each token ID is converted into a 768-dimensional vector (**Token Embedding**) and added to a **Positional Embedding** (so the model knows word order).
2. **6 Transformer Encoder Blocks:** Each block contains:
   - **Multi-Head Self-Attention:** Projects each token into **Query ($Q$)**, **Key ($K$)**, and **Value ($V$)** vectors across 12 attention heads:
     $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
     *Why divide by $\sqrt{d_k}$?* Large dot products push `softmax` into flat regions with near-zero gradients (vanishing gradients). Scaling keeps variance near `1`.
   - **Feed-Forward Network (FFN):** Two linear layers with GELU activation that transform each token's representation.
   - **Residual Connections + LayerNorm:** Stabilize gradient flow during training.
3. **Classification Head (`AutoModelForSequenceClassification`):**
   Takes the final hidden state of the first token (`[CLS]`, shape `[batch_size, 768]`), passes it through a pre-classifier linear layer + ReLU + dropout, and projects it to `6` output logits (`[batch_size, 6]`), one per emotion.

**How DistilBERT Was Created (Knowledge Distillation):**
Instead of training from scratch, a smaller 6-layer **student** (`DistilBERT`, 66M parameters) was trained to mimic a 12-layer **teacher** (`BERT-base`, 110M parameters) using a **triple loss**:
1. **Distillation Loss:** Matches the student's soft probability distribution to the teacher's soft probabilities.
2. **Masked Language Modeling (MLM) Loss:** Predicts masked words in sentences.
3. **Cosine Embedding Loss:** Aligns the direction of the student's hidden vectors with the teacher's hidden vectors.
Result: **40% smaller**, **60% faster**, retains **~97% of BERT's performance**.

---

## 3. Tokenization & Data Pipeline Deep Dive (`src/data.py`)

### 3.1 Step-by-Step Tokenization Example
Suppose the input is: `"I feel unhappily surprised!"`

1. **Lowercasing:** `distilbert-base-uncased` lowercases everything → `"i feel unhappily surprised!"`.
2. **WordPiece Splitting:** Common words stay whole; rare words split into subwords prefixed with `##`:
   `["[CLS]", "i", "feel", "un", "##happily", "surprised", "!", "[SEP]"]`
3. **Vocabulary Lookup (`input_ids`):**
   `[101, 1045, 2514, 4895, 24014, 4527, 999, 102]`
   - `101` is always `[CLS]`, `102` is always `[SEP]`.
4. **Attention Mask (`attention_mask`):**
   `[1, 1, 1, 1, 1, 1, 1, 1]` (`1` = real token, `0` = padding).

### 3.2 Why `DataCollatorWithPadding` Beats Static Padding
Sentences have different lengths. Suppose a batch has 2 sentences of length 5 and 8, and `max_length = 256`:
- **Static Padding (`padding="max_length"`):** Pads *both* sentences to 256 tokens → `2 x 256 = 512` tokens processed (mostly useless zeros).
- **Dynamic Padding (`DataCollatorWithPadding`):** Pads *only* to the longest sentence in that batch (`8`) → `2 x 8 = 16` tokens processed (**32x less work** for short tweets/sentences!).

### 3.3 Dataset Splits (`dair-ai/emotion`)
The `dair-ai/emotion` dataset has 20,000 labeled English sentences across 6 emotions (`0: sadness`, `1: joy`, `2: love`, `3: anger`, `4: fear`, `5: surprise`):
- **`train` (16,000 rows):** Used to compute loss and update model weights.
- **`validation` (2,000 rows):** Evaluated at the end of every epoch to detect overfitting and select the best checkpoint.
- **`test` (2,000 rows):** Held out completely until training ends to give an unbiased final score.

### 3.4 Functions Inside `src/data.py`
1. **`validate_dataset(dataset, config)`**
   - Checks that `dataset` is a `DatasetDict`, contains `"train"` and `"validation"` splits, and contains `text` and `label` columns.
   - *Why:* Fails immediately with a clear error message if someone passes a misconfigured dataset.
2. **`extract_label_mappings(dataset, label_column)`**
   - Reads the `ClassLabel` feature to build:
     - `id2label`: `{0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}`
     - `label2id`: `{"sadness": 0, "joy": 1, ...}`
   - *Why:* Storing these in the model's `config.json` means inference always outputs human-readable emotion names instead of raw integers.
3. **`load_and_prepare_data(config)`**
   - Downloads/caches the dataset with `load_dataset`.
   - Filters out `None` or whitespace-only strings (`_is_valid_row`) so blank inputs never corrupt training.
   - Tokenizes in parallel batches (`.map(_tokenize, batched=True)`) and drops the raw `text` column since the model only needs `input_ids`, `attention_mask`, and `label`.
   - Returns `(tokenized_dataset, tokenizer, data_collator, id2label, label2id)`.

---

## 4. Training, Hyperparameters & Metrics Deep Dive (`src/config.py` & `src/train.py`)

### 4.1 Visual Training Loop

```mermaid
flowchart TD
    START["Load Config & Seed (42)"] --> DATA["Prepare Tokenized Data & Collator"]
    DATA --> MODEL["Load DistilBERT + 6-Class Head"]
    MODEL --> EPOCH["Start Epoch (1..3)"]
    EPOCH --> BATCH["Process Batch of 16<br/>Forward Pass -> CrossEntropy Loss -> Backprop"]
    BATCH -->|"More batches"| BATCH
    BATCH -->|"Epoch complete"| EVAL["Evaluate on Validation Split<br/>Compute Accuracy, Weighted F1, Macro F1"]
    EVAL --> CHECK{"Did Weighted F1<br/>improve?"}
    CHECK -->|"Yes"| SAVE["Save Checkpoint<br/>(keep best 2 only)"]
    CHECK -->|"No (2 epochs in a row)"| EARLY["EarlyStoppingCallback stops training"]
    SAVE -->|"More epochs left"| EPOCH
    SAVE -->|"All epochs done"| BEST["Load Best Checkpoint<br/>(load_best_model_at_end=True)"]
    EARLY --> BEST
    BEST --> TEST["Evaluate on Test Split + Save best_model/ & metrics.json"]
```

### 4.2 Every Setting in `ProjectConfig` & `TrainingArguments` Explained

| Parameter | Value | Why This Value? |
| :--- | :--- | :--- |
| **`model_name`** | `"distilbert-base-uncased"` | Fast, lightweight encoder pre-trained on English Wikipedia + BookCorpus. |
| **`max_length`** | `256` | Emotion sentences are short; 256 covers nearly 100% of examples while using half the memory of 512. |
| **`learning_rate`** | `2e-5` (`0.00002`) | Standard fine-tuning LR for BERT/DistilBERT. High LRs (e.g., `1e-3`) destroy pre-trained weights (*catastrophic forgetting*). |
| **`warmup_ratio`** | `0.1` (10%) | Linearly ramps LR from `0` to `2e-5` over the first 10% of steps so randomly initialized head gradients don't shock the encoder. |
| **`weight_decay`** | `0.01` | L2 regularization penalty on weights to discourage memorization (overfitting). |
| **`train_batch_size`** | `16` | Balances GPU memory usage with stable gradient estimates (`16,000 / 16 = 1,000` steps/epoch). |
| **`eval_batch_size`** | `32` | Evaluation doesn't store gradients, so we can use double the batch size for faster eval. |
| **`num_train_epochs`** | `3` | Fine-tuning converges quickly; more epochs often start overfitting. |
| **`eval_strategy`** & **`save_strategy`** | `"epoch"` | Evaluates and saves once per full pass so checkpoint selection aligns with full epochs. |
| **`load_best_model_at_end`** | `True` | Guarantees the final saved model is the **highest-F1** checkpoint, not necessarily the last epoch. |
| **`metric_for_best_model`** | `"f1"` | Picks the best checkpoint using Weighted F1 instead of raw loss or accuracy. |
| **`save_total_limit`** | `2` | Deletes older checkpoints automatically to save disk space. |
| **`fp16`** | `torch.cuda.is_available()` | Automatically uses 16-bit mixed precision on NVIDIA GPUs (2x faster, ~40% less VRAM) and falls back to `fp32` on CPU. |
| **`seed`** | `42` | Fixes Python/NumPy/PyTorch RNGs for reproducible runs. |

### 4.3 Understanding Loss, Accuracy, Precision, Recall & F1

1. **Cross-Entropy Loss (used during training):**
   Measures how confident and right the model is. If the true label is `joy` and the model predicts `0.95` for `joy`, loss is `-log(0.95) = 0.05` (very low). If it predicts `0.10`, loss is `-log(0.10) = 2.30` (high penalty).
2. **Accuracy:**
   $$\text{Accuracy} = \frac{\text{Correct Predictions}}{\text{Total Predictions}}$$
   *Trap:* On an imbalanced dataset (90% `joy`, 10% `fear`), predicting `joy` for everything gets 90% accuracy while completely failing on `fear`.
3. **Precision, Recall & F1 (per class):**
   - **Precision:** When the model predicts `fear`, how often is it actually `fear`?
   - **Recall:** Out of all actual `fear` sentences, how many did the model catch?
   - **F1 Score:** Harmonic mean of Precision and Recall:
     $$F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
   - **Macro F1:** Simple average of F1 across all 6 classes (every class has equal importance).
   - **Weighted F1:** Average of F1 weighted by how many samples each class has.

### 4.4 Error Handling in `src/train.py`
- **`torch.cuda.OutOfMemoryError`:** Caught explicitly and re-raised with actionable fixes (lower `--train-batch-size`, lower `--max-length`, or enable gradient accumulation).
- **Hub Push Validation:** Verifies `--hub-model-id` is provided before attempting `trainer.push_to_hub()` and gives a clear auth/permission error message if upload fails.

---

## 5. Inference, Error Handling & Gradio UI Deep Dive (`src/predict.py` & `app.py`)

### 5.1 Visual Prediction & Validation Flow

```mermaid
flowchart TD
    REQ["User submits text in Gradio"] --> EMPTY{"Empty or<br/>whitespace only?"}
    EMPTY -->|"Yes"| ERR1["Raise ValueError -> gr.Error:<br/>Please enter some text"]
    EMPTY -->|"No"| LOAD["get_classifier() lazy-loads<br/>MODEL_ID or best_model/"]
    LOAD -->|"Load fails"| ERR2["Raise RuntimeError -> gr.Error:<br/>Model inference failed"]
    LOAD -->|"Success"| TOK["Count tokens & tokenize<br/>(max_length=256)"]
    TOK --> TRUNC{"Token count > 256?"}
    TRUNC -->|"Yes"| WARN["Trigger gr.Warning:<br/>Input was truncated"]
    TRUNC -->|"No"| FWD["torch.no_grad() -> model(**encoded).logits"]
    WARN --> FWD
    FWD --> SOFT["torch.softmax(logits, dim=-1)"]
    SOFT --> MAP["Map IDs via config.id2label<br/>Return PredictionResult"]
    MAP --> UI["Gradio gr.Label renders<br/>Top-6 Emotion Probabilities"]
```

### 5.2 How `src/predict.py` Works
1. **`resolve_model_source(model_source)`** checks in priority order:
   1. Explicit `model_source` argument passed in Python.
   2. `MODEL_ID` environment variable (used on Hugging Face Spaces).
   3. Local `artifacts/distilbert-emotion/best_model` directory.
   If none exist, raises a clear `FileNotFoundError` telling you how to train or set `MODEL_ID`.
2. **`TextClassifier.predict(text)`**:
   - Validates `isinstance(text, str)` and `text.strip() != ""`.
   - Checks `len(tokenizer.encode(cleaned, add_special_tokens=True)) > self.max_length` to set `was_truncated=True/False`.
   - Runs forward pass inside `with torch.no_grad():` (disables gradient tracking to save memory and speed up CPU/GPU inference).
   - Applies `torch.softmax(logits, dim=-1)` to convert raw logits into rounded 4-decimal probabilities.
   - Returns a `PredictionResult(label, confidence, scores, was_truncated)`.

### 5.3 How `app.py` Works
- **Lazy Singleton Caching (`get_classifier()`):** Loads the model once on the first request and caches it in `_CLASSIFIER` so subsequent predictions take milliseconds instead of reloading weights every time.
- **User-Friendly Errors:** Catches invalid inputs (`gr.Error`) and long-text truncation (`gr.Warning`) without ever exposing raw Python tracebacks to end users.
- **`gr.Interface`:** Renders a clean 4-line `gr.Textbox`, `gr.Label(num_top_classes=6)` confidence bars, and 5 curated `EXAMPLES` covering different emotions. `flagging_mode="never"` keeps the UI clean.

---

## 6. Testing Deep Dive (`tests/test_pipeline.py`)

Automated tests verify core logic in seconds **without** needing a GPU, internet access, or downloading DistilBERT:

| Test Function | What It Verifies |
| :--- | :--- |
| `test_validate_dataset_passes` | Valid `DatasetDict` with `train`/`validation` and `text`/`label` passes cleanly. |
| `test_validate_dataset_missing_split_raises` | Missing `"validation"` split raises `ValueError` with a descriptive message. |
| `test_extract_label_mappings` | `ClassLabel` names map accurately to `id2label` and `label2id`. |
| `test_resolve_model_source_uses_env` | `MODEL_ID` environment variable overrides local default path. |
| `test_resolve_model_source_missing_raises` | Missing local model and unset `MODEL_ID` raises `FileNotFoundError`. |
| `test_predict_rejects_empty_text` | Whitespace-only input `"   "` raises `ValueError` before touching the model. |

---

## 7. Packages Used & Design Decisions (Why Used vs. Why NOT Used)

### Packages
- **`transformers`**: Model (`AutoModelForSequenceClassification`), tokenizer (`AutoTokenizer`), `DataCollatorWithPadding`, `TrainingArguments`, `Trainer`, `EarlyStoppingCallback`.
- **`datasets`**: Streams/caches Hugging Face datasets (`load_dataset`) and runs fast Arrow-backed `.map()` and `.filter()`.
- **`evaluate` + `scikit-learn`**: Standard, reproducible metric computation (`accuracy`, `f1`).
- **`torch` + `accelerate`**: Tensor computation, `cuda` / `cpu` execution, `fp16` mixed precision.
- **`gradio`**: Rapid ML web UI + native Hugging Face Spaces integration.
- **`huggingface-hub`**: Authentication & uploading checkpoints via `--push-to-hub`.
- **`pytest`**: Unit testing framework.

### Design Decisions
| Choice Made | Why We Used It | Why We Did NOT Use the Alternative |
| :--- | :--- | :--- |
| **`distilbert-base-uncased`** | 40% smaller & 60% faster than BERT; 97% accuracy; runs on free Colab GPUs & CPU Spaces. | **Full BERT** is slower; **GPT/LLMs** are decoder-only (built for generation, excessive latency/cost for 6-class classification). |
| **Hugging Face `Trainer` API** | Abstracts optimizer, LR warmup, `fp16`, checkpointing, early stopping, and Hub upload. | **Raw PyTorch loop** requires 100+ lines of manual boilerplate and is error-prone. |
| **`DataCollatorWithPadding`** | Dynamic per-batch padding saves memory and compute. | **Static `padding="max_length"`** pads short sentences with hundreds of wasted `0`s. |
| **`dair-ai/emotion` (6 classes)** | Showcases multi-class `id2label` mapping and Macro/Weighted F1. | **Binary sentiment (2 classes)** doesn't demonstrate multi-class confidence bars as clearly. |
| **`id2label` in `config.json`** | Self-describing model artifacts; zero hardcoded labels in `app.py`. | **Hardcoding labels in `app.py`** breaks if you retrain on another dataset. |
| **Modular `src/` + `tests/`** | Clean separation of config, data, training, inference, UI, and tests. | **Single monolithic script/notebook** is hard to test, reuse, and deploy to Spaces. |

---

## 8. Step-by-Step Setup, Training, Prediction & Deployment

### Step 1: Create `.venv` and Install Dependencies
On Windows, always use a local `.venv` inside the project folder so file paths stay under Windows' 260-character limit:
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
# Default run (3 epochs, batch size 16, lr 2e-5, max_length 256)
python -m src.train
```

All available CLI options:
```powershell
python -m src.train `
  --dataset-name dair-ai/emotion `
  --output-dir artifacts/distilbert-emotion `
  --epochs 3 `
  --train-batch-size 16 `
  --learning-rate 2e-5 `
  --max-length 256
```

Train and upload to Hugging Face Hub (login required only for uploading):
```powershell
huggingface-cli login
python -m src.train --hub-model-id "<your-username>/distilbert-emotion" --push-to-hub
```
*(Tip: If your local PC has no NVIDIA GPU, run Step 3 in a free **Google Colab T4 GPU** runtime—it finishes in ~3–5 minutes.)*

### Step 4: Run the Gradio GUI Locally
```powershell
# Uses artifacts/distilbert-emotion/best_model by default
python app.py
```
Or point it at a Hugging Face Hub model:
```powershell
$env:MODEL_ID = "<your-username>/distilbert-emotion"
python app.py
```
Open `http://127.0.0.1:7860` in your browser.

### Step 5: Use Inference in Your Own Python Script
```python
from src.predict import TextClassifier

classifier = TextClassifier()
result = classifier.predict("I am thrilled that everything worked!")
print(result.label, result.confidence)
print(result.scores)
```

### Step 6: Deploy to Hugging Face Spaces
1. Create a new **Gradio** Space on Hugging Face (**CPU basic** hardware).
2. Push `app.py`, `src/`, `requirements.txt`, and `README.md` (keep `.venv/` and `artifacts/` excluded via `.gitignore`).
3. In your Space **Settings → Variables and secrets**, add:
   - **Name:** `MODEL_ID`
   - **Value:** `<your-username>/distilbert-emotion`
4. Wait for the Space to build, then test normal inputs, empty text, and >256-token paragraphs.

---

## 9. Common Errors & Troubleshooting

| Error / Symptom | Cause | Fix |
| :--- | :--- | :--- |
| **`OSError: [Errno 2] No such file or directory ... predicated_tile_access_iterator_residual_last.h`** | Installing `torch` globally into Windows Store Python hits the 260-char path limit. | Create and use a local `.venv` in the project folder (`python -m venv .venv`). |
| **`ModuleNotFoundError: No module named 'src'`** when running `pytest` | `pytest` didn't have project root on `PYTHONPATH`. | Keep `pyproject.toml` (`pythonpath = ["."]`) in the root directory. |
| **`FileNotFoundError: No fine-tuned model found`** | Tried running `app.py` before training or setting `MODEL_ID`. | Run `python -m src.train` first, or set `$env:MODEL_ID = "<user>/<repo>"`. |
| **`CUDA out of memory`** during training | Batch size or sequence length exceeds GPU VRAM. | Lower `--train-batch-size 8` or `--max-length 128`. |
| **GitHub push rejected (>100 MB file)** | Committed `artifacts/` model weights to Git. | Ensure `.gitignore` ignores `artifacts/` and host weights on Hugging Face Hub instead. |

---

## Viva Preparation
See [viva_prep.txt](viva_prep.txt) for 26 Basic-to-Advanced panel viva questions, model answers, and live troubleshooting scenarios.
