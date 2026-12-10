# Panel Viva Questions & Model Answers — Month 4 Assessment

**Format:** 15–25 minutes | 2–3 panel members | Weight: 40% (must score ≥ 70%)
**Focus Areas:**
1. Core concepts behind Transformers & NLP with Hugging Face
2. Walkthrough & defence of your practical (`DistilBERT` + `Trainer` + `Gradio` on HF Spaces)
3. Live troubleshooting / "What would you change?" scenarios

---

## Part 1: Core Concepts (Transformers & Hugging Face)

### Q1. What is self-attention, and why do we divide by $\sqrt{d_k}$?
**Answer:**
Self-attention lets every token in a sequence attend to every other token to build context-aware representations. Each token embedding is projected into three vectors: **Query ($Q$)**, **Key ($K$)**, and **Value ($V$)**, and attention is computed as:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
We divide by $\sqrt{d_k}$ because when the key dimension $d_k$ is large, the dot products $QK^T$ grow large in magnitude, pushing `softmax` into regions with extremely small gradients (vanishing gradients). Scaling keeps the variance around 1 so training stays stable.

---

### Q2. Why use an encoder-only model like DistilBERT for text classification instead of a decoder-only LLM (like GPT)?
**Answer:**
Encoder-only models use **bidirectional self-attention**, meaning each token sees context from both the left and right, which is ideal for understanding a whole sentence and mapping it to a fixed set of labels. Decoder-only models use causal (left-to-right) attention for text generation and are much heavier and slower for simple classification tasks.

---

### Q3. How does DistilBERT differ from BERT?
**Answer:**
DistilBERT is trained using **knowledge distillation** (a smaller student model trained to mimic a larger `bert-base-uncased` teacher model):
- **Architecture:** 6 Transformer encoder layers instead of 12 (same hidden size 768), no token-type embeddings, and no NSP (Next Sentence Prediction) head.
- **Training loss:** Triple loss combining distillation loss (soft teacher probabilities), masked language modeling (MLM) loss, and cosine-embedding loss (aligning hidden states).
- **Trade-off:** ~40% fewer parameters (~66M vs ~110M), ~60% faster inference, while retaining ~97% of BERT's language understanding performance.

---

### Q4. How does WordPiece tokenization work, and what are `[CLS]`, `[SEP]`, and `attention_mask`?
**Answer:**
- **WordPiece** splits rare or unknown words into frequent subword units (e.g., `"unhappily"` → `["un", "##happily"]`), keeping vocabulary size manageable (~30,522 tokens) while avoiding out-of-vocabulary (`[UNK]`) issues.
- **`[CLS]`** is prepended to the sequence; its final hidden state is pooled as the aggregate sequence representation for classification.
- **`[SEP]`** marks the end of a sequence (or separates sentence pairs).
- **`attention_mask`** is a binary tensor (`1` for real tokens, `0` for padding tokens) so self-attention ignores padding.

---

### Q5. What does `AutoModelForSequenceClassification` add on top of base DistilBERT?
**Answer:**
It loads the pre-trained DistilBERT encoder and attaches a randomly initialized **sequence classification head** (a pre-classifier linear layer + dropout + final linear layer projecting from hidden size 768 to `num_labels` logits). During fine-tuning, both the classification head and the encoder weights are updated using Cross-Entropy loss.

---

### Q6. Why did you use `DataCollatorWithPadding` instead of padding everything to `max_length` during tokenization?
**Answer:**
Padding every example in the entire dataset to `max_length` (e.g., 256) wastes memory and compute on `[PAD]` tokens when most sentences are short. `DataCollatorWithPadding` applies **dynamic padding**—it pads each batch only to the length of the longest sequence in *that specific batch*, speeding up training and reducing memory usage.

---

### Q7. What does the Hugging Face `Trainer` API handle for you?
**Answer:**
`Trainer` abstracts the boilerplate PyTorch training loop: forward/backward passes, optimizer (`AdamW`) and learning-rate scheduler setup, gradient clipping, mixed precision (`fp16`), periodic evaluation (`eval_strategy`), checkpoint saving (`save_strategy`), best-model tracking (`load_best_model_at_end`), callbacks (`EarlyStoppingCallback`), and Hub integration (`push_to_hub`).

---

### Q8. Why track both Accuracy and F1 (weighted & macro) instead of Accuracy alone?
**Answer:**
Accuracy can be misleading if classes are imbalanced—a model predicting only the majority class can still get high accuracy. **Macro F1** treats every class equally (highlighting poor performance on minority classes), while **Weighted F1** accounts for class support. Tracking both gives a realistic view of model performance.

---

## Part 2: Practical Walkthrough & Design Defence

### Q9. Walk us through your project end-to-end (2-minute summary).
**Answer:**
1. **`src/config.py`**: Centralizes hyperparameters (`distilbert-base-uncased`, `dair-ai/emotion`, `max_length=256`, `lr=2e-5`, `epochs=3`, `seed=42`).
2. **`src/data.py`**: Loads `dair-ai/emotion`, validates required splits (`train`, `validation`) and columns (`text`, `label`), filters empty/null strings, extracts `id2label`/`label2id`, tokenizes with truncation, and creates a `DataCollatorWithPadding`.
3. **`src/train.py`**: Initializes `AutoModelForSequenceClassification` with `id2label`/`label2id`, configures `TrainingArguments` (epoch-level eval/save, `load_best_model_at_end=True` on `f1`, `fp16` when CUDA is available, `EarlyStoppingCallback`), runs `Trainer.train()`, evaluates on validation/test sets, and saves `best_model/` and `metrics.json` (with optional `--push-to-hub`).
4. **`src/predict.py` & `app.py`**: `TextClassifier` resolves `MODEL_ID` or local `best_model/`, validates non-empty input, detects truncation, and runs softmax inference. `app.py` wraps this in a Gradio `Interface` with lazy loading, `gr.Error` / `gr.Warning`, and curated examples for Hugging Face Spaces.

---

### Q10. Why did you choose `learning_rate=2e-5`, `weight_decay=0.01`, and `num_train_epochs=3`?
**Answer:**
Pre-trained Transformers already have rich linguistic representations; a high learning rate (like `1e-3`) would cause catastrophic forgetting and destabilize training. `2e-5` with a `0.1` warmup ratio gently adapts the weights, `weight_decay=0.01` regularizes against overfitting, and 3 epochs (with `EarlyStoppingCallback`) is standard for fine-tuning BERT/DistilBERT on ~16k examples without overfitting.

---

### Q11. Why did you pass `id2label` and `label2id` to `AutoModelForSequenceClassification`?
**Answer:**
By storing `id2label` and `label2id` inside `config.json` when saving the model, downstream inference (`src/predict.py` or HF `pipeline`) automatically maps class indices (`0..5`) to human-readable emotion names (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`) without hardcoding labels in `app.py`.

---

### Q12. What error handling did you implement across the pipeline?
**Answer:**
- **`src/data.py`**: Wraps `load_dataset` in a clear `RuntimeError`, validates required splits and columns (`validate_dataset`), and filters null/whitespace-only rows.
- **`src/train.py`**: Catches `torch.cuda.OutOfMemoryError` with actionable remediation hints, checks `hub_model_id` before pushing, and wraps Hub push failures.
- **`src/predict.py` & `app.py`**: Validates `MODEL_ID` / local model existence (`resolve_model_source`), rejects empty/whitespace inputs (`ValueError` → `gr.Error`), catches model load/inference failures cleanly, and emits a `gr.Warning` if the input exceeded `max_length` tokens and was truncated.

---

### Q13. How does your Gradio app deploy to Hugging Face Spaces?
**Answer:**
`README.md` includes the Hugging Face Spaces YAML frontmatter (`sdk: gradio`, `app_file: app.py`), `requirements.txt` pins the dependencies, and `app.py` reads the `MODEL_ID` environment variable (configured in Space Settings → Variables) to load the fine-tuned model from Hugging Face Hub on startup.

---

## Part 3: Live Troubleshooting & "What Would You Change?" Scenarios

### Scenario 1: Training loss keeps dropping, but validation loss starts rising after Epoch 2. What is happening and what would you change?
**Diagnosis:** **Overfitting**—the model is memorizing training examples rather than generalizing.
**Fixes:**
- Rely on `load_best_model_at_end=True` + `EarlyStoppingCallback(early_stopping_patience=1)` or reduce `num_train_epochs` to 2.
- Increase regularization (`weight_decay` from `0.01` to `0.05`, or increase `seq_classif_dropout` in DistilBERT config).
- Lower the learning rate slightly (e.g., `1e-5`) or add more/cleaner training data.

---

### Scenario 2: Your dataset has severe class imbalance (e.g., 85% `joy`, 2% `surprise`), and the model rarely predicts `surprise`. What would you change?
**Diagnosis:** Standard Cross-Entropy loss is dominated by majority-class gradients, and accuracy hides minority-class failure.
**Fixes:**
- Set `metric_for_best_model="f1_macro"` instead of weighted F1 or accuracy so minority classes matter equally during checkpoint selection.
- Compute inverse class weights (e.g., via `sklearn.utils.class_weight.compute_class_weight`) and subclass `Trainer.compute_loss` to pass `weight=class_weights` into `torch.nn.CrossEntropyLoss`.
- Use stratified train/val splits and inspect a per-class confusion matrix.

---

### Scenario 3: You get `CUDA out of memory` during `trainer.train()`. How do you fix it without changing the dataset?
**Diagnosis:** Batch activations + optimizer states + gradients exceed GPU VRAM.
**Fixes:**
- Reduce `per_device_train_batch_size` (e.g., `16` → `8` or `4`) and set `gradient_accumulation_steps=2` (or `4`) to preserve the same effective batch size.
- Enable mixed precision (`fp16=True` or `bf16=True`).
- Reduce `max_length` (e.g., `256` → `128` if texts are short tweets/sentences).
- Enable `gradient_checkpointing=True` (trades extra compute for lower activation memory).

---

### Scenario 4: In production, users paste 1,000-word emails, but DistilBERT's limit is 512 tokens. What happens now and what would you change?
**Diagnosis:** Currently, `truncation=True` with `max_length=256` drops everything after 256 tokens (losing end-of-document context).
**Fixes:**
- **Quick fix:** Raise `max_length` up to `512` (DistilBERT's positional embedding limit) or use head+tail truncation (keep first 128 + last 382 tokens).
- **Chunking:** Split long text into overlapping windows (e.g., 512 tokens with stride 128) and average/max-pool the predicted probabilities.
- **Model change:** Switch to a long-context encoder like `allenai/longformer-base-4096` or `answerdotai/ModernBERT-base` (supports up to 8,192 tokens).

---

### Scenario 5: Your Gradio Space on free CPU hardware takes 2–3 seconds per request. How would you speed it up?
**Fixes:**
- Export the fine-tuned model to **ONNX** using Hugging Face `optimum` (`ORTModelForSequenceClassification`) and apply **dynamic INT8 quantization**, which typically cuts CPU inference latency by 2–4× with minimal accuracy loss.
- Keep lazy-loading/caching of the model in memory (already done in `app.py` via `get_classifier()`) and avoid reloading per request.
- Enable Gradio queuing (`demo.queue()`) with batching if handling concurrent users.

---

### Scenario 6: A user submits `"   "` (whitespace) or emojis, or the `MODEL_ID` Space variable is misspelled. How does your app behave?
**Answer:**
- **Whitespace / empty string:** Caught by `classify_text()` in `app.py` and `TextClassifier.predict()` in `src/predict.py`, raising a clean `gr.Error("Please enter some text before submitting.")` instead of crashing or returning bogus predictions.
- **Misspelled `MODEL_ID`:** `get_classifier()` catches the load failure, logs the traceback, and surfaces a readable `gr.Error` in the UI instead of a raw Python stack trace.
