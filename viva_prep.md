# Panel Viva Questions & Model Answers (With Real Examples) — Month 4 Assessment

**Format:** 15–25 minutes | 2–3 panel members | Weight: 40% (must score ≥ 70%)
**Focus Areas:**
1. Core concepts behind Transformers & NLP with Hugging Face
2. Walkthrough & defence of your practical (`DistilBERT` + `Trainer` + `Gradio` on HF Spaces)
3. Live troubleshooting / "What would you change?" scenarios

---

## Part 1: Core Concepts (Transformers & Hugging Face)

### Q1. What is Self-Attention ($Q$, $K$, $V$), and why do we divide by $\sqrt{d_k}$?
**Simple Explanation:**
Self-attention lets every word in a sentence look at all other words to figure out what it means in context. To do this, each word creates three vectors:
- **Query ($Q$):** *"What am I looking for?"* (like a search query you type on YouTube).
- **Key ($K$):** *"What do I represent?"* (like the title/tags on each YouTube video).
- **Value ($V$):** *"What information do I carry?"* (like the actual video content you get after clicking).

**Concrete Example:**
Sentence: `"The cat sat on the mat because it was tired."`
- When the model reads `"it"`, `"it"` sends out a **Query** asking *"Which noun am I?"*.
- Every word offers its **Key**: `"cat"` (animal, singular), `"mat"` (object), `"sat"` (verb).
- `"it"`'s Query matches `"cat"`'s Key best → attention weights might be `cat: 0.85`, `mat: 0.05`, others: `0.10`.
- `"it"` then mixes `85%` of `"cat"`'s **Value** + `5%` of `"mat"`'s **Value** → now the model knows `"it"` means `"cat"`.

**Formula & Why $\sqrt{d_k}$:**
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
If $d_k$ (vector size, e.g., `64`) is large, $QK^T$ produces huge numbers (like `50` vs `-40`). Passing huge numbers into `softmax` pushes outputs to `1.0` and `0.0` where gradients become almost zero (**vanishing gradients**), stopping learning. Dividing by $\sqrt{d_k}$ (`8`) keeps numbers small and training stable.

---

### Q2. Why use an Encoder-only model (DistilBERT) instead of a Decoder-only LLM (like GPT)?
**Simple Explanation:**
- **Encoder-only (DistilBERT):** Reads the **entire sentence in both directions** (left-to-right AND right-to-left) at the same time.
- **Decoder-only (GPT):** Reads **left-to-right only** because it is designed to predict the *next* word.

**Concrete Example:**
Sentence: `"I am not happy at all"`
To know `"happy"` is actually negative here, the model needs to see `"not"` on the left and `"at all"` on the right. Bidirectional attention captures that full context in 66M parameters, whereas a generative LLM (billions of parameters) is slower, costlier, and overkill for 6-class classification.

---

### Q3. How does DistilBERT differ from BERT?
**Simple Explanation:**
DistilBERT is a **compressed student** trained to imitate a larger **teacher** (`bert-base-uncased`) using **Knowledge Distillation**.

**Concrete Example:**
Suppose a teacher (BERT, 12 layers, 110M params) looks at `"I got promoted!"` and outputs soft probabilities:
`joy: 0.90, surprise: 0.08, sadness: 0.02`.
Instead of training only on hard labels (`joy: 1, others: 0`), the smaller student (DistilBERT, 6 layers, 66M params) learns from the teacher's soft probabilities too, using a **triple loss**:
1. **Distillation loss:** Match the teacher's soft probabilities.
2. **MLM loss:** Predict masked words (`"I got [MASK]!"` → `"promoted"`).
3. **Cosine embedding loss:** Align hidden vector directions with the teacher.

**Result:** **40% smaller**, **60% faster**, keeps **~97%** of BERT's performance.

---

### Q4. How does WordPiece tokenization work, and what are `[CLS]`, `[SEP]`, and `attention_mask`?
**Simple Explanation:**
Models only understand numbers, not words. WordPiece breaks rare words into common pieces so the vocabulary stays small (~30,522 tokens) without failing on unknown words.

**Concrete Example:**
Input: `"I feel unhappily"`
1. **Tokens:** `["[CLS]", "i", "feel", "un", "##happily", "[SEP]"]`
   - `[CLS]` = Start token; its final vector summarizes the whole sentence for classification.
   - `##happily` = `##` means attached to `"un"`.
   - `[SEP]` = End-of-sentence separator.
2. **`input_ids`:** `[101, 1045, 2514, 4895, 24014, 102]`
3. **`attention_mask`:** `[1, 1, 1, 1, 1, 1]` (if padded with two `0`s at the end, the mask becomes `[1, 1, 1, 1, 1, 1, 0, 0]` so attention ignores the `0`s).

---

### Q5. What does `AutoModelForSequenceClassification` add on top of base DistilBERT?
**Simple Explanation:**
Base DistilBERT only outputs contextual vectors for each token; it doesn't know how to classify emotions yet. `AutoModelForSequenceClassification` attaches a **classification head** on top of the `[CLS]` token vector.

**Concrete Example:**
1. `[CLS]` vector comes out of DistilBERT with size `768`.
2. The classification head runs a linear layer (`768 → 768` + ReLU + dropout) and a final linear layer (`768 → 6` for our 6 emotions).
3. Output = 6 raw logits, e.g. `[-1.2, 4.5, 0.3, -2.0, -1.5, 0.1]`.

---

### Q6. Why did you use `DataCollatorWithPadding` instead of padding everything to `max_length=256`?
**Concrete Example:**
Suppose a batch has 2 short tweets:
- Tweet A: 5 tokens (`"I am so happy!"`)
- Tweet B: 7 tokens (`"This is the best day ever!"`)
- **Static padding (`max_length=256`):** Pads *both* to 256 → `512` tokens computed (500 wasted zeros!).
- **`DataCollatorWithPadding` (dynamic padding):** Pads Tweet A to length `7` (just 2 zeros) → `14` tokens computed (**36x less wasted work**).

---

### Q7. What does the Hugging Face `Trainer` API handle for you?
**Simple Explanation:**
Instead of writing a 100-line PyTorch loop by hand (`optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, learning rate scheduling, mixed precision, evaluation, checkpoint saving), `Trainer` handles all of it from `TrainingArguments` + `EarlyStoppingCallback` + `compute_metrics`.

---

### Q8. Why track both Accuracy and F1 (Weighted & Macro) instead of Accuracy alone?
**Concrete Example:**
Imagine 100 test sentences: **95 are `joy`** and **5 are `surprise`**.
If a broken model predicts `joy` for *every* sentence:
- **Accuracy = 95%** (looks great, but completely fails on `surprise`!).
- **`surprise` F1 = 0.00**, so **Macro F1** (average across all classes equally) drops sharply and immediately exposes the failure.
**Weighted F1** averages F1 weighted by class size, while **Macro F1** treats every class equally.

---

## Part 2: Practical Walkthrough & Design Defence

### Q9. Walk us through your project end-to-end (2-minute summary).
**Answer:**
1. **`src/config.py`**: Centralizes `ProjectConfig` (`distilbert-base-uncased`, `dair-ai/emotion`, `max_length=256`, `lr=2e-5`, `epochs=3`, `seed=42`).
2. **`src/data.py`**: Downloads `dair-ai/emotion`, validates `train`/`validation` splits and columns, removes blank rows, extracts `id2label`/`label2id`, tokenizes in batches, and creates `DataCollatorWithPadding`.
3. **`src/train.py`**: Loads DistilBERT with 6-class head, trains with `Trainer` + `EarlyStoppingCallback`, logs Accuracy/Weighted F1/Macro F1, and saves `best_model/` + `metrics.json`.
4. **`src/predict.py` & `app.py`**: `TextClassifier` loads `MODEL_ID` or local `best_model/`, rejects empty text, checks for truncation, runs `softmax`, and `app.py` displays Top-6 emotion bars in Gradio.

---

### Q10. Why did you choose `learning_rate=2e-5`, `weight_decay=0.01`, and `num_train_epochs=3`?
**Concrete Example:**
DistilBERT already knows English grammar. If you use a big learning rate like `1e-3`, the first few batches will violently overwrite its pre-trained weights (**catastrophic forgetting**). A tiny `2e-5` (`0.00002`) with `10%` warmup gently nudges the weights, `weight_decay=0.01` prevents weights from growing too large, and `3` epochs on 16,000 rows (`3,000` steps) is enough to converge without memorizing.

---

### Q11. Why pass `id2label` and `label2id` to `AutoModelForSequenceClassification`?
**Concrete Example:**
Without them, the model outputs `LABEL_1` instead of `"joy"`. Passing `{0: "sadness", 1: "joy", ...}` saves the names into `best_model/config.json`, so `app.py` automatically displays `"joy"` without hardcoding any label list.

---

### Q12. What error handling did you implement across the pipeline?
**Concrete Examples:**
- **`src/data.py`**: If a dataset is missing `"validation"` or `"text"`, `validate_dataset` raises a clear `ValueError` immediately.
- **`src/train.py`**: If GPU runs out of memory, `torch.cuda.OutOfMemoryError` is caught with instructions to lower `--train-batch-size` or `--max-length`.
- **`src/predict.py` & `app.py`**:
  - User submits `"   "` → `gr.Error("Please enter some text before submitting.")`.
  - User pastes 400 words (>256 tokens) → `gr.Warning("Input exceeded 256 tokens and was truncated...")`.
  - Missing `MODEL_ID` / `best_model` → clear `FileNotFoundError` / `gr.Error` instead of crashing.

---

### Q13. How does your Gradio app deploy to Hugging Face Spaces?
**Answer:**
`README.md` has the HF Spaces YAML header (`sdk: gradio`, `app_file: app.py`), `requirements.txt` lists dependencies, `.gitignore` excludes `.venv/` and `artifacts/`, and `app.py` reads the `MODEL_ID` Space Variable to download the fine-tuned model from Hugging Face Hub on startup.

---

## Part 3: Live Troubleshooting & "What Would You Change?" Scenarios

### Scenario 1: Training loss drops from `1.2 → 0.1`, but validation loss rises from `0.4 → 0.9` after Epoch 2. What happened?
**Diagnosis:** **Overfitting**—the model memorized the training sentences instead of learning general patterns.
**Example Fix:**
- Keep `load_best_model_at_end=True` + `EarlyStoppingCallback(early_stopping_patience=1)` so it automatically reverts to Epoch 2's checkpoint.
- Increase `weight_decay` (`0.01 → 0.05`) or dropout, lower `num_train_epochs` to `2`, or add more training data.

---

### Scenario 2: Your dataset has 85% `joy` and only 2% `surprise`, and the model never predicts `surprise`. What would you change?
**Diagnosis:** Majority-class gradients dominate Cross-Entropy loss.
**Example Fix:**
1. Change `metric_for_best_model` from `"f1"` (weighted) to `"f1_macro"` so `surprise` counts equally.
2. Compute class weights (e.g., `surprise` gets weight `10.0`, `joy` gets `0.3`) and override `Trainer.compute_loss` to pass `weight=class_weights` into `nn.CrossEntropyLoss`.
3. Use stratified train/val splits and inspect a per-class confusion matrix.

---

### Scenario 3: You get `CUDA out of memory` during `trainer.train()`. How do you fix it without dropping data?
**Example Fix:**
If `train_batch_size=16` crashes on an 8 GB GPU:
- Set `per_device_train_batch_size=4` and `gradient_accumulation_steps=4` → keeps the **exact same effective batch size (`4 × 4 = 16`)** while using 4x less activation memory!
- Ensure `fp16=True`, lower `max_length` (e.g., `256 → 128`), or enable `gradient_checkpointing=True`.

---

### Scenario 4: Users paste 1,000-word emails, but DistilBERT's hard limit is 512 tokens. What happens and what would you change?
**Diagnosis:** Right now, everything after token 256 is cut off (`truncation=True`), so if the angry/sad part is at the end of the email, the model misses it.
**Example Fix:**
1. Raise `max_length` to `512` (or use head+tail truncation: first 128 + last 382 tokens).
2. **Sliding-window chunking:** Split the 1,000-word email into overlapping 512-token chunks and average their softmax probabilities.
3. **Model upgrade:** Switch to **Longformer** (4,096 tokens) or **ModernBERT** (8,192 tokens).

---

### Scenario 5: Your Gradio Space on free CPU takes 3 seconds per click. How do you speed it up?
**Example Fix:**
1. Export the fine-tuned model to **ONNX** via Hugging Face `optimum` (`ORTModelForSequenceClassification`) and apply **dynamic INT8 quantization** → typically 2–4x faster on CPU with <0.5% accuracy change.
2. Keep the model cached in memory (already done via `get_classifier()` in `app.py`).
3. Enable `demo.queue()` for concurrent user batching.

---

### Scenario 6: A user submits `"   "` or `MODEL_ID` is misspelled in Space settings. How does your app behave?
**Answer:**
- `"   "` is caught by `classify_text()` and `TextClassifier.predict()`, showing a clean `gr.Error("Please enter some text before submitting.")`.
- A misspelled `MODEL_ID` is caught by `get_classifier()`, logged on the server, and surfaced as a clean `gr.Error` in the UI instead of crashing the Gradio server.
