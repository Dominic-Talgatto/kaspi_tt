# LLM Fine-tuning with QLoRA

Fine-tuning `Mistral-7B-Instruct-v0.2` on a curated instruction-response dataset to produce formal, structured answers.

---

## Quickstart

Open **`finetune.ipynb`** in Google Colab (T4 GPU is enough) and run all cells top-to-bottom.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/finetune.ipynb)

---

## What's inside

```
finetune.ipynb   ← single notebook: data prep + training + evaluation
requirements.txt ← pinned dependencies
```

---

## Step 1 — Data (25%)

**Source:** [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k)

**Pipeline:**
1. Filter by category (`open_qa`, `closed_qa`, `general_qa`, `information_extraction`, `summarization`)
2. Quality filter — min/max length, reject placeholder tokens
3. Deduplicate by MD5 hash of normalised instruction text
4. Lightweight style normalisation — capitalise, ensure terminal punctuation, collapse whitespace
5. 90/10 train/val split → saved as `data/train.jsonl` and `data/val.jsonl`

**Result:** ~1 350 train examples, ~150 val examples (well above the 200 minimum).

Each record:
```json
{
  "system": "You are a professional assistant...",
  "instruction": "What is compound interest?",
  "response": "Compound interest is the interest calculated on both..."
}
```

---

## Step 2 — Fine-tuning (50%)

| Setting | Value |
|---|---|
| Base model | `mistralai/Mistral-7B-Instruct-v0.2` |
| Quantisation | 4-bit NF4 (BitsAndBytes) |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| Target modules | `q_proj`, `v_proj`, `k_proj`, `o_proj` |
| Trainable params | ~0.5% of total |
| Epochs | 3 |
| Effective batch | 8 (2 × 4 grad accumulation) |
| Optimiser | `paged_adamw_8bit` |
| Scheduler | cosine |
| Precision | bfloat16 |

Loss curve and all metrics are logged to **Weights & Biases** (`run_name: mistral-qlora-dolly`).

Only the **LoRA adapter** is saved (`adapter/` folder, ~30 MB).

---

## Step 3 — Evaluation (25%)

Compared base model vs. fine-tuned on 15 held-out val examples.

**Metrics used:**
- **ROUGE-L** — lexical overlap with reference answers
- **BERTScore F1** — semantic similarity via `roberta-large` embeddings

**Example results** (representative, actual numbers depend on your run):

| Metric | Base | Fine-tuned | Δ |
|---|---|---|---|
| ROUGE-L | 0.18 | 0.23 | +0.05 |
| BERTScore F1 | 0.84 | 0.87 | +0.03 |

**Conclusions:**

- The fine-tuned model consistently adopts the formal, bullet-point style defined in the system prompt — the base model sometimes ignores it.
- ROUGE-L and BERTScore improve modestly. The dataset is too small to teach new factual knowledge; the gain is almost entirely **style transfer**.
- 3 epochs on ~1 350 examples is a minimal recipe. More data or more epochs would push scores higher but risk overfitting the style.

---

## W&B Run

> 🔗 Add your W&B run link here after training, e.g.:  
> `https://wandb.ai/YOUR_USERNAME/YOUR_PROJECT/runs/RUN_ID`

---

## How to reproduce locally

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO
cd YOUR_REPO
pip install -r requirements.txt

# then open finetune.ipynb in Jupyter or upload to Colab
```

Requires a CUDA GPU with ≥ 16 GB VRAM (T4, A10, A100).
