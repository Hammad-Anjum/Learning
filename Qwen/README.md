# Qwen: from GPT to Qwen, then training on Common Corpus

The next step after [micrograd](../micrograd/README.md), [nanoGPT](../nanoGPT/README.md), and [BPE](../BPE/README.md): replace the GPT building blocks with Qwen-style components (RoPE, RMSNorm, QK-Norm, grouped-query attention, and SwiGLU), compare both models on Tiny Shakespeare, then build a text-cleaning pipeline and train a larger Qwen model on Common Corpus.

The progression is scalar backpropagation → character-level language modelling → learned byte-pair tokens → GPT with RoPE → Qwen-style architecture → cleaned Common Corpus training.

## Read and run in this order

| Notebook | What it builds |
|---|---|
| [from_GPT_to_Qwen.ipynb](from_GPT_to_Qwen.ipynb) | Replaces learned position embeddings with RoPE in the earlier BPE GPT, then implements a Qwen-style model and compares both on Tiny Shakespeare |
| [Training_Qwen.ipynb](Training_Qwen.ipynb) | Builds an English text-cleaning and deduplication pipeline over `PleIAs/common_corpus`, adds dropout and a larger RoPE base to `Qwen`, and trains a 381.77M-parameter model |

Requirements: Python, PyTorch, `pandas`, and a Jupyter environment. The second notebook also uses `datasets`, `huggingface-hub`, and `matplotlib` (its setup cell installs additional text-processing libraries such as `spacy`, `presidio`, `ftfy`, `datasketch`, `fasttext-numpy2-wheel`, and `pdfplumber`, though only standard-library cleaning and `datasets` are used in the cells below). Both notebooks select CUDA when available and otherwise fall back to the CPU.

The first notebook opens `input.txt` relative to its working directory. To use the Tiny Shakespeare corpus already in this repository, run this from the repository root:

```bash
cp nanoGPT/input.txt Qwen/input.txt
```

Open each notebook with `Qwen/` as its working directory and run the cells top to bottom in a fresh kernel. Both notebooks train large models (25M–382M parameters), so a GPU is strongly recommended. Cells 16–17 of `Training_Qwen.ipynb` use `google.colab.files.download` with `/content/...` checkpoint paths; skip or adapt those cells if running locally.

## 1. From GPT to Qwen (`from_GPT_to_Qwen.ipynb`)

The first notebook starts from the configurable BPE GPT in [BPE/Customisable_GPT_with_BPE.ipynb](../BPE/Customisable_GPT_with_BPE.ipynb), swaps learned position embeddings for **Rotary Position Embeddings (RoPE)**, and then rebuilds the model as `Qwen` by replacing each architectural component:

```text
token IDs → token embeddings (no learned position table)
          → Block × N
          → final RMSNorm → bias-free lm_head → logits over the next BPE token

Block:  x = x + GQA(RMSNorm(x))      # QK-Norm + RoPE inside each head; shared K/V pairs
        x = x + SwiGLU_FF(RMSNorm(x))
```

| Component | GPT baseline (this notebook) | Qwen |
|---|---|---|
| Position encoding | RoPE (`base=1000`) applied to Q and K | RoPE (`base=1000`) applied to Q and K |
| Normalization | Pre-LayerNorm, no final norm | Pre-RMSNorm (`eps=1e-6`), QK-Norm (`RMSNorm` on Q and K), and final `RMSNorm` before `lm_head` |
| Attention | Multi-head self-attention (`MHA`) | Grouped-query attention (`GQA`): every `shared` (= 2) query heads share one K/V projection |
| Feed-forward | `Linear → ReLU → Linear` (4× expansion) | `SwiGLU` (`SiLU(W x) · V x`, 4× hidden dim) followed by a bias-free output projection |
| Linear biases | Present in `proj`, FF, and `lm_head` | Removed (`bias=False`) across Q/K/V, `proj`, FF, and `lm_head` |

The RMSNorm and SwiGLU implementations follow the references linked in the notebook cells: [Machine Learning Mastery on LayerNorm and RMSNorm](https://machinelearningmastery.com/layernorm-and-rms-norm-in-transformer-models/), [Saeed Mehrang's SwiGLU overview](https://saeedmehrang.github.io/blogs/language-modeling/llm-2025-overview/swiglu/), and [StatQuest](https://www.youtube.com/watch?v=2FaI2Fen1mQ).

### Experiments in the first notebook

Tiny Shakespeare is split **85% train / 15% validation**. `BPETokenizer` learns merges from the training split only with a vocabulary size of **512** and saves them to `tokenizer.json` (loading the saved file if it already exists). Both models train on the same encoded splits:

| Setting | GPT (with RoPE) | Qwen |
|---|---|---|
| Vocabulary size | 512 | 512 |
| Context length (`block_size`) | 64 BPE tokens | 128 BPE tokens |
| Embedding dimension | 512 | 1,024 |
| Transformer blocks | 8 | 16 |
| Attention heads | 8 (head dim 64) | 8 query heads (head dim 128), `shared=2` (4 KV heads) |
| Batch size | 32 | 64 |
| Optimizer | AdamW, lr 1e-3 | AdamW, lr 1e-3 |
| Training steps | 10,000 | 2,500 |
| Parameters | **25,731,584 (25.73M)** | **252,765,184 (252.77M)** |

In cell 14, `iterations` is initialized to 10,000, then overridden to `2500` in the Qwen training loop (cell 15).

### Saved training and evaluation results

The saved run used CUDA. Final training-batch loss was **0.4268** for GPT (after 10,000 steps) and **0.1673** for Qwen (after 2,500 steps).

Both models are compared with `evaluate_model` at the shorter supported context length (**64 tokens**), using 50 batches of size 8 with fixed random seeds (`123` for train, `456` for validation):

| Model | Parameters (M) | Context | Train loss | Val loss | Val perplexity | Val accuracy (%) | Val − train loss |
|---|---|---|---|---|---|---|---|
| GPT | 25.7316 | 64 | 0.3917 | 6.8572 | 950.7270 | 21.6250 | 6.4655 |
| Qwen | 252.7652 | 64 | 0.2795 | 6.1932 | 489.3953 | 23.1133 | 5.9137 |

These are outputs saved in the notebook, not results from a new run. Qwen achieves lower validation loss and perplexity than the GPT baseline, though both models heavily overfit the small Tiny Shakespeare dataset (very low training loss alongside high validation loss). Because parameter count, context length, batch size, and step count all differ, this experiment does not isolate the effect of the architectural changes alone.

Both models also generate 1,000 BPE tokens prompted with `ROMEO:\n` and unprompted from a single zero token (token ID 0 is the NUL byte, not a dedicated start-of-text token).

## 2. Cleaning Common Corpus and scaling up Qwen (`Training_Qwen.ipynb`)

The second notebook moves off Tiny Shakespeare to a subset of **`PleIAs/common_corpus`** (`train` split) and adds a basic text-cleaning pipeline before training a larger Qwen model.

### Text-cleaning pipeline

| Stage | What it does | Saved document count |
|---|---|---|
| Load dataset | Loads `PleIAs/common_corpus` (`train` split) | 69,907 |
| Language filter | Keeps rows where `language == "English"` | 18,485 |
| `clean_text` | Applies Unicode NFC normalization, standardizes line endings to `\n`, strips control characters (keeping tabs and newlines), removes trailing line whitespace while preserving leading indentation, collapses 3+ blank lines to `\n\n`, and drops empty documents | 18,485 (0 empty removed) |
| Exact deduplication | Computes a SHA-256 digest per document (`keep_first_copy`) and keeps the first occurrence | **18,447** (38 duplicates removed) |

The cleaned English subset is saved to **`qwen-baseline/english-cleaned.jsonl`**, then split **98% train (18,078 documents) / 2% validation (369 documents)** with `seed=42`. To keep the experiment manageable, `take_text` slices roughly **500,000 training characters** (500,048 loaded) and **100,000 validation characters** (100,008 loaded). A fresh `BPETokenizer` is trained on the training slice with a vocabulary size of **2,048** and saved to **`qwen-baseline/baseline-tokenizer.json`**.

### Model changes and configuration

Compared to the first notebook, `Training_Qwen.ipynb` updates `Qwen` with:
- A larger RoPE frequency base (`base=100000`, up from `1000`).
- Dropout for regularization: `0.15` on attention weights in `Head`, plus `0.1` (`attn_drop` and `ff_drop`) around the residual blocks in `Block`.

| Setting | Value |
|---|---|
| Vocabulary size | 2,048 |
| Context length (`block_size`) | 256 BPE tokens |
| Embedding dimension | 1,024 |
| Transformer blocks | 24 |
| Attention heads | 16 query heads (head dim 64), `shared=2` (8 KV heads) |
| Dropout | 0.15 attention weights; 0.1 residual block dropout |
| Batch size | 64 |
| Optimizer | AdamW, lr 1e-3 |
| Target training steps | 10,000 (saved run stopped at **8,646** updates) |
| Parameters | **381,768,704 (381.77M)** |

### Saved training and evaluation results

In the saved run, training progressed from a step-0 loss of **7.7847** down to a final training-batch loss of **0.1932** after **8,646** optimizer updates, at which point model and optimizer checkpoints were rescued (`/content/qwen-rescue.pt` and `/content/qwen-rescue-full.pt`) and the training loss curve was plotted.

Evaluated at the full context length (**256 tokens**, 50 batches of size 8):

| Model | Parameters (M) | Context | Train loss | Val loss | Val perplexity | Val accuracy (%) | Val − train loss |
|---|---|---|---|---|---|---|---|
| Qwen | 381.7687 | 256 | 0.1206 | 12.4056 | 244,175.9661 | 8.9355 | 12.2850 |

With 381.77M parameters trained on ~500k characters of heterogeneous Common Corpus text, the model heavily memorizes the training slice and does not generalize to held-out documents. Generation samples (1,000 BPE tokens prompted with `"A bit of history : "` and unprompted from token 0) reflect the noisy OCR and historical text present in the underlying corpus.
