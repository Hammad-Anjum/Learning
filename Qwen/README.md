# Qwen: from GPT to Qwen, then training on Common Corpus

The next step after [micrograd](../micrograd/README.md), [nanoGPT](../nanoGPT/README.md), and [BPE](../BPE/README.md): replace the GPT building blocks with Qwen-style components (RoPE, RMSNorm, QK-Norm, grouped-query attention, and SwiGLU), compare both models on Tiny Shakespeare, then build a text-cleaning pipeline, run a small-model learning-rate sweep, and train a larger Qwen model on Common Corpus.

The progression is scalar backpropagation → character-level language modelling → learned byte-pair tokens → GPT with RoPE → Qwen-style architecture → cleaned Common Corpus training.

## Read and run in this order

| Notebook | What it builds |
|---|---|
| [from_GPT_to_Qwen.ipynb](from_GPT_to_Qwen.ipynb) | Replaces learned position embeddings with RoPE in the earlier BPE GPT, then implements a Qwen-style model and compares both on Tiny Shakespeare |
| [Training_Qwen.ipynb](../Training_Qwen.ipynb) | Builds an English text-cleaning and deduplication pipeline over `PleIAs/common_corpus`, runs a 4.98M-parameter learning-rate sweep, and trains a 381.77M-parameter `Qwen` model for 15,000 steps |

Requirements: Python, PyTorch, `pandas`, and a Jupyter environment. The second notebook also uses `datasets`, `huggingface-hub`, and `matplotlib` (its setup cell installs additional text-processing libraries such as `spacy`, `presidio`, `ftfy`, `datasketch`, `fasttext-numpy2-wheel`, and `pdfplumber`, plus `numba` before the main training loop, though only standard-library cleaning and `datasets` are used in the cleaning cells). Both notebooks select CUDA when available and otherwise fall back to the CPU.

The first notebook opens `input.txt` relative to its working directory. To use the Tiny Shakespeare corpus already in this repository, run this from the repository root:

```bash
cp nanoGPT/input.txt Qwen/input.txt
```

Open each notebook in a fresh kernel and run the cells top to bottom. Both notebooks train large models (25M–382M parameters), so a GPU is strongly recommended. `Training_Qwen.ipynb` was run on Google Colab and uses `/content/...` paths, `google.colab.drive` (for LR-sweep checkpoints), and `google.colab.files.download` (for periodic training checkpoints); adapt or skip those Colab-specific paths if running locally.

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

## 2. Cleaning Common Corpus and training Qwen (`Training_Qwen.ipynb`)

The second notebook moves off Tiny Shakespeare to a subset of **`PleIAs/common_corpus`** (`train` split), cleans and deduplicates the English documents, validates training settings on a small 4.98M-parameter model, and then trains a 381.77M-parameter `Qwen` model.

### Text-cleaning pipeline and tokenization

| Stage | What it does | Saved count |
|---|---|---|
| Load dataset | Loads `PleIAs/common_corpus` (`train` split) | 69,907 documents |
| Language filter | Keeps rows where `language == "English"` | 18,485 documents |
| `clean_text` | Applies Unicode NFC normalization, standardizes line endings to `\n`, strips control characters (keeping tabs and newlines), removes trailing line whitespace while preserving leading indentation, collapses 3+ blank lines to `\n\n`, and drops empty documents | 18,485 documents (0 empty removed) |
| Exact deduplication | Computes a SHA-256 digest per document (`keep_first_copy`) and keeps the first occurrence | **18,447 documents** (38 duplicates removed) |

The cleaned English subset is saved to **`qwen-baseline/english-cleaned.jsonl`**, then split **98% train (18,078 documents) / 2% validation (369 documents)** with `seed=42`. `take_text` slices up to **10,000,000 training characters** and **500,000 validation characters**. A fresh `BPETokenizer` with vocabulary size **2,048** is trained on the training slice and saved to `baseline-tokenizer.json`, producing:

- **3,558,152** training tokens (saved to `/content/train_ids.pt`)
- **189,853** validation tokens (saved to `/content/val_ids.pt`)

### Model updates

Compared to `from_GPT_to_Qwen.ipynb`, `Training_Qwen.ipynb` updates `Qwen` with:
- A larger RoPE frequency base (`base=100000`, up from `1000`).
- Dropout for regularization: `0.15` on attention weights in `Head`, plus `0.1` (`attn_drop` and `ff_drop`) around the residual blocks in `Block`.

### Small-model learning-rate sweep

Before training the full model, the notebook runs a controlled LR sweep on a **4.98M-parameter** `Qwen` (`embedding_dimension=256`, `transformer_blocks=4`, `block_size=256`, `num_heads=8`, `shared=2`) using identical initialization (`seed=42`) and identical training windows (`batch_size=16`, `2,000` steps). Each trial uses a 50-step linear warmup, AdamW (`betas=(0.9, 0.95)`, weight decay `0.1` on 2D+ parameters and `0.0` on 1D norm scales), gradient clipping (`max_norm=1.0`), and checkpoints to Google Drive every 50 steps.

| Learning rate | Best val loss | Best step | Final train loss | Final val loss |
|---|---|---|---|---|
| `1e-3` | **4.6036** | 1,900 | 4.1296 | 4.6174 |
| `3e-4` | 4.8261 | 2,000 | 4.5147 | 4.8261 |
| `1e-4` | 5.2436 | 2,000 | 5.0978 | 5.2436 |

### Full-scale Qwen configuration and saved results

The main run scales `Qwen` up to 381.77M parameters and trains for **15,000 steps**, estimating train and validation loss every 500 steps (`estimate_losses` over 10 batches with dropout disabled) and saving checkpoints every 3,000 steps (`/content/qwen3000.pt` through `/content/qwen15000.pt`, plus `/content/qwen.pt`).

| Setting | Small LR-sweep model | Full Qwen model |
|---|---|---|
| Vocabulary size | 2,048 | 2,048 |
| Context length (`block_size`) | 256 BPE tokens | 256 BPE tokens |
| Embedding dimension | 256 | 1,024 |
| Transformer blocks | 4 | 24 |
| Attention heads | 8 query heads (head dim 32), `shared=2` (4 KV heads) | 16 query heads (head dim 64), `shared=2` (8 KV heads) |
| Dropout | 0.15 attention; 0.1 residual blocks | 0.15 attention; 0.1 residual blocks |
| Batch size | 16 | 8 |
| Optimizer & schedule | AdamW (`betas=(0.9, 0.95)`, decoupled WD `0.1`, 50-step warmup, grad clip `1.0`), lr ∈ `{1e-4, 3e-4, 1e-3}` | AdamW, constant lr `1e-2` |
| Training steps | 2,000 | 15,000 |
| Parameters | **4.98M** | **381,768,704 (381.77M)** |

In the saved CUDA run, estimated loss dropped from **9.1874 train / 9.3674 val** at step 500 to **4.2715 train / 4.6902 val** at step 15,000, with the loss curve plotted in the final cell.

Evaluated with `evaluate_model` at the full context length (**256 tokens**, 50 batches of size 8, seeds `123` / `456`):

| Model | Parameters (M) | Context | Train loss | Val loss | Val perplexity | Val accuracy (%) | Val − train loss |
|---|---|---|---|---|---|---|---|
| Qwen | 381.7687 | 256 | 4.2254 | 4.7151 | 111.6207 | 13.7354 | 0.4897 |

With 3.56M training tokens instead of a tiny slice, training and validation loss stay close together (`0.4897` gap, validation perplexity `111.62`) rather than memorizing the training set. Notably, the 4.98M-parameter model in the LR sweep reached a slightly lower validation loss (`4.6036` at `lr=1e-3` with warmup, weight decay, and gradient clipping) in 2,000 steps than the 381.77M-parameter model reached in 15,000 steps using a constant `1e-2` learning rate without those stabilizers.

Generation samples (100 new BPE tokens prompted with `"A bit of history : "` and unprompted from token ID 0) produce recognizable English words and punctuation, though sentences remain fragmented and reflect the mixed historical/OCR text in the corpus.
