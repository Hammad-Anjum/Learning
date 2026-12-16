# BPE: a tokenizer from scratch, then GPT with BPE

The next step after [micrograd](../micrograd/README.md) and [nanoGPT](../nanoGPT/README.md): replace the character-level tokenizer with byte pair encoding (BPE), then combine it with a configurable GPT model.

The progression is scalar backpropagation → character-level language modelling → learned byte-pair tokens → a larger GPT trained on those tokens.

## Read and run in this order

| Notebook | What it builds |
|---|---|
| [BPE_Tokenizer.ipynb](BPE_Tokenizer.ipynb) | Builds the tokenizer, plugs it into the earlier small GPT, and compares character and BPE models |
| [Customisable_GPT_with_BPE.ipynb](Customisable_GPT_with_BPE.ipynb) | Combines BPE with a GPT whose vocabulary, embedding dimension, context length, depth, and head count are constructor arguments; adds tokenizer saving and loading |

Requirements: Python, PyTorch, and a Jupyter environment. The tokenizer itself uses only the Python standard library. Both notebooks select CUDA when available and otherwise use the CPU.

Both notebooks open `input.txt` relative to their working directory. To use the Tiny Shakespeare corpus already in this repository, run this from the repository root:

```bash
cp nanoGPT/input.txt BPE/input.txt
```

Open each notebook with `BPE/` as its working directory and run the cells top to bottom in a fresh kernel. The first notebook trains three models; the second trains one larger model. Each training run uses 10,000 steps, so running every cell includes substantial training, especially on a CPU.

## 1. Building the BPE tokenizer

The earlier nanoGPT maps each unique character to an integer. Here, `BPETokenizer` starts with all **256 byte values**, then learns tokens for frequent adjacent pairs. A token can represent part of a word, a whole word, whitespace, or a longer sequence of bytes.

| Method | What it does |
|---|---|
| `find_freq_pair` | Counts adjacent token pairs with `Counter`; training chooses the most frequent pair |
| `replace_pair` | Scans left to right with a `deque`, replacing non-overlapping occurrences with a new ID |
| `train` | Starts from UTF-8 bytes and repeatedly merges pairs, assigning IDs from 256 upward until the requested vocabulary size is reached or no pairs remain |
| `encode` | Converts new text to UTF-8 bytes, then applies available learned merges in priority order, using the smallest merge ID first |
| `decode` | Joins the bytes stored for each token and decodes the result as UTF-8, replacing invalid sequences |

For example, learning `t + h → 256`, then `256 + e → 257`, lets the tokenizer represent `the` with one token. Each vocabulary entry stores the full byte sequence, so decoding can look it up directly.

The notebook follows the BPE explanation linked in its cells: [Sebastian Raschka's BPE from scratch](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html).

### Experiments in the first notebook

The notebook first trains the original character model, walks through byte encoding with `hello there`, defines `BPETokenizer`, then trains two BPE models. The early `encode("hello there\n")` example runs before tokenizer training, so it returns plain byte IDs.

For BPE training, the raw corpus is split into **85% training text and 15% validation text**. Merges are learned only from the training section, with a target vocabulary size of **512**: 256 base bytes plus up to 256 learned tokens. Both sections are then encoded using the same tokenizer.

| Setting | Character baseline | BPE | BPE with more context |
|---|---|---|---|
| Vocabulary | Unique corpus characters | 512 | 512 |
| Context length | 8 characters | 8 BPE tokens | 64 BPE tokens |
| Batch size | 32 | 32 | 64 |
| Embedding dimension | 32 | 32 | 32 |
| Transformer blocks | 3 | 3 | 3 |
| Attention heads | 4 | 4 | 4 |
| Training steps | 10,000 | 10,000 | 10,000 |
| Optimizer | AdamW, lr 1e-3 | AdamW, lr 1e-3 | AdamW, lr 1e-3 |

### Saved evaluation results

The evaluation cell uses the first **10,000 characters of the held-out text**, evaluated in non-overlapping chunks of each model's context length.

| Model | Loss per token | Bits per byte |
|---|---|---|
| Character | 1.8666 | 2.6929 |
| BPE | 3.3058 | 2.4240 |
| BPE with higher block and batch sizes | 2.9699 | 2.1777 |

These are outputs saved in the notebook, not results from a new run. Loss per token is not directly comparable across tokenizers because each token represents a different amount of text. The notebook also reports **bits per byte**, calculated as total negative log-likelihood divided by the number of predicted UTF-8 bytes and `ln(2)`. Lower is better; on this evaluation, both BPE models improve on the character baseline.

The larger-context experiment changes both context length and batch size, so it does not isolate the effect of either setting alone.

## 2. Combining BPE with a configurable GPT

The second notebook keeps the same tokenizer algorithm and makes the GPT configuration explicit instead of relying on the first notebook's global model settings.

```text
training text → learn BPE merges → tokenizer.json
text → BPE token IDs → token embeddings + position embeddings
     → transformer blocks → logits over the next BPE token
     → sample token IDs → decode bytes → generated text
```

Each transformer block uses causal multi-head self-attention and a ReLU feed-forward network with a 4× expansion. Both have pre-LayerNorm and residual connections. Generation crops the input to the model's context length, takes the last position's logits, applies softmax, and samples the next token.

### Configuration used in the notebook

| Setting | Value |
|---|---|
| Vocabulary size | 512 |
| Context length (`block_size`) | 64 BPE tokens |
| Embedding dimension | 512 |
| Transformer blocks | 8 |
| Attention heads | 8, each of size 64 |
| Batch size | 32 |
| Optimizer | AdamW, lr 1e-3 |
| Training steps | 10,000 |
| Parameters | **25,764,352 (25.76M)** |

Choose an embedding dimension divisible by the number of heads. The settings above are the values passed when the notebook creates the model; they differ from the `GPT` constructor defaults.

The tokenizer again learns merges from the first 85% of the corpus. Its new `save` and `load` methods store the vocabulary bytes and merge rules in **`tokenizer.json`**. Running all cells trains and saves the tokenizer before the loading cell, so a full rerun rebuilds that file. Model weights are not saved by the notebook.

### Saved training and generation results

The saved run used CUDA and ended with a **final training-batch loss of 0.4163** after 10,000 steps. Validation token IDs are prepared, but this notebook does not calculate validation loss, so that training loss alone does not establish how well the larger model generalizes.

Generation examples sample 1,000 new BPE tokens, first from `ROMEO:\n`, then from a single zero token. The prompted sample begins:

```text
ROMEO:
What is her mother?

Nurse:
Marry, bachelor,
Her mother is the matter:--Nurse, fees,
```

The output has Shakespeare-style dialogue and more recognizable phrases, but still mixes characters, invents words, and loses coherence. Token ID 0 represents the NUL byte, so the zero-seeded example starts with a NUL character; it is not a special start-of-text token.

The implementation currently uses learned position embeddings, LayerNorm, standard causal self-attention, and no dropout or final LayerNorm.
