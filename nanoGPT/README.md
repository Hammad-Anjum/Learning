# nanoGPT: a character-level transformer from scratch

A small GPT-style language model trained on Tiny Shakespeare (`input.txt`, about 1.1M characters), written in PyTorch while working through Andrej Karpathy's *"Let's build GPT: from scratch, in code, spelled out"* lecture.

It reads 8 characters of Shakespeare and predicts the next one, then generates new text one character at a time.

## Run it

```bash
source ../.venv/bin/activate     # PyTorch 2.15, Python 3.15
python nanoGPT.py
```

The script trains for 5,000 steps on the CPU, printing the training loss every step, then generates 1,000 characters.

> Note: the data path is hard-coded to `/Users/**/**/input.txt`. Change line 16 if you move the folder.

## How it works

```
characters ──► token embedding (65×32) + position embedding (8×32)
           ──► Block × 3
           ──► lm_head (32 → 65) ──► logits over the next character

Block:   x = x + MultiHeadAttention(LayerNorm(x))     # tokens talk to each other
         x = x + FeedForward(LayerNorm(x))            # each token thinks on its own
```

| Piece | What it does |
|---|---|
| **Tokenizer** | Character level: each of the 65 unique characters gets an integer (`stoi` / `itos`) |
| **Data** | 85% train / 15% val. Each batch is 32 random 8-character windows `x`, with targets `y` shifted by one position |
| **Head** | One causal self-attention head: `softmax(q·kᵀ / √head_size)` with future positions masked to `-inf`, then a weighted sum of `v` |
| **MHA** | 4 heads of size 8 run in parallel. The outputs are concatenated back to 32 and mixed by a learned `proj` layer |
| **FF** | Per-token MLP: 32 → 128 → ReLU → 32 |
| **Block** | Pre-LayerNorm and residual connections around attention and the feed-forward |
| **Generation** | Crop the context to the last 8 tokens, take the last position's logits, softmax, sample, append, repeat |

### Hyperparameters

| | |
|---|---|
| Context length (`block`) | 8 |
| Embedding size (`embed`) | 32 |
| Heads × head size | 4 × 8 |
| Layers | 3 |
| Batch size | 32 |
| Optimizer | AdamW, lr 1e-3 |
| Steps | 5,000 |
| Device | CPU |

## Parameter count (by hand)

| Part | Formula | Parameters |
|---|---|---|
| Token embedding | 65 × 32 | 2,080 |
| Position embedding | 8 × 32 | 256 |
| **Per block** | | **12,608** |
| └ Q, K, V (4 heads, no bias) | 4 × 3 × (32 × 8) | 3,072 |
| └ Attention `proj` | 32 × 32 + 32 | 1,056 |
| └ FF up | 32 × 128 + 128 | 4,224 |
| └ FF down | 128 × 32 + 32 | 4,128 |
| └ 2 × LayerNorm (weight + bias) | 2 × (32 + 32) | 128 |
| 3 blocks | 3 × 12,608 | 37,824 |
| `lm_head` | 32 × 65 + 65 | 2,145 |
| **Total** | | **42,305** |

This matches `sum(p.numel() for p in model.parameters())` exactly.

## Results (measured 2026-12-14, M5 Pro CPU)

| Model | Train loss | Val loss |
|---|---|---|
| Random guessing over 65 characters, −ln(1/65) | 4.17 | 4.17 |
| Bigram (lecture reference) | about 2.5 | about 2.5 |
| **This model, 5,000 steps** | **1.98** | **2.08** |

Training took about 20 seconds. Val loss was measured separately, with 200 batches per split. The script itself only prints the training loss.

A sample after training (300 characters):

```
thy for this whon? I would neares you. I tose, grecour with for beere hath home beinlisse. I him; that's your wake exacces is didowarn:
Thit styou well you for 't I behath you to hinks up the che. Somen, pranithirs.

HATER:
Intlearfed?
```

It has learned the shape of Shakespeare (speaker names in capitals, line breaks, short words, punctuation), but not real words yet. With only 8 characters of context, it can't see further back than about one word.

## Differences from the lecture's final model

This is the version from just after LayerNorm is added, before the final scale-up:

| | This code | Lecture final |
|---|---|---|
| Size | embed 32, 3 layers, 4 heads, block 8 | embed 384, 6 layers, 6 heads, block 256 |
| Final LayerNorm before `lm_head` | no | yes (`ln_f`) |
| Dropout | no | 0.2 |
| Validation loss during training | no (`eval_inter` and `eval_i` are unused) | `estimate_loss()` every 500 steps |
| Device | CPU | GPU (`cuda`, or `mps` on a Mac) |
| Val loss | 2.08 | 1.48 (on an A100) |
