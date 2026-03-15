# word2vec from scratch — skip-gram with negative sampling

A minimal implementation of the word2vec training loop in pure NumPy.
No PyTorch, TensorFlow, or autograd — every forward pass, loss computation,
and gradient update is written explicitly.

---

## Task

Implement the core training loop of word2vec so that the math, gradients, and
parameter updates are fully visible and explainable. The goal is correctness
and readability over performance.

---

## Implementation choice: skip-gram with negative sampling

**Skip-gram** predicts context words given a center word. Compared to CBOW
(which averages context vectors to predict the center), skip-gram produces
better representations for infrequent words and is easier to reason about one
training example at a time — both useful properties for an educational
implementation.

**Negative sampling** replaces the expensive softmax over the full vocabulary
with a binary classification problem: distinguish one real context word from
`k` noise words drawn from a smoothed unigram distribution. This makes each
update O(k) instead of O(vocab\_size) and keeps the gradient derivation short
enough to fit on a whiteboard.

---

## Project structure

```
data/
  dataset.py       — load raw text or fall back to built-in sample corpus
src/
  preprocess.py    — tokenise, build vocab, encode corpus, compute noise dist
  sampling.py      — generate (center, context) pairs; sample negatives
  model.py         — embedding matrices, forward pass, manual gradients
  train.py         — SGD training loop
  evaluate.py      — cosine similarity, nearest-neighbour lookup
main.py            — entry point; wires the pipeline together
```

---

## Preprocessing

1. **Tokenise** — lowercase, strip punctuation, split on whitespace.
2. **Filter** — drop tokens that appear fewer than `min_count` times (default 2).
3. **Build vocab** — assign integer ids sorted by descending frequency.
4. **Encode** — map the corpus to a flat list of integer ids.
5. **Subsample** — randomly discard frequent tokens using Mikolov's formula
   `P(keep) = sqrt(t / f(w))`, where `t = 1e-3` and `f(w)` is relative
   frequency. This reduces noise from very common words like "the".
6. **Noise distribution** — raise each word's frequency to the power 0.75
   and normalise. This flattens the distribution so rare words get a fair
   share of negative samples.

---

## Model

Two embedding matrices are maintained:

| Matrix | Shape | Role |
|--------|-------|------|
| `W_in` | `(vocab_size, embed_dim)` | center word representations |
| `W_out` | `(vocab_size, embed_dim)` | context word representations |

**Why two matrices?** Every word plays two distinct roles during training: sometimes
it is the center word being predicted *from*, and sometimes it is a context word being
predicted *against*. Using a single shared matrix would mean computing `u_w · u_w`
when a word appears as both center and context, which creates a gradient pressure to
inflate the norm of frequent words rather than learn their meaning. Keeping `W_in` and
`W_out` separate avoids this and lets each matrix specialise. After training, `W_in` is
used as the final representation; `W_out` is discarded.

---

## Loss and gradients

**Where the loss comes from.** The full skip-gram objective is a softmax over the
entire vocabulary:

```
P(p | c) = exp(u_p · v_c) / Σ_w exp(u_w · v_c)
```

The denominator requires summing over every word on every update — O(vocab\_size),
which is too slow. Negative sampling replaces this with a much simpler question: can
the model tell a real context word apart from random noise words? For a positive pair
`(c, p)` and noise words `n₁…nₖ` drawn from the unigram distribution, we model:

```
P(real | c, p) = σ(u_p · v_c)
P(noise | c, nᵢ) = 1 − σ(uₙᵢ · v_c)
```

Taking the negative log-likelihood of seeing the positive *and* rejecting all
negatives gives the SGNS loss:

```
L = -log σ(u_p · v_c) − Σᵢ log(1 − σ(uₙᵢ · v_c))
```

This is binary cross-entropy for a real-vs-noise classifier. Each update now costs
O(k) instead of O(vocab\_size).

Gradients are derived analytically:

```
∂L/∂v_c    = (σ_pos − 1) · u_p  +  Σᵢ σ_neg_i · uₙᵢ
∂L/∂u_p    = (σ_pos − 1) · v_c
∂L/∂uₙᵢ   = σ_neg_i · v_c
```

The error terms `(σ_pos − 1)` and `σ_neg_i` shrink as the model improves,
so updates become smaller naturally without any explicit schedule other than
a mild linear decay on the learning rate.

---

## Gradient check

Before trusting the analytic gradients, I verified them numerically using finite differences:

```bash
python scripts/check_gradients.py
```

For each parameter the script computes `(L(θ+ε) − L(θ−ε)) / 2ε` and compares it to
the analytic value. Relative error should be below `1e-4`. This caught a sign mistake
in the negative gradient during development.

---

## What is implemented manually

- Sigmoid function with numerical clipping
- SGNS loss computation
- All partial derivatives (no autograd)
- SGD parameter updates directly on NumPy arrays
- Sparse row-level updates (only the rows touched by a given example change)
- Smoothed unigram noise distribution
- Cosine similarity and nearest-neighbour search

---

## How to run

**Requirements:** Python 3.10+, NumPy. No other dependencies.

```bash
# install numpy if needed
pip install numpy

# train on the built-in sample corpus
python main.py

# train on a custom plain-text file
python main.py --text path/to/corpus.txt

# common hyperparameter overrides
python main.py --epochs 30 --embed-dim 100 --lr 0.01 --window 5 --negatives 10
```

All flags and their defaults:

| Flag | Default | Description |
|------|---------|-------------|
| `--text` | None | Path to a `.txt` corpus file |
| `--embed-dim` | 50 | Embedding dimensionality |
| `--epochs` | 15 | Training epochs |
| `--lr` | 0.025 | Initial learning rate |
| `--window` | 3 | Max context window half-width |
| `--negatives` | 5 | Negative samples per positive pair |
| `--min-count` | 2 | Minimum token frequency |
| `--seed` | 42 | Random seed |

---

## Evaluation

After training, `evaluate()` prints the top-5 nearest neighbours for a small
set of probe words using cosine similarity over `W_in`:

```
--- Nearest neighbours ---
  dog          →  fox (0.821),  animal (0.764),  loyal (0.701),  ...
  fox          →  dog (0.821),  clever (0.789),  quick (0.743),  ...
```

This is purely qualitative. On the small built-in corpus, expect rough
topical clusters (animals together, descriptive words together) but not
the clean analogical geometry that larger corpora produce.

---

## Limitations

- **Corpus size** — the built-in corpus is tiny (~200 tokens after filtering).
  Embeddings will be noisy; meaningful geometry requires at least tens of
  thousands of tokens.
- **No batching** — the loop processes one example at a time. This is clear
  but slow for large corpora.
- **SGD only** — adaptive optimisers (Adam, Adagrad) converge faster,
  especially with sparse updates on skewed vocabularies.
- **Single context per pair** — the model updates from one positive word at
  a time rather than the full window in one shot.
- **No evaluation benchmark** — there is no analogy task (king − man + woman)
  or similarity dataset (WordSim-353) scoring; evaluation is visual only.

## Possible extensions

- Swap in a larger corpus (Wikipedia dump, text8) and observe how embedding
  quality improves.
- Implement mini-batch updates and vectorise the inner loop over a batch of
  pairs to speed up training.
- Add an Adagrad or Adam optimiser and compare convergence curves.
- Evaluate on a standard word similarity benchmark.
- Implement CBOW as an alternative architecture and compare representations.
- Save and load embeddings to disk for downstream tasks.
