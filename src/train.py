"""
src/train.py

Core training loop for skip-gram with negative sampling.

Optimization: plain SGD.
    SGD is sufficient here because:
    - the vocabulary is small and the corpus fits in memory,
    - each update already sees a fresh random negative sample, which provides
      implicit stochasticity even within one epoch, and
    - the goal is educational clarity, not state-of-the-art convergence speed.
    Adaptive methods (Adam, Adagrad) would converge faster on larger corpora
    but would obscure the update rule that we want to be able to explain.
"""

import numpy as np

from src.model import SkipGramModel
from src.sampling import generate_skipgram_pairs, sample_negatives


def train(
    encoded: list[int],
    noise_dist: np.ndarray,
    vocab_size: int,
    embed_dim: int = 50,
    n_epochs: int = 5,
    learning_rate: float = 0.025,
    max_window: int = 5,
    n_negatives: int = 5,
    rng: np.random.Generator | None = None,
) -> SkipGramModel:
    """Train a skip-gram model with negative sampling using SGD.

    For each epoch:
        1. Generate all positive (center, context) pairs.
        2. Shuffle them so the model does not overfit to corpus order.
        3. For each pair, sample negatives, run the forward pass, and apply
           gradient updates to the relevant rows of W_in and W_out.

    Only the embedding rows touched by a given example are updated, which is
    both correct (sparse gradient) and efficient for large vocabularies.

    Args:
        encoded:       Integer-encoded corpus from preprocess.py.
        noise_dist:    Smoothed unigram distribution for negative sampling.
        vocab_size:    Number of words in the vocabulary.
        embed_dim:     Dimensionality of the embedding vectors.
        n_epochs:      Number of full passes over the training pairs.
        learning_rate: SGD step size. A mild linear decay is applied per epoch.
        max_window:    Maximum context window half-width.
        n_negatives:   Number of negative samples per positive pair.
        rng:           NumPy random generator for reproducibility.

    Returns:
        Trained SkipGramModel with learned W_in and W_out matrices.
    """
    if rng is None:
        rng = np.random.default_rng()

    model = SkipGramModel(vocab_size, embed_dim, rng=rng)

    for epoch in range(1, n_epochs + 1):
        # Mild linear learning-rate decay: lr_t = lr * (1 - epoch/n_epochs*0.9)
        # Keeps updates meaningful throughout training without a scheduler class.
        lr = learning_rate * (1.0 - 0.9 * (epoch - 1) / n_epochs)

        # Fresh positive pairs each epoch (window size is randomly sampled).
        pairs = generate_skipgram_pairs(encoded, max_window=max_window, rng=rng)
        rng.shuffle(pairs)  # type: ignore[arg-type]

        total_loss = 0.0

        for center_id, context_id in pairs:
            neg_ids = sample_negatives(
                center_id, context_id, noise_dist, n_negatives, rng
            )

            loss, grads = model.forward(center_id, context_id, neg_ids)
            total_loss += loss

            # ---- SGD update: θ ← θ − lr · ∂L/∂θ ----------------------
            # Only the rows involved in this example are modified.
            model.W_in[center_id]  -= lr * grads["v_c"]
            model.W_out[context_id] -= lr * grads["u_pos"]
            model.W_out[neg_ids]    -= lr * grads["U_neg"]

        avg_loss = total_loss / len(pairs)
        print(f"Epoch {epoch}/{n_epochs}  |  pairs: {len(pairs):,}  |  avg loss: {avg_loss:.4f}  |  lr: {lr:.5f}")

    return model
