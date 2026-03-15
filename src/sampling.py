"""
src/sampling.py

Generates training examples for skip-gram with negative sampling.

Two responsibilities:
    1. Positive pairs  — (center, context) word-id pairs from a sliding window.
    2. Negative samples — noise word ids drawn from the smoothed unigram distribution.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Positive pair generation
# ---------------------------------------------------------------------------

def generate_skipgram_pairs(
    encoded: list[int],
    max_window: int = 5,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, int]]:
    """Generate (center, context) id pairs from the encoded corpus.

    For each center word a window size is drawn uniformly from [1, max_window].
    This mirrors the original word2vec trick: smaller windows are sampled more
    often, so nearby words receive more training signal.

    Args:
        encoded:    Integer-encoded corpus (list of word ids).
        max_window: Maximum half-width of the context window.
        rng:        NumPy random generator; created fresh if None.

    Returns:
        List of (center_id, context_id) tuples.
    """
    if rng is None:
        rng = np.random.default_rng()

    pairs: list[tuple[int, int]] = []

    for center_pos, center_id in enumerate(encoded):
        # Draw a random window size for this center word.
        window = int(rng.integers(1, max_window + 1))

        left  = max(0, center_pos - window)
        right = min(len(encoded), center_pos + window + 1)

        for context_pos in range(left, right):
            if context_pos == center_pos:
                continue
            pairs.append((center_id, encoded[context_pos]))

    return pairs


# ---------------------------------------------------------------------------
# Negative sampling
# ---------------------------------------------------------------------------

def sample_negatives(
    center_id: int,
    context_id: int,
    noise_dist: np.ndarray,
    n_negatives: int = 5,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Draw negative sample ids from the smoothed unigram distribution.

    Negatives are resampled until neither the center nor the context word
    appears in the result — a simple guard against trivially bad gradients.

    Args:
        center_id:   Word id of the center word in the positive pair.
        context_id:  Word id of the context word in the positive pair.
        noise_dist:  Smoothed unigram probability array (from preprocess.py).
        n_negatives: Number of negative samples per positive pair.
        rng:         NumPy random generator; created fresh if None.

    Returns:
        List of n_negatives word ids drawn from noise_dist.
    """
    if rng is None:
        rng = np.random.default_rng()

    vocab_size = len(noise_dist)
    negatives: list[int] = []

    while len(negatives) < n_negatives:
        candidate = int(rng.choice(vocab_size, p=noise_dist))
        if candidate != center_id and candidate != context_id:
            negatives.append(candidate)

    return negatives


# ---------------------------------------------------------------------------
# Batch builder
# ---------------------------------------------------------------------------

def make_training_batch(
    pairs: list[tuple[int, int]],
    noise_dist: np.ndarray,
    n_negatives: int = 5,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, int, list[int]]]:
    """Combine positive pairs with their negative samples into training triples.

    Each element of the returned list is:
        (center_id, context_id, [neg_id_1, ..., neg_id_k])

    This is the direct input format consumed by the forward pass in model.py.

    Args:
        pairs:       Positive (center, context) pairs from generate_skipgram_pairs().
        noise_dist:  Smoothed unigram probability array.
        n_negatives: Number of negatives per positive pair.
        rng:         NumPy random generator; created fresh if None.

    Returns:
        List of (center_id, context_id, negatives) triples.
    """
    if rng is None:
        rng = np.random.default_rng()

    return [
        (center, context, sample_negatives(center, context, noise_dist, n_negatives, rng))
        for center, context in pairs
    ]
