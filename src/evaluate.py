"""
src/evaluate.py

Lightweight qualitative evaluation of learned word embeddings.

No benchmark datasets — just nearest-neighbour lookups via cosine similarity,
which is the standard sanity check for word2vec: semantically related words
should cluster together in embedding space.
"""

import numpy as np

from src.model import SkipGramModel


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors: (a · b) / (‖a‖ ‖b‖).

    Returns a value in [-1, 1]. A result near 1 means the vectors point
    in the same direction; near 0 means orthogonal; near -1 means opposite.

    Args:
        a, b: 1-D NumPy arrays of the same length.

    Returns:
        Scalar cosine similarity.
    """
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def nearest_neighbours(
    word: str,
    model: SkipGramModel,
    word_to_idx: dict[str, int],
    idx_to_word: dict[int, str],
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Return the top-k most similar words to *word* by cosine similarity.

    Uses the input embedding matrix W_in, which is the conventional choice —
    W_in holds the representations we actually care about after training.

    Args:
        word:        Query word.
        model:       Trained SkipGramModel.
        word_to_idx: Vocabulary mapping from preprocess.py.
        idx_to_word: Reverse mapping from preprocess.py.
        top_k:       Number of neighbours to return.

    Returns:
        List of (neighbour_word, cosine_similarity) tuples, sorted descending.
        Returns an empty list if the word is not in the vocabulary.
    """
    if word not in word_to_idx:
        print(f"  '{word}' not in vocabulary — skipping.")
        return []

    query_vec = model.W_in[word_to_idx[word]]   # (embed_dim,)

    # Normalise every row of W_in and the query vector, then dot.
    # Both sides must be unit vectors for the result to be cosine similarity.
    norms = np.linalg.norm(model.W_in, axis=1, keepdims=True)  # (vocab_size, 1)
    normed = model.W_in / np.where(norms == 0, 1.0, norms)     # (vocab_size, embed_dim)

    query_norm = np.linalg.norm(query_vec)
    query_unit = query_vec / query_norm if query_norm > 0 else query_vec

    scores = normed @ query_unit                                 # (vocab_size,)

    # Exclude the query word itself, then pick the top-k.
    scores[word_to_idx[word]] = -np.inf
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [(idx_to_word[i], float(scores[i])) for i in top_indices]


def evaluate(
    model: SkipGramModel,
    word_to_idx: dict[str, int],
    idx_to_word: dict[int, str],
    probe_words: list[str] | None = None,
    top_k: int = 5,
) -> None:
    """Print nearest neighbours for a small set of probe words.

    Provides a quick sanity check after training: if semantically related
    words appear as each other's neighbours, the embeddings have learned
    something meaningful.

    Args:
        model:        Trained SkipGramModel.
        word_to_idx:  Vocabulary mapping.
        idx_to_word:  Reverse vocabulary mapping.
        probe_words:  Words to inspect. Defaults to a small built-in list.
        top_k:        Number of neighbours to show per word.
    """
    if probe_words is None:
        # Pick a few content words that should cluster if training worked.
        candidates = ["dog", "fox", "animal", "quick", "clever", "wild"]
        probe_words = [w for w in candidates if w in word_to_idx]

    print("\n--- Nearest neighbours ---")
    for word in probe_words:
        neighbours = nearest_neighbours(word, model, word_to_idx, idx_to_word, top_k)
        if not neighbours:
            continue
        neighbour_str = ",  ".join(f"{w} ({s:.3f})" for w, s in neighbours)
        print(f"  {word:12s} →  {neighbour_str}")
    print()
