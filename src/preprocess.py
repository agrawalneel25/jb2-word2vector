"""
src/preprocess.py

Converts raw text into the integer-encoded corpus and vocabulary structures
needed for word2vec training.

Pipeline:
    raw text -> tokens -> filtered vocab -> integer ids -> (optional) subsampled ids
"""

import re
import math
from collections import Counter

import numpy as np

# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Lowercase and split text into word tokens.

    Strips punctuation by keeping only alphabetic characters and apostrophes,
    then splits on whitespace. Simple enough to audit in 10 seconds.

    Args:
        text: Raw text string.

    Returns:
        Flat list of lowercase word strings.
    """
    text = text.lower()
    # Keep letters and apostrophes (for contractions), discard everything else.
    text = re.sub(r"[^a-z']", " ", text)
    return text.split()


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

def build_vocab(
    tokens: list[str],
    min_count: int = 2,
) -> tuple[dict[str, int], dict[int, str], Counter]:
    """Build vocabulary mappings from a token list.

    Words appearing fewer than min_count times are discarded. The vocabulary
    is sorted by descending frequency so index 0 is the most common word.

    Args:
        tokens:    Flat list of tokens from the full corpus.
        min_count: Tokens with frequency below this threshold are dropped.

    Returns:
        word_to_idx:  {word: integer_id}
        idx_to_word:  {integer_id: word}
        token_counts: Counter({word: count}) — only retained words.
    """
    raw_counts = Counter(tokens)
    # Keep only words that meet the frequency threshold.
    vocab_words = [w for w, c in raw_counts.most_common() if c >= min_count]

    word_to_idx: dict[str, int] = {w: i for i, w in enumerate(vocab_words)}
    idx_to_word: dict[int, str] = {i: w for w, i in word_to_idx.items()}
    token_counts = Counter({w: raw_counts[w] for w in vocab_words})

    return word_to_idx, idx_to_word, token_counts


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode(
    tokens: list[str],
    word_to_idx: dict[str, int],
) -> list[int]:
    """Map token list to integer ids, dropping out-of-vocabulary tokens.

    Args:
        tokens:      Flat token list.
        word_to_idx: Vocabulary mapping built by build_vocab().

    Returns:
        List of integer token ids (OOV tokens are silently skipped).
    """
    return [word_to_idx[t] for t in tokens if t in word_to_idx]


# ---------------------------------------------------------------------------
# Subsampling of frequent words (optional)
# ---------------------------------------------------------------------------

def subsample(
    encoded: list[int],
    token_counts: Counter,
    word_to_idx: dict[str, int],
    sample_threshold: float = 1e-3,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Randomly discard frequent tokens to balance the training signal.

    Uses Mikolov's subsampling formula:
        P(keep | w) = sqrt(t / f(w))
    where f(w) is the word's relative frequency and t is the threshold.
    High-frequency words like 'the' are dropped more often.

    Args:
        encoded:          Integer-encoded corpus.
        token_counts:     Word frequency Counter from build_vocab().
        word_to_idx:      Vocabulary mapping.
        sample_threshold: Frequency threshold t. Lower = more aggressive.
        rng:              NumPy random generator; created fresh if None.

    Returns:
        Subsampled list of integer ids.
    """
    if rng is None:
        rng = np.random.default_rng()

    total = sum(token_counts.values())
    # Pre-compute keep probability for every vocab index.
    keep_prob: dict[int, float] = {}
    for word, idx in word_to_idx.items():
        freq = token_counts[word] / total
        keep_prob[idx] = min(1.0, math.sqrt(sample_threshold / freq))

    return [idx for idx in encoded if rng.random() < keep_prob[idx]]


# ---------------------------------------------------------------------------
# Negative-sampling noise distribution
# ---------------------------------------------------------------------------

def unigram_distribution(
    token_counts: Counter,
    word_to_idx: dict[str, int],
    power: float = 0.75,
) -> np.ndarray:
    """Compute the smoothed unigram distribution used for negative sampling.

    Raises each word's frequency to `power` (default 3/4) before normalising.
    This flattens the distribution so rare words are sampled more often than
    their raw frequency would allow — the trick from the original word2vec paper.

    Args:
        token_counts: Word frequency Counter from build_vocab().
        word_to_idx:  Vocabulary mapping (defines index order).
        power:        Smoothing exponent. 0.75 is the standard choice.

    Returns:
        1-D NumPy array of length |vocab| summing to 1.0.
    """
    vocab_size = len(word_to_idx)
    dist = np.zeros(vocab_size, dtype=np.float64)

    for word, idx in word_to_idx.items():
        dist[idx] = token_counts[word] ** power

    dist /= dist.sum()
    return dist


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def build_dataset(
    text: str,
    min_count: int = 2,
    sample_threshold: float | None = 1e-3,
    rng: np.random.Generator | None = None,
) -> dict:
    """End-to-end preprocessing from raw text to a training-ready dataset.

    Args:
        text:             Raw text string (from data/dataset.py).
        min_count:        Minimum token frequency to keep in vocab.
        sample_threshold: Subsampling threshold; set to None to skip.
        rng:              NumPy random generator for reproducibility.

    Returns:
        A plain dict with keys:
            'tokens'       - raw token list
            'word_to_idx'  - {word: idx}
            'idx_to_word'  - {idx: word}
            'token_counts' - Counter of retained vocab words
            'encoded'      - integer-encoded corpus (after subsampling)
            'noise_dist'   - smoothed unigram array for negative sampling
            'vocab_size'   - int
    """
    tokens = tokenize(text)
    word_to_idx, idx_to_word, token_counts = build_vocab(tokens, min_count)
    encoded = encode(tokens, word_to_idx)

    if sample_threshold is not None:
        encoded = subsample(encoded, token_counts, word_to_idx, sample_threshold, rng)

    noise_dist = unigram_distribution(token_counts, word_to_idx)

    return {
        "tokens": tokens,
        "word_to_idx": word_to_idx,
        "idx_to_word": idx_to_word,
        "token_counts": token_counts,
        "encoded": encoded,
        "noise_dist": noise_dist,
        "vocab_size": len(word_to_idx),
    }
