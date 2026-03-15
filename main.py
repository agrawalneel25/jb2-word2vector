"""
main.py

Entry point for the word2vec skip-gram with negative sampling project.
Run from the repository root:

    python main.py

Optional: pass a path to a plain .txt file to use your own corpus:

    python main.py --text path/to/corpus.txt
"""

import argparse

import numpy as np

from data.dataset import load_text
from src.preprocess import build_dataset
from src.train import train
from src.evaluate import evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train word2vec (skip-gram + negative sampling)")
    parser.add_argument("--text",        type=str,   default=None,  help="Path to a plain .txt corpus file (optional)")
    parser.add_argument("--embed-dim",   type=int,   default=50,    help="Embedding dimensionality (default: 50)")
    parser.add_argument("--epochs",      type=int,   default=30,    help="Training epochs (default: 30)")
    parser.add_argument("--lr",          type=float, default=0.025, help="Initial learning rate (default: 0.025)")
    parser.add_argument("--window",      type=int,   default=3,     help="Max context window size (default: 3)")
    parser.add_argument("--negatives",   type=int,   default=5,     help="Negative samples per pair (default: 5)")
    parser.add_argument("--min-count",   type=int,   default=2,     help="Min token frequency to keep (default: 2)")
    parser.add_argument("--seed",        type=int,   default=42,    help="Random seed (default: 42)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # 1. Load corpus
    # ------------------------------------------------------------------
    print("Loading corpus...")
    text = load_text(args.text)

    # ------------------------------------------------------------------
    # 2. Preprocess
    # ------------------------------------------------------------------
    print("Preprocessing...")
    # Subsampling (threshold 1e-3) is designed for large corpora where stopwords
    # dominate. On a small built-in corpus it removes too much — disable it here
    # and let the full encoded corpus through.
    dataset = build_dataset(
        text,
        min_count=args.min_count,
        sample_threshold=None,
        rng=rng,
    )

    print(f"  Vocabulary size : {dataset['vocab_size']}")
    print(f"  Corpus length   : {len(dataset['encoded'])} tokens")

    # ------------------------------------------------------------------
    # 3. Train
    # ------------------------------------------------------------------
    print("\nTraining...\n")
    model = train(
        encoded=dataset["encoded"],
        noise_dist=dataset["noise_dist"],
        vocab_size=dataset["vocab_size"],
        embed_dim=args.embed_dim,
        n_epochs=args.epochs,
        learning_rate=args.lr,
        max_window=args.window,
        n_negatives=args.negatives,
        rng=rng,
    )

    # ------------------------------------------------------------------
    # 4. Evaluate — nearest neighbours for a few probe words
    # ------------------------------------------------------------------
    evaluate(
        model=model,
        word_to_idx=dataset["word_to_idx"],
        idx_to_word=dataset["idx_to_word"],
    )


if __name__ == "__main__":
    main()
