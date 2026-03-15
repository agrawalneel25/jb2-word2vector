"""
data/dataset.py

Responsible for loading raw text data.
Either reads from a plain .txt file or falls back to a built-in sample corpus.
No model logic lives here.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Built-in sample corpus
# ---------------------------------------------------------------------------

_SAMPLE_CORPUS = """
The quick brown fox jumps over the lazy dog.
A dog is a loyal and friendly animal.
The fox is quick and clever.
Animals like dogs and foxes live in the wild.
The dog chased the fox across the field.
Foxes are known for being clever and fast.
Dogs are domesticated animals that are loyal to humans.
The lazy cat sat on the mat and watched the dog.
A quick brown dog outran the lazy fox.
Wild animals like foxes and wolves hunt for food.
The clever fox outsmarted the dog in the forest.
Dogs bark loudly when they sense danger nearby.
The brown fox leaped over the sleeping dog.
Animals in the wild must be quick to survive.
A friendly dog greeted the traveler on the road.
The fox hid behind the tree to avoid the dog.
Loyal dogs have been companions to humans for centuries.
The quick fox and the lazy dog became unlikely friends.
Forests are home to many wild animals including foxes.
A clever animal can adapt to many environments.
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_text(path: str | None = None) -> str:
    """Load raw text from a file or return the built-in sample corpus.

    Args:
        path: Path to a plain UTF-8 text file. If None, the sample corpus
              is used instead.

    Returns:
        The full raw text as a single string.
    """
    if path is None:
        return _SAMPLE_CORPUS.strip()

    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"Text file not found: {path}")

    return file.read_text(encoding="utf-8").strip()


def split_into_sentences(text: str) -> list[str]:
    """Split raw text into a list of sentence strings.

    Splits on newlines and period-terminated boundaries. Strips whitespace
    and drops empty lines. This is a lightweight hand-off point to
    src/preprocess.py, which handles tokenisation.

    Args:
        text: Raw text string returned by load_text().

    Returns:
        A list of non-empty sentence strings.
    """
    sentences = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # A single line may contain multiple sentences separated by periods.
        for part in line.split("."):
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences
