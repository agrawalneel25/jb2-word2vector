"""
src/model.py

Skip-gram with negative sampling implemented in pure NumPy.

Two embedding matrices are maintained:
    W_in  — input (center word) embeddings,   shape (vocab_size, embed_dim)
    W_out — output (context word) embeddings, shape (vocab_size, embed_dim)

The objective for one (center, context, negatives) triple is:

    L = -log σ(u_pos · v_c) - Σ_i log σ(-u_neg_i · v_c)
      = -log σ(u_pos · v_c) - Σ_i log(1 - σ(u_neg_i · v_c))

where v_c   = W_in[center]         — center embedding
      u_pos = W_out[context]        — positive context embedding
      u_neg = W_out[neg_ids]        — negative context embeddings

Gradients are derived analytically and applied by train.py via SGD.
"""

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid: σ(x) = 1 / (1 + exp(-x))."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class SkipGramModel:
    """Holds embedding matrices and computes forward pass + gradients."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Initialise both embedding matrices.

        W_in  is initialised with small uniform noise — common practice to
        break symmetry while keeping initial scores near zero.
        W_out is initialised to zeros — also standard for SGNS.

        Args:
            vocab_size: Number of words in the vocabulary.
            embed_dim:  Dimensionality of the embedding space.
            rng:        NumPy random generator; created fresh if None.
        """
        if rng is None:
            rng = np.random.default_rng()

        scale = 0.5 / embed_dim
        self.W_in  = rng.uniform(-scale, scale, (vocab_size, embed_dim))
        self.W_out = np.zeros((vocab_size, embed_dim))

        self.vocab_size = vocab_size
        self.embed_dim  = embed_dim

    # ------------------------------------------------------------------
    # Forward pass + gradient computation
    # ------------------------------------------------------------------

    def forward(
        self,
        center_id: int,
        context_id: int,
        neg_ids: list[int],
    ) -> tuple[float, dict]:
        """Compute SGNS loss and gradients for one training triple.

        Args:
            center_id:  Word id of the center word.
            context_id: Word id of the positive context word.
            neg_ids:    List of word ids for the negative samples.

        Returns:
            loss:  Scalar float — the negative sampling loss for this example.
            grads: Dict with keys:
                       'v_c'    — gradient for W_in[center_id],  shape (embed_dim,)
                       'u_pos'  — gradient for W_out[context_id], shape (embed_dim,)
                       'U_neg'  — gradient for W_out[neg_ids],   shape (k, embed_dim)
        """
        # ---- look up embeddings ----------------------------------------
        v_c   = self.W_in[center_id]          # (embed_dim,)
        u_pos = self.W_out[context_id]        # (embed_dim,)
        U_neg = self.W_out[neg_ids]           # (k, embed_dim)

        # ---- forward scores --------------------------------------------
        score_pos  = np.dot(u_pos, v_c)       # scalar
        scores_neg = U_neg @ v_c              # (k,)

        sig_pos = _sigmoid(score_pos)         # scalar  — σ(u_pos · v_c)
        sig_neg = _sigmoid(scores_neg)        # (k,)   — σ(u_neg_i · v_c)

        # ---- loss  L = -log σ(pos) - Σ log(1 - σ(neg_i)) --------------
        # Clip inside log for numerical safety.
        loss = (
            -np.log(sig_pos + 1e-10)
            - np.sum(np.log(1.0 - sig_neg + 1e-10))
        )

        # ---- gradients -------------------------------------------------
        # Notation: let err_pos = σ(pos) - 1  (negative when model is wrong)
        #           let err_neg = σ(neg_i)     (positive, pushes neg scores down)
        #
        # ∂L/∂v_c   = err_pos * u_pos + Σ_i err_neg_i * u_neg_i
        # ∂L/∂u_pos = err_pos * v_c
        # ∂L/∂u_neg_i = err_neg_i * v_c

        err_pos = sig_pos - 1.0               # scalar
        err_neg = sig_neg                     # (k,)

        grad_v_c   = err_pos * u_pos + err_neg @ U_neg   # (embed_dim,)
        grad_u_pos = err_pos * v_c                        # (embed_dim,)
        grad_U_neg = np.outer(err_neg, v_c)              # (k, embed_dim)

        grads = {
            "v_c":   grad_v_c,
            "u_pos": grad_u_pos,
            "U_neg": grad_U_neg,
        }

        return float(loss), grads
