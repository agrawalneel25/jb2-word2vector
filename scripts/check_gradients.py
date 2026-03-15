"""
scripts/check_gradients.py

Numerical gradient check for the analytic gradients in model.py.

The idea: for a small perturbation ε, the finite-difference approximation
    (L(θ + ε) - L(θ - ε)) / 2ε
should match the analytic gradient ∂L/∂θ to within a small relative error.
If it doesn't, the derivation has a bug.

This isn't part of training — it's a one-off sanity check I ran while
writing the gradient expressions to make sure the signs were right.

Run from the repo root:
    python scripts/check_gradients.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.model import SkipGramModel


def relative_error(a: float, b: float) -> float:
    return abs(a - b) / (abs(a) + abs(b) + 1e-10)


def check_gradients(vocab_size: int = 8, embed_dim: int = 4, eps: float = 1e-5) -> None:
    rng = np.random.default_rng(0)
    model = SkipGramModel(vocab_size, embed_dim, rng=rng)

    center_id  = 2
    context_id = 5
    neg_ids    = [1, 3, 6]

    _, grads = model.forward(center_id, context_id, neg_ids)

    def loss_at(model: SkipGramModel) -> float:
        loss, _ = model.forward(center_id, context_id, neg_ids)
        return loss

    max_err = 0.0

    # Check a few elements of each gradient by perturbing the weight and
    # comparing finite-difference slope to the analytic value.
    checks = [
        (model.W_in,  center_id,  grads["v_c"],   "W_in [center]"),
        (model.W_out, context_id, grads["u_pos"],  "W_out[context]"),
        (model.W_out, neg_ids[0], grads["U_neg"][0], "W_out[neg_0]"),
    ]

    for matrix, row, grad_row, label in checks:
        for j in range(embed_dim):
            original = matrix[row, j]

            matrix[row, j] = original + eps
            loss_plus = loss_at(model)

            matrix[row, j] = original - eps
            loss_minus = loss_at(model)

            matrix[row, j] = original  # restore

            numerical  = (loss_plus - loss_minus) / (2 * eps)
            analytic   = grad_row[j]
            err        = relative_error(numerical, analytic)
            max_err    = max(max_err, err)

            status = "OK" if err < 1e-4 else "FAIL"
            print(f"  {label}[{j}]  analytic={analytic:+.6f}  numerical={numerical:+.6f}  err={err:.2e}  {status}")

    print(f"\nMax relative error: {max_err:.2e}", end="  ")
    print("PASSED" if max_err < 1e-4 else "FAILED — check the gradient derivation")


if __name__ == "__main__":
    check_gradients()
