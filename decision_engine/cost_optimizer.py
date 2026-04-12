from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CostModel:
    """
    Relative economics used for threshold search on a validation set.

    False positive: approved (low predicted risk) but borrower defaults.
      Modeled as exposure * LGD * scale (order-of-magnitude loss).

    False negative: rejected (high predicted risk) but borrower would have performed.
      Fixed opportunity cost per good customer turned away.
    """

    loss_given_default: float
    cost_fp_scale: float
    cost_fn: float

    def row_costs_for_threshold(self, y_true: np.ndarray, p_default: np.ndarray, t: float, loan_amounts: np.ndarray) -> float:
        """Total cost if we approve iff p_default < t."""
        y = np.asarray(y_true).astype(int)
        p = np.asarray(p_default, dtype=float)
        a = np.asarray(loan_amounts, dtype=float)
        approve = p < t
        # FP: approved defaulter
        fp_mask = approve & (y == 1)
        fp_cost = np.sum(a[fp_mask] * self.loss_given_default * self.cost_fp_scale)
        # FN: rejected good
        fn_mask = (~approve) & (y == 0)
        fn_cost = np.sum(fn_mask) * self.cost_fn
        return float(fp_cost + fn_cost)


def optimal_threshold(
    y_true: np.ndarray,
    p_default: np.ndarray,
    loan_amounts: np.ndarray,
    cost_model: CostModel,
    grid_size: int = 1001,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Grid search thresholds in [0, 1]. Approve if p_default < t.

    Minimizes sum of (1) FP credit loss on approved defaulters and (2) FN fixed
    opportunity cost on rejected good borrowers — not accuracy or F1.

    The three-way review band is applied *after* t* is chosen; review volume and
    flat review costs are not in this objective (operational layer).
    Returns (best_t, thresholds_grid, costs_per_t).
    """
    thresholds = np.linspace(0.0, 1.0, grid_size)
    costs = np.array(
        [cost_model.row_costs_for_threshold(y_true, p_default, float(t), loan_amounts) for t in thresholds]
    )
    idx = int(np.argmin(costs))
    return float(thresholds[idx]), thresholds, costs
