from __future__ import annotations

import numpy as np


def apply_three_way_policy(
    p_default: np.ndarray,
    t_star: float,
    review_band: float,
) -> np.ndarray:
    """
    Map default probability to operational decision.

    Approve: strong confidence borrower is low risk (p below band).
    Reject: strong confidence borrower is high risk (p above band).
    Review: ambiguous band around cost-optimal cutoff (manual underwriting / policy).

    t_star: cost-optimal threshold where approve iff p < t_star in binary policy.
    """
    p = np.asarray(p_default, dtype=float)
    t_lo = max(0.0, t_star - review_band)
    t_hi = min(1.0, t_star + review_band)
    out = np.empty(len(p), dtype=object)
    out[p <= t_lo] = "approve"
    out[p >= t_hi] = "reject"
    amb = (p > t_lo) & (p < t_hi)
    out[amb] = "review"
    # Assignment order: approve (p<=t_lo), reject (p>=t_hi), then review (strict interior only).
    # Boundaries: p == t_lo → approve; p == t_hi → reject.
    # If review_band == 0: t_lo == t_hi == t_star; no strict interior, so no "review".
    #   p == t_star is hit by both <= and >=; second write wins → reject (conservative at the cutoff).
    return out


def decision_cost_per_row(
    y_true: np.ndarray,
    decisions: np.ndarray,
    loan_amounts: np.ndarray,
    loss_given_default: float,
    cost_fp_scale: float,
    cost_fn: float,
    cost_review: float,
) -> np.ndarray:
    """Realized cost proxy per loan under the three-way policy (review charged flat)."""
    y = np.asarray(y_true).astype(int)
    d = np.asarray(decisions)
    a = np.asarray(loan_amounts, dtype=float)
    cost = np.zeros(len(y), dtype=float)
    approve = d == "approve"
    reject = d == "reject"
    review = d == "review"
    cost[approve & (y == 1)] = a[approve & (y == 1)] * loss_given_default * cost_fp_scale
    cost[reject & (y == 0)] = cost_fn
    cost[review] = cost_review
    return cost
