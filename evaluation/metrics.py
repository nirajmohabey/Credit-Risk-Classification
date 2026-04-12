"""
Decision and ranking metrics -- explicit definitions (see README, Metrics section).

Ranking (no threshold):
  - ROC-AUC: sklearn roc_auc_score(y, p); ranking quality for defaults vs non-defaults.
  - Average precision: average_precision_score(y, p); informative under imbalance.

Binary rule at t* (aligns with cost-optimal approve-if-p<t*):
  - y_hat_default = 1 iff p_default >= t* (else 0). Precision, recall, F1 from
    precision_recall_fscore_support with pos_label=1 (default class).

Three-way policy (operational):
  - Approval rate: mean(decision == "approve") with bands around t*.
  - Default rate | approve: mean(y==1 | decision=="approve") (ex post, labeled data).
  - E[loss] | approve: (1/n_approve) sum_i p_i * LGD * loan_size_i on approved rows
    (model-implied expected loss; units match loan_size * LGD).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


@dataclass
class DecisionMetrics:
    roc_auc: float
    average_precision: float
    precision_default: float
    recall_default: float
    f1_default: float
    approval_rate: float
    default_rate_approved: float | None
    expected_loss_approved: float | None
    total_decision_cost: float | None
    n_samples: int


def compute_decision_metrics(
    y_true: np.ndarray,
    p_default: np.ndarray,
    decisions: np.ndarray,
    loan_amounts: np.ndarray,
    loss_given_default: float,
    operating_threshold: float,
    decision_cost_fn: np.ndarray | None = None,
) -> DecisionMetrics:
    """
    decisions: array of 'approve' | 'reject' | 'review'
    operating_threshold: cutoff used for binary risk flag (predict default if p >= t).
    Expected loss on approved book: mean over approved of p_default * LGD * loan_amount.
    """
    d = np.asarray(decisions)
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_default, dtype=float)
    amounts = np.asarray(loan_amounts, dtype=float)

    roc_auc = float(roc_auc_score(y, p))
    ap = float(average_precision_score(y, p))

    y_pred_default = (p >= operating_threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y,
        y_pred_default,
        average="binary",
        pos_label=1,
        zero_division=0,
    )

    approve_mask = d == "approve"
    approval_rate = float(np.mean(approve_mask))
    if np.any(approve_mask):
        default_rate_approved = float(np.mean(y[approve_mask] == 1))
        el = p[approve_mask] * loss_given_default * amounts[approve_mask]
        expected_loss_approved = float(np.mean(el))
    else:
        default_rate_approved = None
        expected_loss_approved = None

    total_cost = None
    if decision_cost_fn is not None:
        total_cost = float(np.sum(decision_cost_fn))

    return DecisionMetrics(
        roc_auc=roc_auc,
        average_precision=ap,
        precision_default=float(prec),
        recall_default=float(rec),
        f1_default=float(f1),
        approval_rate=approval_rate,
        default_rate_approved=default_rate_approved,
        expected_loss_approved=expected_loss_approved,
        total_decision_cost=total_cost,
        n_samples=len(y),
    )


def portfolio_metrics(
    y_true: np.ndarray,
    p_default: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """ROC curve coordinates for optional plotting downstream."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_default, dtype=float)
    fpr, tpr, thresholds = roc_curve(y, p)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
    }


def _fmt4(x: float | None) -> str:
    return f"{x:.4f}" if x is not None else "n/a"


def _fmt2(x: float | None) -> str:
    return f"{x:,.2f}" if x is not None else "n/a"


def format_metrics_table(m: DecisionMetrics, model_name: str) -> str:
    lines = [
        f"Model: {model_name}",
        f"  ROC-AUC:              {m.roc_auc:.4f}",
        f"  Average precision:    {m.average_precision:.4f}",
        f"  Precision (default @ t*, binary): {m.precision_default:.4f}",
        f"  Recall (default @ t*, binary):    {m.recall_default:.4f}",
        f"  F1 (default @ t*, binary):      {m.f1_default:.4f}",
        f"  Approval rate (3-way policy):     {m.approval_rate:.4f}",
        f"  Default rate | approve: {_fmt4(m.default_rate_approved)}",
        f"  E[loss] | approve:    {_fmt2(m.expected_loss_approved)}",
        f"  Total decision cost (split): {_fmt2(m.total_decision_cost) if m.total_decision_cost is not None else 'n/a'}",
        "",
        "  Note: P/R/F1 use y_hat=1(default) iff p>=t* (binary rule).",
        "  Approval/default/E[loss] rows use approve|review|reject bands around t*.",
    ]
    return "\n".join(lines)
