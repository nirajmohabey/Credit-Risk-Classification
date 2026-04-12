#!/usr/bin/env python3
"""
Credit risk decision system — end-to-end run.
Train models, tune threshold on validation cost, evaluate on holdout, export decisions.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from configs import load_config
from decision_engine.cost_optimizer import CostModel, optimal_threshold
from decision_engine.policy import apply_three_way_policy, decision_cost_per_row
from evaluation.metrics import compute_decision_metrics, format_metrics_table
from evaluation.reporting import write_json_report, write_predictions_csv
from models.trainer import train_models
from pipeline.data_io import load_dataset
from pipeline.split import temporal_or_random_split


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    seed = int(cfg["random_seed"])
    np.random.seed(seed)

    paths = cfg["paths"]
    data_path = ROOT / paths["data_file"]
    out_dir = ROOT / paths["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_columns = list(cfg["features"]["feature_columns"])
    target = cfg["features"]["target_column"]

    df = load_dataset(data_path, feature_columns, target)
    X = df[feature_columns]
    y = df[target]

    split_cfg = cfg["split"]
    X_train, X_val, X_test, y_train, y_val, y_test = temporal_or_random_split(
        X,
        y,
        train_fraction=float(split_cfg["train_fraction"]),
        validation_fraction=float(split_cfg["validation_fraction"]),
        random_seed=seed,
        stratify=bool(split_cfg.get("stratify", True)),
    )

    bundle = train_models(
        X_train,
        y_train,
        feature_columns,
        cfg["models"]["logistic_regression"],
        cfg["models"]["random_forest"],
        random_state=seed,
    )

    biz = cfg["business"]
    cost_model = CostModel(
        loss_given_default=float(biz["loss_given_default"]),
        cost_fp_scale=float(biz["cost_false_positive_base"]),
        cost_fn=float(biz["cost_false_negative"]),
    )

    primary = cfg["reporting"]["primary_model"]
    grid_size = int(cfg["decision"]["threshold_grid_size"])
    review_band = float(cfg["decision"]["review_band"])

    results: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(ROOT / "configs" / "default.yaml"),
        "primary_model": primary,
        "methodology": {
            "train_val_test_split": "60/20/20 stratified random; disjoint row indices (see pipeline/split.py).",
            "threshold_t_star": "Grid search minimizes total FP+FN cost on VALIDATION only; test never used for t*.",
            "test_split_use": "Held-out reporting only — no hyperparameter or threshold tuning on test.",
            "precision_recall_f1": (
                "Computed at t* with binary rule y_hat=1(default) iff p_default >= t* — "
                "same cutoff as cost-optimal binary approve-if-p<t* policy. "
                "Approval rate / default rate | approve / E[loss]|approve use the three-way "
                "(approve / review / reject) policy, which is stricter on auto-approve than p<t*."
            ),
            "threshold_search_cost": (
                "Binary approve/reject cost only. Review-band routing and flat review cost are "
                "not inside the t* objective; they are an operational layer on top of t*."
            ),
            "leakage_checks": "Preprocessor (LR scaler) fit on training split only; RF sees raw train features only.",
        },
        "validation": {},
        "test": {},
    }

    for model_name in ("logistic_regression", "random_forest"):
        p_val = bundle.predict_proba_default(X_val, model_name)
        p_test = bundle.predict_proba_default(X_test, model_name)
        amounts_val = X_val["loan_size"].values
        amounts_test = X_test["loan_size"].values

        t_star, grid_t, grid_cost = optimal_threshold(
            y_val.values,
            p_val,
            amounts_val,
            cost_model,
            grid_size=grid_size,
        )

        decisions_val = apply_three_way_policy(p_val, t_star, review_band)
        decisions_test = apply_three_way_policy(p_test, t_star, review_band)

        cost_rows_val = decision_cost_per_row(
            y_val.values,
            decisions_val,
            amounts_val,
            cost_model.loss_given_default,
            cost_model.cost_fp_scale,
            cost_model.cost_fn,
            float(biz["cost_manual_review"]),
        )
        cost_rows_test = decision_cost_per_row(
            y_test.values,
            decisions_test,
            amounts_test,
            cost_model.loss_given_default,
            cost_model.cost_fp_scale,
            cost_model.cost_fn,
            float(biz["cost_manual_review"]),
        )

        m_val = compute_decision_metrics(
            y_val.values,
            p_val,
            decisions_val,
            amounts_val,
            cost_model.loss_given_default,
            operating_threshold=t_star,
            decision_cost_fn=cost_rows_val,
        )
        m_test = compute_decision_metrics(
            y_test.values,
            p_test,
            decisions_test,
            amounts_test,
            cost_model.loss_given_default,
            operating_threshold=t_star,
            decision_cost_fn=cost_rows_test,
        )

        def pack_metrics(m, t_opt: float, total_cost: float) -> dict:
            return {
                "roc_auc": m.roc_auc,
                "average_precision": m.average_precision,
                "precision_default_at_threshold": m.precision_default,
                "recall_default_at_threshold": m.recall_default,
                "f1_default_at_threshold": m.f1_default,
                "approval_rate": m.approval_rate,
                "default_rate_given_approve": m.default_rate_approved,
                "expected_loss_given_approve": m.expected_loss_approved,
                "total_labeled_cost_proxy": total_cost,
                "cost_optimal_threshold_t_star": t_opt,
                "review_band": review_band,
            }

        results["validation"][model_name] = pack_metrics(m_val, t_star, float(np.sum(cost_rows_val)))
        results["test"][model_name] = pack_metrics(m_test, t_star, float(np.sum(cost_rows_test)))

        write_predictions_csv(
            out_dir / f"decisions_{model_name}_test.csv",
            y_test.values,
            p_test,
            decisions_test,
        )

        summary_txt = [
            format_metrics_table(m_test, model_name),
            "",
            f"Cost-optimal threshold (val): t* = {t_star:.4f}",
            f"Policy: approve if p_default <= {max(0.0, t_star - review_band):.4f}",
            f"        reject if p_default >= {min(1.0, t_star + review_band):.4f}",
            f"        else manual review (band width {review_band})",
            "",
            f"Total cost proxy (test, labeled outcomes): {float(np.sum(cost_rows_test)):,.2f}",
        ]
        (out_dir / f"summary_{model_name}.txt").write_text("\n".join(summary_txt), encoding="utf-8")

    results["business_assumptions"] = {
        "loss_given_default": biz["loss_given_default"],
        "false_positive_cost_model": "loan_size * LGD * cost_false_positive_base",
        "cost_false_negative_per_good_reject": biz["cost_false_negative"],
        "cost_manual_review_flat": biz["cost_manual_review"],
    }

    write_json_report(out_dir / "report.json", results)

    # Console: primary model only
    print((out_dir / f"summary_{primary}.txt").read_text(encoding="utf-8"))
    print(f"\nArtifacts written under: {out_dir}")


if __name__ == "__main__":
    main()
