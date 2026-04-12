#!/usr/bin/env python3
"""
Invariant checks: disjoint splits, no target in features, threshold path uses val only (structural).
Run from repo root: python scripts/validate_system.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from configs import load_config
from decision_engine.cost_optimizer import CostModel, optimal_threshold
from models.trainer import train_models
from pipeline.data_io import load_dataset
from pipeline.split import temporal_or_random_split


def _assert_disjoint(name_a: str, ia, name_b: str, ib) -> None:
    inter = ia.intersection(ib)
    assert len(inter) == 0, f"Index overlap {name_a}/{name_b}: {len(inter)} rows"


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    seed = int(cfg["random_seed"])
    np.random.seed(seed)

    feature_columns = list(cfg["features"]["feature_columns"])
    target = cfg["features"]["target_column"]
    assert target not in feature_columns, "Target must not appear in feature columns (leakage)."

    data_path = ROOT / cfg["paths"]["data_file"]
    df = load_dataset(data_path, feature_columns, target)
    X = df[feature_columns]
    y = df[target]

    sc = cfg["split"]
    X_train, X_val, X_test, y_train, y_val, y_test = temporal_or_random_split(
        X,
        y,
        train_fraction=float(sc["train_fraction"]),
        validation_fraction=float(sc["validation_fraction"]),
        random_seed=seed,
        stratify=bool(sc.get("stratify", True)),
    )

    _assert_disjoint("train", X_train.index, "val", X_val.index)
    _assert_disjoint("train", X_train.index, "test", X_test.index)
    _assert_disjoint("val", X_val.index, "test", X_test.index)

    n = len(df)
    assert len(X_train) + len(X_val) + len(X_test) == n, "Split sizes must partition full dataset"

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

    # Structural proof: t* from val only; refit on train-only bundle already satisfied above
    p_val = bundle.predict_proba_default(X_val, "random_forest")
    t_star, _, costs = optimal_threshold(
        y_val.values,
        p_val,
        X_val["loan_size"].values,
        cost_model,
        grid_size=int(cfg["decision"]["threshold_grid_size"]),
    )
    assert 0.0 <= t_star <= 1.0
    assert len(costs) == int(cfg["decision"]["threshold_grid_size"])
    assert costs.dtype == float

    print("validate_system: OK - disjoint splits, no target leakage, train-only fit, val-only t* search.")

if __name__ == "__main__":
    main()
