from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def temporal_or_random_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_fraction: float,
    validation_fraction: float,
    random_seed: int,
    stratify: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Random stratified split (tabular credit snapshot; no application timestamp in schema).
    train_test_split is applied twice on disjoint subsets → train, val, and test row indices do not overlap.

    No target leakage: y is never used as a feature; preprocessor (in the LR pipeline) must be fit on
    train only (enforced in models/trainer.py).

    Named to allow future time-based split if a date column is added.
    """
    test_fraction = 1.0 - train_fraction - validation_fraction
    if test_fraction <= 0:
        raise ValueError("train_fraction + validation_fraction must be < 1")

    strat = y if stratify else None
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=train_fraction,
        random_state=random_seed,
        stratify=strat,
    )
    val_ratio = validation_fraction / (validation_fraction + test_fraction)
    strat2 = y_temp if stratify else None
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=val_ratio,
        random_state=random_seed,
        stratify=strat2,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
