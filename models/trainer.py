from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelBundle:
    logistic_regression: Pipeline
    random_forest: RandomForestClassifier
    feature_columns: list[str]

    def predict_proba_default(self, X: pd.DataFrame, model_name: str) -> np.ndarray:
        """Probability of positive class (default / loan_status == 1)."""
        Xf = X[self.feature_columns]
        if model_name == "logistic_regression":
            return self.logistic_regression.predict_proba(Xf)[:, 1]
        if model_name == "random_forest":
            return self.random_forest.predict_proba(Xf)[:, 1]
        raise ValueError(f"Unknown model: {model_name}")


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_columns: list[str],
    lr_cfg: dict[str, Any],
    rf_cfg: dict[str, Any],
    random_state: int = 42,
) -> ModelBundle:
    numeric_features = feature_columns
    preprocessor = ColumnTransformer(
        [("scale", StandardScaler(), numeric_features)],
        remainder="drop",
    )

    lr = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                LogisticRegression(
                    max_iter=int(lr_cfg.get("max_iter", 500)),
                    class_weight=lr_cfg.get("class_weight", "balanced"),
                    random_state=random_state,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    lr.fit(X_train[feature_columns], y_train)

    rf = RandomForestClassifier(
        n_estimators=int(rf_cfg.get("n_estimators", 200)),
        max_depth=rf_cfg.get("max_depth"),
        min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 20)),
        class_weight=rf_cfg.get("class_weight", "balanced"),
        random_state=random_state,
        n_jobs=int(rf_cfg.get("n_jobs", -1)),
    )
    rf.fit(X_train[feature_columns], y_train)

    return ModelBundle(
        logistic_regression=lr,
        random_forest=rf,
        feature_columns=list(feature_columns),
    )
