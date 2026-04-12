from __future__ import annotations

from pathlib import Path

import pandas as pd


def validate_schema(df: pd.DataFrame, feature_columns: list[str], target_column: str) -> None:
    missing = [c for c in feature_columns + [target_column] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[target_column].dropna().nunique() < 2:
        raise ValueError(f"Target '{target_column}' must have at least two classes.")


def load_dataset(path: Path, feature_columns: list[str], target_column: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}. "
            "Place lending_data.csv under data/ or run: python scripts/generate_sample_data.py"
        )
    df = pd.read_csv(path)
    validate_schema(df, feature_columns, target_column)
    return df
