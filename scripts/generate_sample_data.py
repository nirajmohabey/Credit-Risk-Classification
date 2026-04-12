"""
Generate a tabular lending dataset compatible with configs/default.yaml.
Synthetic — for reproducible demos; replace with real portfolio data in production.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 77_536
DEFAULT_RATE = 2500 / 77536  # ~3.2% similar to bootcamp dataset proportions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "lending_data.csv",
    )
    parser.add_argument("-n", type=int, default=N)
    args = parser.parse_args()

    n = int(args.n)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Latent score drives default probability (logistic).
    z = RNG.normal(0, 1, size=n)
    loan_size = np.clip(RNG.lognormal(np.log(10_000), 0.35, size=n), 1_500, 50_000)
    interest_rate = np.clip(4.0 + 3.5 * RNG.random(size=n) + 0.8 * (z > 0.5), 3.0, 18.0)
    borrower_income = np.clip(RNG.normal(52_000, 18_000, size=n), 18_000, 220_000)
    debt_to_income = np.clip(RNG.beta(2, 5, size=n) * 1.2 + 0.05 * z, 0.05, 0.95)
    num_of_accounts = RNG.integers(1, 12, size=n)
    derogatory_marks = RNG.poisson(np.clip(0.15 + 0.25 * np.maximum(z, 0), 0.01, 2), size=n)
    derogatory_marks = np.clip(derogatory_marks, 0, 8)
    total_debt = np.clip(debt_to_income * borrower_income + RNG.normal(0, 2_000, size=n), 500, 120_000)

    logit = (
        -2.8
        + 0.9 * z
        + 0.12 * (interest_rate - 7)
        + 0.35 * (debt_to_income - 0.35) * 5
        + 0.25 * derogatory_marks
        - 0.04 * (borrower_income - 50_000) / 10_000
    )
    p_def = 1 / (1 + np.exp(-logit))
    loan_status = (RNG.random(size=n) < p_def).astype(int)

    df = pd.DataFrame(
        {
            "loan_size": np.round(loan_size, 2),
            "interest_rate": np.round(interest_rate, 3),
            "borrower_income": np.round(borrower_income).astype(int),
            "debt_to_income": np.round(debt_to_income, 6),
            "num_of_accounts": num_of_accounts,
            "derogatory_marks": derogatory_marks.astype(int),
            "total_debt": np.round(total_debt).astype(int),
            "loan_status": loan_status,
        }
    )
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out} (default rate {df['loan_status'].mean():.4f})")


if __name__ == "__main__":
    main()
