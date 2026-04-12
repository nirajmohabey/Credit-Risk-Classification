# Data

Place `lending_data.csv` here with columns:

| Column | Description |
|--------|-------------|
| `loan_size` | Exposure at origination (currency units) |
| `interest_rate` | Annual rate |
| `borrower_income` | Annual income |
| `debt_to_income` | DTI ratio |
| `num_of_accounts` | Count |
| `derogatory_marks` | Count |
| `total_debt` | Outstanding debt |
| `loan_status` | `0` = performing, `1` = default |

## Demo data

From the repository root:

```bash
python scripts/generate_sample_data.py
```

This writes `data/lending_data.csv` with a synthetic, imbalanced portfolio for reproducible runs.
