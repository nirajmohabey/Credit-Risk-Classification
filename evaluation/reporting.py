from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_predictions_csv(
    path: Path,
    y_true: Any,
    p_default: Any,
    decisions: Any,
    loan_ids: Any | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "y_true_default": y_true,
            "p_default": p_default,
            "decision": decisions,
        }
    )
    if loan_ids is not None:
        df.insert(0, "loan_id", loan_ids)
    df.to_csv(path, index=False)


def write_json_report(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_fallback)


def _json_fallback(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"Not JSON serializable: {type(o)}")
