from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    if path is None:
        root = Path(__file__).resolve().parent.parent
        path = root / "configs" / "default.yaml"
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)
