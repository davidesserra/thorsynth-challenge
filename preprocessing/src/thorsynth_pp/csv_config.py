"""CSV configuration helpers for batch preprocessing."""

from __future__ import annotations

import ast
import csv
from pathlib import Path
from typing import Any, Dict, List, Union

PathLike = Union[str, Path]

_BOOL_TRUE = {"1", "true", "yes", "y", "t"}
_BOOL_FALSE = {"0", "false", "no", "n", "f", ""}


def _parse_value(raw: str) -> Any:
    text = raw.strip()
    lower = text.lower()
    if lower in _BOOL_TRUE:
        return True
    if lower in _BOOL_FALSE:
        return False
    if text.startswith("[") and text.endswith("]"):
        return ast.literal_eval(text)
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text


def csv_to_dict(csv_path: PathLike) -> Dict[str, Dict[str, Any]]:
    """Load a CSV into ``{row_id: {column: value}}``.

    Uses the ``ID`` column as key when present; otherwise uses the row index.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config CSV not found: {path}")

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        rows: Dict[str, Dict[str, Any]] = {}
        for idx, row in enumerate(reader):
            parsed = {k: _parse_value(v if v is not None else "") for k, v in row.items()}
            key = str(parsed.get("ID", idx))
            rows[key] = parsed
    return rows


def required_columns(row: Dict[str, Any], columns: List[str]) -> None:
    """Raise KeyError if any required column is missing or empty."""
    missing = [c for c in columns if c not in row or row[c] == ""]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
