"""Shared normalization and safe path helpers for task loaders."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def clean_scalar(value: Any) -> Any:
    """Convert spreadsheet scalars into JSON-safe native Python values."""

    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        if value.is_integer():
            return int(value)
    return value


def integer(value: Any) -> int | None:
    """Parse an integer-valued spreadsheet cell without inventing defaults."""

    value = clean_scalar(value)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def number(value: Any) -> float | int | None:
    """Parse a numeric spreadsheet cell while retaining integral values."""

    value = clean_scalar(value)
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return int(parsed) if parsed.is_integer() else parsed


def milliseconds_to_seconds(value: int | None) -> float | None:
    """Convert a media offset to seconds for downstream video decoders."""

    return None if value is None else value / 1000.0


def parse_correctness(value: Any) -> bool | None:
    """Normalize common exported correctness values."""

    value = clean_scalar(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"正确", "对", "true", "1", "correct"}:
        return True
    if text in {"错误", "错", "false", "0", "incorrect"}:
        return False
    return None


def accuracy_label(value: bool | None) -> str | None:
    """Render correctness using the reference dataset JSON vocabulary."""

    if value is None:
        return None
    return "correct" if value else "incorrect"


def response_status(
    reaction_time_ms: float | int | None,
    is_correct: bool | None,
) -> str:
    """Classify only obvious response availability; do not infer reaction time."""

    if reaction_time_ms is None and is_correct is None:
        return "missing"
    return "valid"


def resolve_referenced_file(directory: Path, value: Any) -> tuple[str | None, bool]:
    """Resolve a table-referenced media file without allowing path escape."""

    filename = clean_scalar(value)
    if filename is None:
        return None, False
    candidate = (directory / str(filename)).resolve()
    root = directory.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"媒体路径越出测评目录: {filename}") from exc
    return str(candidate), candidate.is_file()


def task_config_from_row(row: Any, mapping: dict[str, str]) -> dict[str, Any]:
    """Extract the small set of task parameters that remain useful downstream."""

    return {
        output_name: clean_scalar(row.get(source_name))
        for output_name, source_name in mapping.items()
        if clean_scalar(row.get(source_name)) is not None
    }
