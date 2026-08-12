"""Small XLSX reader that preserves duplicate Chinese column names."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
import warnings

from openpyxl import load_workbook


@dataclass(frozen=True)
class ExcelRow:
    """A row addressed by column name and one-based duplicate occurrence."""

    headers: tuple[str, ...]
    values: tuple[Any, ...]
    source_row: int

    def get(self, name: str, occurrence: int = 1, default: Any = None) -> Any:
        """Return a value without relying on pandas' duplicate-name mangling."""

        seen = 0
        for index, header in enumerate(self.headers):
            if header == name:
                seen += 1
                if seen == occurrence:
                    value = self.values[index] if index < len(self.values) else None
                    return default if value is None else value
        return default


def read_single_sheet(path: Path) -> Iterator[ExcelRow]:
    """Yield non-empty data rows from the sole worksheet in an XLSX file."""

    # Exported workbooks may omit Excel's default style table. openpyxl safely
    # supplies its own style, so suppress only this known, non-data warning.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Workbook contains no default style, apply openpyxl's default",
            category=UserWarning,
        )
        workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if len(workbook.worksheets) != 1:
            raise ValueError(f"表格必须且只能包含一个工作表: {path}")
        sheet = workbook.worksheets[0]
        iterator = sheet.iter_rows(values_only=True)
        try:
            header_values = next(iterator)
        except StopIteration:
            return
        headers = tuple("" if value is None else str(value).strip() for value in header_values)
        for source_row, values in enumerate(iterator, start=2):
            values_tuple = tuple(values)
            if not any(value not in (None, "") for value in values_tuple):
                continue
            yield ExcelRow(headers=headers, values=values_tuple, source_row=source_row)
    finally:
        workbook.close()
