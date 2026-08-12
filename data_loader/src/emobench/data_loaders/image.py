"""Materialize raw task-stimulus images inside the structured output tree."""

from __future__ import annotations

import shutil
from pathlib import Path

from .discovery import AssessmentContext


class ImageMaterializer:
    """Copy a source stimulus image and return its output-relative path."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.resolve()

    def image_path(
        self,
        context: AssessmentContext,
        trial_index: int,
        source_name: str,
        slot_name: str | None = None,
    ) -> Path:
        target = (
            self.output_root
            / "image"
            / context.patient.directory.name
            / context.task_type
            / context.assessment_timestamp
            / f"trial_{trial_index:04d}"
        )
        if slot_name is not None:
            target = target / slot_name
        return target / source_name

    def materialize(
        self,
        source: Path,
        context: AssessmentContext,
        trial_index: int,
        slot_name: str | None = None,
    ) -> str:
        """Copy one image if needed and return a POSIX-style relative path."""

        if not source.is_file():
            raise ValueError(f"刺激图片不存在: {source}")
        target = self.image_path(context, trial_index, source.name, slot_name)
        if target.is_file() and target.stat().st_size == source.stat().st_size:
            return target.relative_to(self.output_root).as_posix()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return target.relative_to(self.output_root).as_posix()
