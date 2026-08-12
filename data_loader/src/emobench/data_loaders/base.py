"""Base classes and media builders shared by task-specific loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import av

from .discovery import AssessmentContext
from .audio import AudioMaterializer
from .excel import ExcelRow, read_single_sheet
from .image import ImageMaterializer
from .media import VideoMaterializer
from .speech_processing import SpeechProcessor
from .utils import clean_scalar, integer, resolve_referenced_file


class BaseTaskLoader(ABC):
    """Convert one assessment directory into normalized trial dictionaries."""

    task_type: str

    def __init__(
        self,
        speech_processor: SpeechProcessor,
        video_materializer: VideoMaterializer,
        progress: Callable[[str], None] | None = None,
        *,
        image_materializer: ImageMaterializer | None = None,
        audio_materializer: AudioMaterializer | None = None,
        image_output_mode: str = "label",
    ) -> None:
        self.speech_processor = speech_processor
        self.video_materializer = video_materializer
        self.image_materializer = image_materializer
        self.audio_materializer = audio_materializer
        self.image_output_mode = image_output_mode
        self.progress = progress

    def report(self, message: str) -> None:
        """Emit non-sensitive progress information when a callback is configured."""

        if self.progress is not None:
            self.progress(message)

    def load_assessment(self, context: AssessmentContext) -> dict[str, Any]:
        """Load all XLSX rows while preserving failures at trial granularity."""

        rows = list(read_single_sheet(context.table_path))
        trials: list[dict[str, Any]] = []
        issues: list[dict[str, Any]] = []
        for index, row in enumerate(rows, start=1):
            self.report(
                f"[{self.task_type}] assessment={context.assessment_number} "
                f"trial={index}/{len(rows)} start"
            )
            try:
                trial = self.parse_trial(context, row, index)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                trial = self._failed_trial(context, row, index, type(exc).__name__)
                issues.append(
                    {
                        "source_row": row.source_row,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )
            trials.append(trial)
            flags = trial.get("quality_flags", [])
            flag_text = ",".join(str(flag) for flag in flags) if flags else "none"
            self.report(
                f"[{self.task_type}] assessment={context.assessment_number} "
                f"trial={index}/{len(rows)} status={trial.get('load_status', 'invalid')} "
                f"flags={flag_text}"
            )

        return {
            "assessment": {
                "assessment_id": context.assessment_id,
                "assessment_number": context.assessment_number,
                "assessment_timestamp": context.assessment_timestamp,
                "assessment_directory": str(context.directory.resolve()),
                "table_file": str(context.table_path.resolve()),
            },
            "task_config": self.parse_task_config(rows[0]) if rows else {},
            "trials": trials,
            "quality_issues": issues,
        }

    @abstractmethod
    def parse_trial(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        trial_index: int,
    ) -> dict[str, Any]:
        """Parse one task-specific spreadsheet row."""

    def parse_task_config(self, row: ExcelRow) -> dict[str, Any]:
        return {}

    def trial_identity(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        trial_index: int,
    ) -> dict[str, Any]:
        """Create a deterministic identifier that remains unique across assessments."""

        return {
            "trial_id": (
                f"{context.task_type}_{context.assessment_timestamp}_"
                f"trial_{trial_index:04d}"
            ),
            "trial_index": trial_index,
        }

    def _failed_trial(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        trial_index: int,
        error_type: str,
    ) -> dict[str, Any]:
        return {
            **self.trial_identity(context, row, trial_index),
            "load_status": "invalid",
            "quality_flags": [error_type],
        }

    def referenced_file(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        column: str,
    ) -> tuple[str | None, list[str]]:
        path, exists = resolve_referenced_file(context.directory, row.get(column))
        return path, ([] if exists else [f"missing_{column}"])

    def raw_image_enabled(self) -> bool:
        return self.image_output_mode in {"raw", "both"}

    def keep_image_labels(self) -> bool:
        return self.image_output_mode in {"label", "both"}

    def image_reference(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        column: str,
        trial_index: int,
        slot_name: str | None = None,
    ) -> tuple[dict[str, Any], list[str]]:
        """Materialize one task-stimulus image and return its JSON modality."""

        source_file, flags = self.referenced_file(context, row, column)
        if source_file is None or flags:
            return {"path": None}, flags
        if self.image_materializer is None:
            return {"path": None}, ["image_materializer_unavailable"]
        try:
            relative_path = self.image_materializer.materialize(
                Path(source_file),
                context,
                trial_index,
                slot_name=slot_name,
            )
            return {"path": relative_path}, []
        except (OSError, ValueError) as exc:
            return {"path": None}, [f"image_copy_failed:{type(exc).__name__}"]

    def video_reference(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        *,
        filename_column: str,
        source_start_column: str,
        source_end_column: str,
        clip_start_timepoint_column: str,
        clip_end_timepoint_column: str,
        clip_start_timestamp_column: str,
        clip_end_timestamp_column: str,
        trial_index: int,
        source_end_occurrence: int = 1,
    ) -> tuple[dict[str, Any], list[str]]:
        """Materialize one patient-reaction MP4 and return its JSON modality."""

        source_file, flags = self.referenced_file(context, row, filename_column)
        if flags:
            flags = ["missing_reaction_video"]
        start_ms = integer(row.get(clip_start_timepoint_column))
        end_ms = integer(row.get(clip_end_timepoint_column))
        if start_ms is None:
            flags.append("missing_clip_start")
        if end_ms is None:
            flags.append("missing_clip_end")
        if start_ms is not None and end_ms is not None and end_ms < start_ms:
            flags.append("clip_end_before_start")
        duration_ms = (
            end_ms - start_ms
            if start_ms is not None and end_ms is not None and end_ms >= start_ms
            else None
        )
        video: dict[str, Any] = {"path": None, "duration_ms": duration_ms}
        if source_file is not None and not flags and start_ms is not None and end_ms is not None:
            try:
                relative_path, duration_ms = self.video_materializer.materialize(
                    Path(source_file),
                    start_ms,
                    end_ms,
                    context,
                    trial_index=trial_index,
                )
                video = {"path": relative_path, "duration_ms": duration_ms}
            except (av.error.FFmpegError, OSError, ValueError) as exc:
                flags.append(f"video_cut_failed:{type(exc).__name__}")
        return video, flags


def compact(values: list[Any]) -> list[Any]:
    """Remove empty spreadsheet slots without changing the remaining order."""

    return [clean_scalar(value) for value in values if clean_scalar(value) is not None]
