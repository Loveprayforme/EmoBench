"""Loaders for image- and video-viewing patient reaction recordings."""

from __future__ import annotations

from typing import Any

from .base import BaseTaskLoader
from .discovery import AssessmentContext
from .excel import ExcelRow
from .utils import clean_scalar, task_config_from_row


VIEWING_CONFIG_COLUMNS = {
    "break_every_n_trials": "休息频率（每X次）",
    "break_duration_seconds": "休息时间 s",
    "blank_duration_ms": "空屏时间 ms",
}


class ViewingLoader(BaseTaskLoader):
    """Shared virtual slicing for reaction videos."""

    onset_timepoint_column: str
    end_timepoint_column: str
    onset_timestamp_column: str
    end_timestamp_column: str

    def parse_task_config(self, row: ExcelRow) -> dict[str, Any]:
        return task_config_from_row(row, VIEWING_CONFIG_COLUMNS)

    def make_trial(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        trial_index: int,
        stimulus: dict[str, Any],
        extra_flags: list[str] | None = None,
        stimulus_images: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store only stimulus labels plus the materialized reaction video."""

        # The final "视频结束时间戳" is the camera recording end. The earlier
        # duplicate, when present, is the stimulus end and is handled separately.
        source_end_occurrence = 2 if self.end_timestamp_column == "视频结束时间戳" else 1
        video, flags = self.video_reference(
            context,
            row,
            filename_column="视频文件名" if self.task_type == "video_viewing" else "视频文件",
            source_start_column="视频开始时间戳",
            source_end_column="视频结束时间戳",
            source_end_occurrence=source_end_occurrence,
            clip_start_timepoint_column=self.onset_timepoint_column,
            clip_end_timepoint_column=self.end_timepoint_column,
            clip_start_timestamp_column=self.onset_timestamp_column,
            clip_end_timestamp_column=self.end_timestamp_column,
            trial_index=trial_index,
        )
        if extra_flags:
            flags.extend(extra_flags)
        modalities: dict[str, Any] = {"text": stimulus, "video": video}
        if stimulus_images is not None and self.raw_image_enabled():
            modalities["image"] = stimulus_images
        return {
            **self.trial_identity(context, row, trial_index),
            "modalities": modalities,
            "load_status": "partial" if flags else "valid",
            "quality_flags": flags,
        }


class VideoViewingLoader(ViewingLoader):
    """Retain stimulus labels and the patient's reaction to a viewed video."""

    task_type = "video_viewing"
    onset_timepoint_column = "视频呈现时间点"
    end_timepoint_column = "视频结束时间点"
    onset_timestamp_column = "视频呈现时间戳"
    end_timestamp_column = "视频结束时间戳"

    def parse_trial(self, context: AssessmentContext, row: ExcelRow, trial_index: int) -> dict[str, Any]:
        return self.make_trial(
            context,
            row,
            trial_index,
            {
                "video_valence": clean_scalar(row.get("视频类型")),
                "blank_page_description": clean_scalar(row.get("空白页视频说明")),
                "stimulus_media_used_as_model_input": False,
            },
        )


class ImageViewingLoader(ViewingLoader):
    """Retain image emotion labels and the patient's reaction video."""

    task_type = "image_viewing"
    onset_timepoint_column = "图片呈现时间点"
    end_timepoint_column = "图片结束时间点"
    onset_timestamp_column = "图片呈现时间戳"
    end_timestamp_column = "图片结束时间戳"

    def parse_task_config(self, row: ExcelRow) -> dict[str, Any]:
        mapping = {**VIEWING_CONFIG_COLUMNS, "image_duration_ms": "图片呈现时间 ms"}
        return task_config_from_row(row, mapping)

    def parse_trial(self, context: AssessmentContext, row: ExcelRow, trial_index: int) -> dict[str, Any]:
        stimulus_images: dict[str, Any] | None = None
        image_flags: list[str] = []
        if self.raw_image_enabled():
            image, image_flags = self.image_reference(context, row, "图片名称", trial_index)
            stimulus_images = {"image": image}
        stimulus = {
            "image_valence": clean_scalar(row.get("图片类型")),
            "stimulus_media_used_as_model_input": self.raw_image_enabled(),
        }
        if not self.keep_image_labels():
            stimulus.pop("image_valence", None)
        return self.make_trial(
            context,
            row,
            trial_index,
            stimulus,
            extra_flags=image_flags or None,
            stimulus_images=stimulus_images,
        )
