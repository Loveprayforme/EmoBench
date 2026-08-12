"""Loaders for the four timestamp-aligned behavioral tasks."""

from __future__ import annotations

from typing import Any

from .base import BaseTaskLoader
from .discovery import AssessmentContext
from .excel import ExcelRow
from .utils import (
    accuracy_label,
    clean_scalar,
    integer,
    number,
    parse_correctness,
    response_status,
    task_config_from_row,
)


COMMON_CONFIG_COLUMNS = {
    "break_every_n_trials": "休息频率（每X次）",
    "break_duration_seconds": "休息时间 s",
    "fixation_duration_ms": "“+”时间 ms",
    "image_duration_ms": "图片呈现时间 ms",
    "blank_duration_ms": "空屏时间 ms",
}


class BehavioralLoader(BaseTaskLoader):
    """Shared mechanics for tasks ending at the participant's click."""

    event_mapping: dict[str, str]
    clip_start_timepoint_column: str = "图片出现时间点"
    clip_start_timestamp_column: str = "图片出现时间戳"

    def parse_task_config(self, row: ExcelRow) -> dict[str, Any]:
        return task_config_from_row(row, COMMON_CONFIG_COLUMNS)

    def behavior(self, row: ExcelRow) -> dict[str, Any]:
        # Preserve the exported value (including a possible fractional ms) rather
        # than deriving or rounding a reaction time from timestamps.
        reaction_time = number(row.get("反应时间 ms"))
        correctness = parse_correctness(row.get("正确/错误"))
        return {
            "expected_key": clean_scalar(row.get("正确按键预设")),
            "is_correct": correctness,
            # The exported reaction time is authoritative and is never recomputed.
            "reaction_time_ms": reaction_time,
            "response_status": response_status(reaction_time, correctness),
        }

    def patient_video(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        trial_index: int,
    ) -> tuple[dict[str, Any], list[str]]:
        return self.video_reference(
            context,
            row,
            filename_column="视频文件",
            source_start_column="视频开始时间戳",
            source_end_column="视频结束时间戳",
            clip_start_timepoint_column=self.clip_start_timepoint_column,
            clip_end_timepoint_column="点击按键时间点",
            clip_start_timestamp_column=self.clip_start_timestamp_column,
            clip_end_timestamp_column="点击按键时间戳",
            trial_index=trial_index,
        )

    def make_trial(
        self,
        context: AssessmentContext,
        row: ExcelRow,
        trial_index: int,
        stimulus: dict[str, Any],
        extra_flags: list[str] | None = None,
        stimulus_images: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the reference `modalities` shape for one behavioral trial."""

        video, flags = self.patient_video(context, row, trial_index)
        behavior = self.behavior(row)
        # Reaction time is copied from the XLSX and is deliberately not derived
        # from event timestamps, preserving the acquisition system's value.
        text = {
            **stimulus,
            "reaction_time_ms": behavior["reaction_time_ms"],
            "response_accuracy": accuracy_label(behavior["is_correct"]),
        }
        if extra_flags:
            flags.extend(extra_flags)
        modalities: dict[str, Any] = {"text": text, "video": video}
        if stimulus_images is not None and self.raw_image_enabled():
            modalities["image"] = stimulus_images
        return {
            **self.trial_identity(context, row, trial_index),
            "modalities": modalities,
            "load_status": "partial" if flags else "valid",
            "quality_flags": flags,
        }


class EmotionalOddballLoader(BehavioralLoader):
    """Parse one emotional Oddball assessment."""

    task_type = "emotional_oddball"
    event_mapping = {
        "image_onset_timepoint_ms": "图片出现时间点",
        "image_onset_epoch_ms": "图片出现时间戳",
        "secondary_image_onset_timepoint_ms": "半透明图片出现时间点",
        "secondary_image_onset_epoch_ms": "半透明图片出现时间戳",
        "key_prompt_onset_timepoint_ms": "按键呈现时间点",
        "key_prompt_onset_epoch_ms": "按键呈现时间戳",
        "response_timepoint_ms": "点击按键时间点",
        "response_epoch_ms": "点击按键时间戳",
    }

    def parse_trial(self, context: AssessmentContext, row: ExcelRow, trial_index: int) -> dict[str, Any]:
        stimulus_images: dict[str, Any] | None = None
        image_flags: list[str] = []
        if self.raw_image_enabled():
            image, image_flags = self.image_reference(context, row, "图片名称", trial_index)
            stimulus_images = {"image": image}
        stimulus = {
            "image_valence": clean_scalar(row.get("图片类型")),
            "trial_label": clean_scalar(row.get("试次标注")),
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


class DotProbeLoader(BehavioralLoader):
    """Parse a dot-probe trial with two image labels and one probe position."""

    task_type = "dot_probe"
    event_mapping = {
        "image_onset_timepoint_ms": "图片出现时间点",
        "image_onset_epoch_ms": "图片出现时间戳",
        "probe_onset_timepoint_ms": "*出现时间点",
        "probe_onset_epoch_ms": "*出现时间戳",
        "key_prompt_onset_timepoint_ms": "按键呈现时间点",
        "key_prompt_onset_epoch_ms": "按键呈现时间戳",
        "response_timepoint_ms": "点击按键时间点",
        "response_epoch_ms": "点击按键时间戳",
    }

    def parse_trial(self, context: AssessmentContext, row: ExcelRow, trial_index: int) -> dict[str, Any]:
        stimulus_images: dict[str, Any] | None = None
        image_flags: list[str] = []
        if self.raw_image_enabled():
            image_1, flags_1 = self.image_reference(
                context, row, "图片名称1", trial_index, slot_name="image_1"
            )
            image_2, flags_2 = self.image_reference(
                context, row, "图片名称2", trial_index, slot_name="image_2"
            )
            stimulus_images = {"image_1": image_1, "image_2": image_2}
            image_flags.extend(flags_1)
            image_flags.extend(flags_2)
        stimulus = {
            "image_1": {
                "image_valence": clean_scalar(row.get("图片类型1")),
                "position": clean_scalar(row.get("图片位置1")),
            },
            "image_2": {
                "image_valence": clean_scalar(row.get("图片类型2")),
                "position": clean_scalar(row.get("图片位置2")),
            },
            "probe_position": clean_scalar(row.get("*位置")),
            "trial_label": clean_scalar(row.get("试次标注")),
        }
        if not self.keep_image_labels():
            stimulus["image_1"].pop("image_valence", None)
            stimulus["image_2"].pop("image_valence", None)
        return self.make_trial(
            context,
            row,
            trial_index,
            stimulus,
            extra_flags=image_flags or None,
            stimulus_images=stimulus_images,
        )


class EmotionalStroopLoader(BehavioralLoader):
    """Parse image-emotion judgments with congruent or conflicting words."""

    task_type = "emotional_stroop"
    event_mapping = {
        "image_onset_timepoint_ms": "图片出现时间点",
        "image_onset_epoch_ms": "图片出现时间戳",
        "word_onset_timepoint_ms": "文字出现时间点",
        "word_onset_epoch_ms": "文字出现时间戳",
        "key_prompt_onset_timepoint_ms": "按键呈现时间点",
        "key_prompt_onset_epoch_ms": "按键呈现时间戳",
        "response_timepoint_ms": "点击按键时间点",
        "response_epoch_ms": "点击按键时间戳",
    }

    def parse_trial(self, context: AssessmentContext, row: ExcelRow, trial_index: int) -> dict[str, Any]:
        stimulus_images: dict[str, Any] | None = None
        image_flags: list[str] = []
        if self.raw_image_enabled():
            image, image_flags = self.image_reference(context, row, "图片名称", trial_index)
            stimulus_images = {"image": image}
        stimulus = {
            "image_valence": clean_scalar(row.get("图片类型")),
            "word": clean_scalar(row.get("文字")),
            "word_valence": clean_scalar(row.get("文字类型")),
            "trial_label": clean_scalar(row.get("试次标注")),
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


class EmotionalLetterSearchLoader(BehavioralLoader):
    """Parse emotional letter-search trials and their cognitive-load labels."""

    task_type = "emotional_letter_search"
    event_mapping = {
        "image_onset_timepoint_ms": "图片出现时间点",
        "image_onset_epoch_ms": "图片出现时间戳",
        "letter_onset_timepoint_ms": "字母出现时间点",
        "letter_onset_epoch_ms": "字母出现时间戳",
        "key_prompt_onset_timepoint_ms": "按键呈现时间点",
        "key_prompt_onset_epoch_ms": "按键呈现时间戳",
        "response_timepoint_ms": "点击按键时间点",
        "response_epoch_ms": "点击按键时间戳",
    }

    def parse_trial(self, context: AssessmentContext, row: ExcelRow, trial_index: int) -> dict[str, Any]:
        stimulus_images: dict[str, Any] | None = None
        image_flags: list[str] = []
        if self.raw_image_enabled():
            image, image_flags = self.image_reference(context, row, "图片名称", trial_index)
            stimulus_images = {"image": image}
        stimulus = {
            "image_valence": clean_scalar(row.get("图片类型")),
            "letter": clean_scalar(row.get("字母")),
            "letter_type": clean_scalar(row.get("字母类型")),
            "letter_position": clean_scalar(row.get("字母位置")),
            "load_category": clean_scalar(row.get("负荷分类")),
            "trial_label": clean_scalar(row.get("试次标注")),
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
