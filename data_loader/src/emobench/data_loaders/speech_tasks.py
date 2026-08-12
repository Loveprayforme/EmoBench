"""Loaders for reading, emotional QA, and speech baseline tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BaseTaskLoader, compact
from .discovery import AssessmentContext
from .excel import ExcelRow
from .utils import clean_scalar, integer, resolve_referenced_file, task_config_from_row


SPEECH_CONFIG_COLUMNS = {
    "break_every_n_trials": "休息频率（每X次）",
    "break_duration_seconds": "休息时间 s",
    "no_voice_prompt_seconds": "无人声提示时长 s",
    "no_voice_termination_seconds": "无人声结束时长 s",
}


class SpeechTaskLoader(BaseTaskLoader):
    """Shared audio processing and optional patient-video alignment."""

    transcription_enabled_for_task = True
    include_video = True

    def parse_task_config(self, row: ExcelRow) -> dict[str, Any]:
        return task_config_from_row(row, SPEECH_CONFIG_COLUMNS)

    def stimulus(self, row: ExcelRow) -> dict[str, Any]:
        raise NotImplementedError

    def parse_trial(self, context: AssessmentContext, row: ExcelRow, trial_index: int) -> dict[str, Any]:
        """Attach table text, ASR, eGeMAPS, and optional reaction video."""

        audio_file, audio_exists = resolve_referenced_file(context.directory, row.get("录音文件名"))
        self.report(
            f"[{self.task_type}] assessment={context.assessment_number} "
            f"trial={trial_index} speech_processing=start"
        )
        flags: list[str] = []
        processing_audio = audio_file
        vad_trimmed = False
        public_audio_path: str | None = None
        duration_ms = integer(row.get("录音时长 ms"))
        trim: dict[str, Any] = {
            "applied": False,
            "detector": "silero-vad",
            "speech_start_ms": None,
            "speech_end_ms": None,
        }
        if audio_exists and audio_file is not None:
            if self.audio_materializer is None:
                flags.append("audio_materializer_unavailable")
            else:
                try:
                    materialized = self.audio_materializer.materialize(
                        Path(audio_file), context, trial_index
                    )
                    processing_audio = materialized.processing_path
                    public_audio_path = materialized.relative_path
                    duration_ms = materialized.duration_ms
                    trim = materialized.trim
                    vad_trimmed = bool(materialized.trim["applied"])
                    flags.extend(materialized.quality_flags)
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    flags.append(f"audio_trim_failed:{type(exc).__name__}")

        transcription, acoustics = self.speech_processor.process(
            processing_audio,
            transcription_enabled_for_task=self.transcription_enabled_for_task,
            vad_trimmed=vad_trimmed,
        )
        self.report(
            f"[{self.task_type}] assessment={context.assessment_number} "
            f"trial={trial_index} transcription={transcription['status']} "
            f"acoustic_features={acoustics['status']}"
        )
        if transcription["status"] == "failed":
            self.report(
                f"[{self.task_type}] transcription_error="
                f"{transcription.get('error_type')}: "
                f"{transcription.get('error_message')}"
            )
        if not audio_exists:
            flags.append("missing_audio")
        if transcription["status"] == "failed" and "transcription_failed" not in flags:
            flags.append("transcription_failed")
        if acoustics["status"] == "failed" and "acoustic_features_failed" not in flags:
            flags.append("acoustic_features_failed")

        # Keep transcript and the complete standardized feature set under audio;
        # downstream prompt construction decides which features to expose.
        trial: dict[str, Any] = {
            **self.trial_identity(context, row, trial_index),
            "modalities": {
                "text": self.stimulus(row),
                "audio": {
                    "path": public_audio_path,
                    "mime_type": "audio/wav" if public_audio_path is not None else None,
                    "duration_ms": duration_ms,
                    "trim": trim,
                    "transcription": transcription,
                    "acoustic_features": acoustics,
                },
            },
            "load_status": "partial" if flags else "valid",
            "quality_flags": flags,
        }
        if self.include_video:
            video, video_flags = self.video_reference(
                context,
                row,
                filename_column="视频文件名",
                source_start_column="录制开始时间戳",
                source_end_column="录制结束时间戳",
                clip_start_timepoint_column="点击开始录音时间点",
                clip_end_timepoint_column="点击结束录音时间点",
                clip_start_timestamp_column="录音开始时间戳",
                clip_end_timestamp_column="录音结束时间戳",
                trial_index=trial_index,
            )
            trial["modalities"]["video"] = video
            trial["quality_flags"].extend(video_flags)
            if video_flags:
                trial["load_status"] = "partial"
        return trial


class WordReadingLoader(SpeechTaskLoader):
    """Parse ordered word lists and their recorded reading responses."""

    task_type = "word_reading"

    def stimulus(self, row: ExcelRow) -> dict[str, Any]:
        words = compact([row.get(f"词语{index}") for index in range(1, 10)])
        return {
            "words": words,
            "word_count": len(words),
            "word_group_type": clean_scalar(row.get("词组类型")),
            "trial_label": clean_scalar(row.get("试次标注")),
        }


class PassageReadingLoader(SpeechTaskLoader):
    """Parse a prescribed passage and the participant's recorded reading."""

    task_type = "passage_reading"

    def stimulus(self, row: ExcelRow) -> dict[str, Any]:
        return {
            "paragraph": clean_scalar(row.get("段落")),
            "paragraph_type": clean_scalar(row.get("段落类型")),
            "trial_label": clean_scalar(row.get("试次标注")),
        }


class EmotionalQALoader(SpeechTaskLoader):
    """Parse emotional questions and securely retain free-response transcripts."""

    task_type = "emotional_qa"

    def stimulus(self, row: ExcelRow) -> dict[str, Any]:
        return {
            "question": clean_scalar(row.get("问题")),
            "question_type": clean_scalar(row.get("问题类型")),
            "trial_label": clean_scalar(row.get("试次标注")),
        }


class SpeechBaselineLoader(SpeechTaskLoader):
    """Extract baseline acoustics without video or default ASR transcription."""

    task_type = "speech_baseline"
    include_video = False

    def stimulus(self, row: ExcelRow) -> dict[str, Any]:
        return {
            "instruction": clean_scalar(row.get("说明")),
            "syllable_name": clean_scalar(row.get("音节名称")),
            "syllable_type": clean_scalar(row.get("音节类型")),
            "planned_collection_duration_seconds": clean_scalar(
                row.get("语音采集时长 s")
            ),
        }
