"""Patient-level orchestration and deterministic JSON writing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .config import AppConfig
from .data_loaders.discovery import (
    discover_assessments,
    find_patient_directory,
    parse_patient_directory,
)
from .data_loaders.image import ImageMaterializer
from .data_loaders.audio import AudioMaterializer
from .data_loaders.registry import TASK_DIRECTORY_TO_TYPE, build_loader
from .data_loaders.speech_processing import SpeechProcessor
from .data_loaders.media import VideoMaterializer


class PatientLoaderPipeline:
    """Build one JSON file per patient and task, merging assessment trials."""

    def __init__(
        self,
        config: AppConfig,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.progress = progress
        self.speech_processor = SpeechProcessor(config.speech, progress=progress)
        self.video_materializer = VideoMaterializer(config.paths.output_root)
        self.image_materializer = ImageMaterializer(config.paths.output_root)
        self.audio_materializer = AudioMaterializer(config.paths.output_root)

    def report(self, message: str) -> None:
        if self.progress is not None:
            self.progress(message)

    def load_patient(self, patient_identifier: str) -> list[Path]:
        """Process one exact patient folder name or unique patient code."""

        patient_directory = find_patient_directory(
            self.config.paths.data_root, patient_identifier
        )
        return self._load_patient_directory(patient_directory)

    def load_patients(self) -> list[Path]:
        """Process every valid patient directory under ``data_root``."""

        root = self.config.paths.data_root
        if not root.is_dir():
            raise ValueError(f"原始数据根目录不存在: {root}")
        patient_directories: list[Path] = []
        for directory in sorted(path for path in root.iterdir() if path.is_dir()):
            try:
                parse_patient_directory(directory)
            except ValueError:
                continue
            patient_directories.append(directory)
        if not patient_directories:
            raise ValueError(f"data_root 下没有符合命名规则的患者目录: {root}")

        written: list[Path] = []
        for index, patient_directory in enumerate(patient_directories, start=1):
            self.report(
                f"[patient] {index}/{len(patient_directories)} "
                f"directory={patient_directory.name} start"
            )
            written.extend(self._load_patient_directory(patient_directory))
        return written

    def _load_patient_directory(self, patient_directory: Path) -> list[Path]:
        """Process one already-resolved patient directory."""

        patient = parse_patient_directory(patient_directory)
        written: list[Path] = []

        # Keep a stable output contract even when this patient has no trials for
        # one of the exported modalities.
        for category in ("media", "image", "audio", "json"):
            (self.config.paths.output_root / category / patient.patient_id).mkdir(
                parents=True,
                exist_ok=True,
            )

        for task_directory_name, task_type in TASK_DIRECTORY_TO_TYPE.items():
            contexts = discover_assessments(
                patient,
                task_directory_name=task_directory_name,
                task_type=task_type,
            )
            if not contexts:
                continue
            self.report(f"[task] {task_type} assessments={len(contexts)} start")
            loader = build_loader(
                task_type,
                self.speech_processor,
                self.video_materializer,
                progress=self.progress,
                image_materializer=self.image_materializer,
                audio_materializer=self.audio_materializer,
                image_output_mode=self.config.image.output_mode,
            )
            loaded = []
            for context in contexts:
                self.report(
                    f"[assessment] task={task_type} number={context.assessment_number} start"
                )
                loaded.append(loader.load_assessment(context))
            document = self._merge(patient_directory, patient.patient_id, patient.patient_uid, task_type, loaded)
            output_path = (
                self.config.paths.output_root
                / "json"
                / patient.patient_id
                / f"{task_type}.json"
            )
            self._write_json(output_path, document)
            written.append(output_path)
            self.report(f"[task] {task_type} written={output_path}")
        return written

    def _merge(
        self,
        patient_directory: Path,
        patient_id: str,
        patient_uid: str,
        task_type: str,
        loaded: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Assemble the public per-patient/per-task JSON contract.

        Each assessment becomes one task instance. Trials never cross assessment
        boundaries even though all instances are stored in the same task file.
        """

        task_instances = [
            {
                "task_instance_id": item["assessment"]["assessment_id"],
                "task_name": task_type,
                "session_id": item["assessment"]["assessment_timestamp"],
                "assessment_index": item["assessment"]["assessment_number"],
                "task_config": item["task_config"],
                "trials": item["trials"],
            }
            for item in loaded
        ]
        trials = [trial for item in loaded for trial in item["trials"]]
        issues = [
            {"assessment_id": item["assessment"]["assessment_id"], **issue}
            for item in loaded
            for issue in item["quality_issues"]
        ]
        status_counts = {"valid": 0, "partial": 0, "invalid": 0}
        for trial in trials:
            status = str(trial.get("load_status", "invalid"))
            status_counts[status] = status_counts.get(status, 0) + 1

        return {
            "schema_version": "1.0.0",
            "subject_id": patient_id,
            "subject_uid": patient_uid,
            "tasks": {task_type: task_instances},
            "summary": {
                "assessment_count": len(task_instances),
                "trial_count": len(trials),
                "valid_trials": status_counts.get("valid", 0),
                "partial_trials": status_counts.get("partial", 0),
                "invalid_trials": status_counts.get("invalid", 0),
            },
            "quality_issues": issues,
        }

    def _write_json(self, path: Path, document: dict[str, Any]) -> None:
        """Atomically replace a task result so reruns never duplicate trials."""

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(
                document,
                stream,
                ensure_ascii=self.config.output.ensure_ascii,
                indent=self.config.output.indent,
            )
            stream.write("\n")
        temporary.replace(path)
