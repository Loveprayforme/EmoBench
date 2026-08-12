"""Filesystem discovery for patient, task, assessment, and XLSX directories."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PatientContext:
    """Identifiers parsed from a patient folder name."""

    patient_id: str
    patient_uid: str
    directory: Path


@dataclass(frozen=True)
class AssessmentContext:
    """One task assessment and its sole XLSX source."""

    patient: PatientContext
    task_directory_name: str
    task_type: str
    assessment_id: str
    assessment_number: int
    assessment_timestamp: str
    directory: Path
    table_path: Path


def parse_patient_directory(directory: Path) -> PatientContext:
    """Split a patient folder at its final dash; prefixes are intentionally unrestricted."""

    try:
        patient_id, patient_uid = directory.name.rsplit("-", 1)
    except ValueError as exc:
        raise ValueError(f"患者目录名称不符合 '<患者编号>-<长ID>': {directory.name}") from exc
    if not patient_id or not patient_uid.isdigit():
        raise ValueError(f"患者目录名称无效: {directory.name}")
    return PatientContext(patient_id=patient_id, patient_uid=patient_uid, directory=directory)


def discover_assessments(
    patient: PatientContext,
    task_directory_name: str,
    task_type: str,
) -> list[AssessmentContext]:
    """Discover assessments and require exactly one XLSX file in each assessment."""

    task_directory = patient.directory / task_directory_name
    if not task_directory.is_dir():
        return []

    pattern = re.compile(
        rf"^{re.escape(task_directory_name)}-"
        rf"(?P<patient>.+?)-第(?P<number>\d+)次测评-"
        rf"(?P<uid>\d+)-(?P<timestamp>\d{{14}})$"
    )
    discovered: list[AssessmentContext] = []
    for directory in sorted(path for path in task_directory.iterdir() if path.is_dir()):
        match = pattern.match(directory.name)
        if match is None:
            continue
        if match.group("patient") != patient.patient_id or match.group("uid") != patient.patient_uid:
            raise ValueError(f"测评目录与患者目录标识不一致: {directory}")
        tables = sorted(
            path for path in directory.glob("*.xlsx") if not path.name.startswith("~$")
        )
        if len(tables) != 1:
            raise ValueError(f"测评目录必须且只能包含一个 XLSX: {directory}，实际 {len(tables)} 个")
        assessment_number = int(match.group("number"))
        timestamp = match.group("timestamp")
        expected_table_stem = (
            f"{task_directory_name}-{patient.patient_id}-测评数据-"
            f"{patient.patient_uid}-{timestamp}"
        )
        if tables[0].stem != expected_table_stem:
            raise ValueError(
                f"表格名称与任务、患者或测评时间不一致: {tables[0].name}; "
                f"期望 {expected_table_stem}.xlsx"
            )
        discovered.append(
            AssessmentContext(
                patient=patient,
                task_directory_name=task_directory_name,
                task_type=task_type,
                assessment_id=directory.name,
                assessment_number=assessment_number,
                assessment_timestamp=timestamp,
                directory=directory,
                table_path=tables[0],
            )
        )
    return sorted(
        discovered,
        key=lambda item: (item.assessment_timestamp, item.assessment_number, item.assessment_id),
    )


def find_patient_directory(data_root: Path, identifier: str) -> Path:
    """Resolve either an exact folder name or a unique patient-code prefix."""

    # For one-patient smoke tests, data_root may point directly at that patient's
    # folder instead of its parent collection directory.
    if data_root.is_dir() and (
        data_root.name == identifier or data_root.name.startswith(f"{identifier}-")
    ):
        return data_root
    exact = data_root / identifier
    if exact.is_dir():
        return exact
    matches = sorted(
        path
        for path in data_root.iterdir()
        if path.is_dir() and path.name.startswith(f"{identifier}-")
    )
    if len(matches) != 1:
        raise ValueError(f"患者标识 {identifier!r} 匹配到 {len(matches)} 个目录。")
    return matches[0]
