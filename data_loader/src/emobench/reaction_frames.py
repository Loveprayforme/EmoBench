"""Offline extraction and auditable QC for patient-reaction video frames."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable

from .task_prompting import TASK_IDS


QC_REJECTION_REASONS = {
    "additional_person",
    "target_absent",
    "target_occluded",
    "identity_uncertain",
    "blurred",
    "black_frame",
    "camera_failure",
}


@dataclass(frozen=True)
class ReactionFrameConfig:
    """Shared settings for the optional offline-frame evaluation path."""

    enabled: bool = False
    structured_input_root: Path | None = None
    candidate_fps: float = 1.0
    image_format: str = "jpg"
    jpeg_quality: int = 90
    max_long_edge: int = 1024
    selection_strategy: str = "uniform"
    max_frames_per_trial: int = 4
    max_frames_per_task: int = 160
    qc_mode: str = "required"
    contamination_policy: str = "manual_manifest"
    cache_root: Path | None = None
    overwrite: bool = False
    require_config_match: bool = True
    server_root: Path | None = None
    vllm_image_limit: int = 300
    on_limit_exceeded: str = "error"


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"配置项 {name!r} 必须是映射。")
    return value


def _anchored_path(config_path: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else (config_path.parent / path).resolve()


def load_reaction_frame_config(
    path: str | Path,
    *,
    structured_input_root: Path | None = None,
) -> ReactionFrameConfig:
    """Load and validate the shared offline reaction-frame configuration."""

    import yaml

    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    paths = _mapping(raw.get("paths", {}), "paths")
    settings = _mapping(raw.get("reaction_frames", {}), "reaction_frames")
    selection = _mapping(settings.get("selection", {}), "reaction_frames.selection")
    quality = _mapping(settings.get("quality_control", {}), "reaction_frames.quality_control")
    cache = _mapping(settings.get("cache", {}), "reaction_frames.cache")
    limits = _mapping(settings.get("limits", {}), "reaction_frames.limits")

    configured_root = paths.get("structured_input_root")
    root = structured_input_root.resolve() if structured_input_root is not None else None
    if root is None:
        if configured_root in (None, ""):
            raise ValueError("paths.structured_input_root 不能为空。")
        root = _anchored_path(config_path, configured_root)
    cache_raw = cache.get("root")
    cache_root = (
        _anchored_path(config_path, cache_raw)
        if cache_raw not in (None, "")
        else (root / "reaction_frames").resolve()
    )
    server_raw = cache.get("server_root")
    server_root = None if server_raw in (None, "") else Path(str(server_raw))
    if server_root is not None and not server_root.is_absolute():
        raise ValueError("reaction_frames.cache.server_root 必须是服务器绝对路径或 null。")

    image_format = str(settings.get("image_format", "jpg")).strip().lower()
    if image_format == "jpeg":
        image_format = "jpg"
    qc_mode = str(quality.get("mode", "required")).strip().lower()
    strategy = str(selection.get("strategy", "uniform")).strip().lower()
    on_limit = str(limits.get("on_limit_exceeded", "error")).strip().lower()
    config = ReactionFrameConfig(
        enabled=bool(settings.get("enabled", False)),
        structured_input_root=root,
        candidate_fps=float(settings.get("candidate_fps", 1.0)),
        image_format=image_format,
        jpeg_quality=int(settings.get("jpeg_quality", 90)),
        max_long_edge=int(settings.get("max_long_edge", 1024)),
        selection_strategy=strategy,
        max_frames_per_trial=int(selection.get("max_frames_per_trial", 4)),
        max_frames_per_task=int(selection.get("max_frames_per_task", 160)),
        qc_mode=qc_mode,
        contamination_policy=str(quality.get("contamination_policy", "manual_manifest")),
        cache_root=cache_root,
        overwrite=bool(cache.get("overwrite", False)),
        require_config_match=bool(cache.get("require_config_match", True)),
        server_root=server_root,
        vllm_image_limit=int(limits.get("vllm_image_limit", 300)),
        on_limit_exceeded=on_limit,
    )
    if config.candidate_fps <= 0:
        raise ValueError("reaction_frames.candidate_fps 必须大于0。")
    if config.image_format not in {"jpg", "png"}:
        raise ValueError("reaction_frames.image_format 必须是 jpg 或 png。")
    if not 1 <= config.jpeg_quality <= 100 or config.max_long_edge <= 0:
        raise ValueError("reaction_frames图像质量参数无效。")
    if config.selection_strategy != "uniform":
        raise ValueError("当前只支持 reaction_frames.selection.strategy=uniform。")
    if config.max_frames_per_trial <= 0 or config.max_frames_per_task <= 0:
        raise ValueError("reaction_frames帧数上限必须为正整数。")
    if config.qc_mode not in {"none", "optional", "required"}:
        raise ValueError("reaction_frames.quality_control.mode 必须是 none、optional 或 required。")
    if config.contamination_policy != "manual_manifest":
        raise ValueError("当前只支持 contamination_policy=manual_manifest。")
    if config.vllm_image_limit <= 0 or config.on_limit_exceeded != "error":
        raise ValueError("图片上限必须为正整数，且当前只支持 on_limit_exceeded=error。")
    return config


def extraction_settings(config: ReactionFrameConfig) -> dict[str, Any]:
    """Return the settings that define the deterministic frame cache."""

    return {
        "candidate_fps": config.candidate_fps,
        "image_format": config.image_format,
        "jpeg_quality": config.jpeg_quality,
        "max_long_edge": config.max_long_edge,
    }


def extraction_config_sha256(config: ReactionFrameConfig) -> str:
    encoded = json.dumps(
        extraction_settings(config), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=4096)
def _cached_file_sha256(path_text: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns
    return file_sha256(Path(path_text))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取离线帧清单: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"离线帧清单必须是JSON对象: {path}")
    return value


def _video_output_directory(relative_media_path: str, config: ReactionFrameConfig) -> Path:
    if config.cache_root is None:
        raise ValueError("reaction_frames.cache.root 未配置。")
    relative = Path(relative_media_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"患者反应视频相对路径无效: {relative_media_path}")
    output = (config.cache_root / relative.parent).resolve()
    try:
        output.relative_to(config.cache_root.resolve())
    except ValueError as exc:
        raise ValueError(f"患者反应视频相对路径越出缓存目录: {relative_media_path}") from exc
    return output


def _save_frame(frame: Any, path: Path, config: ReactionFrameConfig) -> None:
    image = frame.to_image()
    if max(image.size) > config.max_long_edge:
        from PIL import Image

        image.thumbnail(
            (config.max_long_edge, config.max_long_edge), Image.Resampling.LANCZOS
        )
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    if config.image_format == "jpg":
        image.convert("RGB").save(
            temporary, format="JPEG", quality=config.jpeg_quality, optimize=True
        )
    else:
        image.save(temporary, format="PNG", optimize=True)
    temporary.replace(path)


def _qc_template(frames: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "frames": [
            {"file": item["file"], "accepted": None, "rejection_reason": None}
            for item in frames
        ],
    }


def _sync_qc_manifest(path: Path, frames: list[dict[str, Any]]) -> None:
    existing: dict[str, dict[str, Any]] = {}
    if path.is_file():
        raw = _read_json(path)
        raw_frames = raw.get("frames")
        if isinstance(raw_frames, list):
            existing = {
                str(item.get("file")): item
                for item in raw_frames
                if isinstance(item, dict) and item.get("file")
            }
    value = _qc_template(frames)
    for item in value["frames"]:
        previous = existing.get(item["file"])
        if previous is not None:
            item["accepted"] = previous.get("accepted")
            item["rejection_reason"] = previous.get("rejection_reason")
    _write_json(path, value)


def extract_video_frames(
    source: Path,
    relative_media_path: str,
    config: ReactionFrameConfig,
) -> dict[str, Any]:
    """Extract deterministic candidate frames for one trial video."""

    import av

    if not source.is_file():
        raise ValueError(f"患者反应视频不存在: {source}")
    output_directory = _video_output_directory(relative_media_path, config)
    manifest_path = output_directory / "extraction_manifest.json"
    qc_path = output_directory / "qc_manifest.json"
    source_hash = file_sha256(source)
    config_hash = extraction_config_sha256(config)

    if manifest_path.is_file() and not config.overwrite:
        manifest = _read_json(manifest_path)
        same_source = (
            manifest.get("source_sha256") == source_hash
            and manifest.get("source_size_bytes") == source.stat().st_size
        )
        same_config = manifest.get("extraction_config_sha256") == config_hash
        frame_entries = manifest.get("frames")
        complete = isinstance(frame_entries, list) and all(
            isinstance(item, dict)
            and item.get("file")
            and (output_directory / str(item["file"])).is_file()
            for item in frame_entries
        )
        if same_source and (same_config or not config.require_config_match) and complete:
            _sync_qc_manifest(qc_path, frame_entries)
            return {"status": "reused", "manifest": manifest_path, **manifest}
        raise ValueError(
            f"离线帧缓存与当前视频或抽帧配置不匹配: {manifest_path}；"
            "请在配置中设置 cache.overwrite=true 后重新准备。"
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    for old_frame in output_directory.glob("frame_*.jpg"):
        old_frame.unlink()
    for old_frame in output_directory.glob("frame_*.png"):
        old_frame.unlink()

    frames: list[dict[str, Any]] = []
    interval = 1.0 / config.candidate_fps
    next_sample_seconds = 0.0
    decoded_index = 0
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        fallback_fps = float(stream.average_rate) if stream.average_rate else 25.0
        for frame in container.decode(stream):
            timestamp_seconds = (
                float(frame.time)
                if frame.time is not None
                else decoded_index / fallback_fps
            )
            decoded_index += 1
            if timestamp_seconds + 1e-9 < next_sample_seconds:
                continue
            filename = f"frame_{len(frames) + 1:06d}.{config.image_format}"
            _save_frame(frame, output_directory / filename, config)
            frames.append(
                {
                    "file": filename,
                    "timestamp_ms": round(timestamp_seconds * 1000),
                    "decoded_frame_index": decoded_index - 1,
                }
            )
            while next_sample_seconds <= timestamp_seconds + 1e-9:
                next_sample_seconds += interval
    if not frames:
        raise ValueError(f"患者反应视频没有可解码帧: {source}")

    manifest = {
        "schema_version": "1.0.0",
        "source_relative_media_path": Path(relative_media_path).as_posix(),
        "source_size_bytes": source.stat().st_size,
        "source_sha256": source_hash,
        "extraction_config": extraction_settings(config),
        "extraction_config_sha256": config_hash,
        "candidate_frame_count": len(frames),
        "frames": frames,
    }
    _write_json(manifest_path, manifest)
    _write_json(qc_path, _qc_template(frames))
    return {"status": "extracted", "manifest": manifest_path, **manifest}


def _find_patient_directory(root: Path, identifier: str) -> Path:
    json_root = root / "json"
    exact = json_root / identifier
    candidates = [exact] if exact.is_dir() else sorted(
        path
        for path in json_root.iterdir()
        if path.is_dir() and path.name.startswith(identifier)
    )
    valid = [
        path
        for path in candidates
        if all((path / f"{task}.json").is_file() for task in TASK_IDS)
    ]
    if len(valid) != 1:
        raise ValueError(f"患者标识 {identifier!r} 匹配到 {len(valid)} 个完整患者目录。")
    return valid[0]


def discover_frame_patients(root: Path) -> list[str]:
    json_root = root / "json"
    if not json_root.is_dir():
        raise ValueError(f"structured_input_root/json不存在: {json_root}")
    return [
        path.name
        for path in sorted(json_root.iterdir())
        if path.is_dir()
        and all((path / f"{task}.json").is_file() for task in TASK_IDS)
    ]


def _iter_patient_videos(patient_directory: Path, root: Path) -> Iterable[dict[str, Any]]:
    media_root = (root / "media").resolve()
    for task_id in TASK_IDS:
        document = _read_json(patient_directory / f"{task_id}.json")
        tasks = document.get("tasks")
        instances = tasks.get(task_id) if isinstance(tasks, dict) else None
        if not isinstance(instances, list):
            raise ValueError(f"任务JSON缺少 tasks.{task_id}。")
        for instance in instances:
            if not isinstance(instance, dict):
                continue
            trials = instance.get("trials") if isinstance(instance.get("trials"), list) else []
            for trial in trials:
                if not isinstance(trial, dict):
                    continue
                modalities = trial.get("modalities") if isinstance(trial.get("modalities"), dict) else {}
                video = modalities.get("video")
                if not isinstance(video, dict) or not video.get("path"):
                    continue
                raw_path = Path(str(video["path"]))
                local_path = raw_path.resolve() if raw_path.is_absolute() else (root / raw_path).resolve()
                try:
                    relative = local_path.relative_to(media_root)
                except ValueError as exc:
                    raise ValueError(f"患者反应视频不在 structured_outputs/media 内: {video['path']}") from exc
                yield {
                    "task_id": task_id,
                    "trial_id": str(trial.get("trial_id", "")),
                    "source": local_path,
                    "relative_media_path": relative.as_posix(),
                }


def prepare_reaction_frames(
    config: ReactionFrameConfig,
    *,
    patient_identifier: str | None = None,
    all_patients: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Prepare candidate-frame caches for one or all structured patients."""

    root = config.structured_input_root
    if root is None or not root.is_dir():
        raise ValueError(f"structured_input_root不存在: {root}")
    if all_patients == (patient_identifier is not None):
        raise ValueError("必须且只能指定 patient_identifier 或 all_patients=true。")
    identifiers = discover_frame_patients(root) if all_patients else [str(patient_identifier)]
    stats = {"patient_count": 0, "video_count": 0, "extracted_count": 0, "reused_count": 0}
    for identifier in identifiers:
        patient_directory = _find_patient_directory(root, identifier)
        stats["patient_count"] += 1
        for record in _iter_patient_videos(patient_directory, root):
            if progress is not None:
                progress(
                    f"[reaction-frames] patient={patient_directory.name} "
                    f"task={record['task_id']} trial={record['trial_id']}"
                )
            result = extract_video_frames(
                record["source"], record["relative_media_path"], config
            )
            stats["video_count"] += 1
            stats[f"{result['status']}_count"] += 1
    return stats


def _uniform_select(items: list[Any], limit: int) -> list[Any]:
    if len(items) <= limit:
        return items
    if limit == 1:
        return [items[len(items) // 2]]
    indices = [round(index * (len(items) - 1) / (limit - 1)) for index in range(limit)]
    return [items[index] for index in indices]


def selected_frames_for_video(
    relative_media_path: str,
    config: ReactionFrameConfig,
    *,
    source: Path | None = None,
) -> list[dict[str, Any]]:
    """Validate extraction/QC manifests and return selected frames for one trial."""

    output_directory = _video_output_directory(relative_media_path, config)
    manifest_path = output_directory / "extraction_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"缺少离线抽帧缓存: {manifest_path}；请先运行 prepare-reaction-frames。"
        )
    manifest = _read_json(manifest_path)
    if (
        config.require_config_match
        and manifest.get("extraction_config_sha256") != extraction_config_sha256(config)
    ):
        raise ValueError(f"离线抽帧配置与缓存不匹配: {manifest_path}")
    if source is not None:
        if not source.is_file():
            raise ValueError(f"患者反应视频不存在: {source}")
        stat = source.stat()
        current_hash = _cached_file_sha256(
            str(source.resolve()), stat.st_size, stat.st_mtime_ns
        )
        if (
            manifest.get("source_relative_media_path") != Path(relative_media_path).as_posix()
            or manifest.get("source_size_bytes") != stat.st_size
            or manifest.get("source_sha256") != current_hash
        ):
            raise ValueError(f"离线帧缓存与当前患者反应视频不匹配: {manifest_path}")
    raw_frames = manifest.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError(f"离线抽帧清单没有候选帧: {manifest_path}")
    candidates = [item for item in raw_frames if isinstance(item, dict) and item.get("file")]
    decisions: dict[str, dict[str, Any]] = {}
    qc_path = output_directory / "qc_manifest.json"
    if config.qc_mode in {"optional", "required"}:
        if not qc_path.is_file() and config.qc_mode == "required":
            raise ValueError(f"缺少必需的离线帧QC清单: {qc_path}")
        if qc_path.is_file():
            qc = _read_json(qc_path)
            raw_decisions = qc.get("frames")
            if not isinstance(raw_decisions, list):
                raise ValueError(f"QC清单缺少frames数组: {qc_path}")
            decisions = {
                str(item.get("file")): item
                for item in raw_decisions
                if isinstance(item, dict) and item.get("file")
            }
            unknown_decisions = set(decisions) - {str(item["file"]) for item in candidates}
            if unknown_decisions:
                raise ValueError(
                    f"QC清单包含不属于当前候选帧的文件: {sorted(unknown_decisions)}"
                )

    accepted: list[dict[str, Any]] = []
    for frame in candidates:
        filename = str(frame["file"])
        decision = decisions.get(filename)
        if config.qc_mode == "required":
            if decision is None or not isinstance(decision.get("accepted"), bool):
                raise ValueError(f"QC尚未明确审核帧 {filename}: {qc_path}")
        if decision is not None and decision.get("accepted") is True:
            if decision.get("rejection_reason") not in (None, ""):
                raise ValueError(f"已接受帧 {filename} 不应设置 rejection_reason。")
        if decision is not None and decision.get("accepted") is False:
            reason = decision.get("rejection_reason")
            if reason not in QC_REJECTION_REASONS:
                raise ValueError(f"帧 {filename} 的 rejection_reason 无效: {reason}")
            continue
        local_path = output_directory / filename
        if not local_path.is_file():
            raise ValueError(f"离线反应帧文件不存在: {local_path}")
        accepted.append({**frame, "local_path": local_path})
    if not accepted:
        raise ValueError(f"当前视频没有QC通过的患者反应帧: {qc_path}")
    return _uniform_select(accepted, config.max_frames_per_trial)


def cap_task_frames(frames: list[dict[str, Any]], config: ReactionFrameConfig) -> list[dict[str, Any]]:
    """Apply the deterministic task-level frame budget."""

    return _uniform_select(frames, config.max_frames_per_task)
