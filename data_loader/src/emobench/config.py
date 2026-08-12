"""Configuration loading for the EmoBench data-loader pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PathConfig:
    """Filesystem roots supplied by the project operator."""

    data_root: Path
    output_root: Path


@dataclass(frozen=True)
class SpeechConfig:
    """Optional speech transcription and acoustic feature settings."""

    enabled: bool = False
    transcription_enabled: bool = True
    acoustic_features_enabled: bool = True
    transcription_model: str = "small"
    language: str = "zh"
    beam_size: int = 1
    vad_filter: bool = True
    device: str = "auto"
    compute_type: str = "default"
    model_cache_directory: Path | None = None
    opensmile_feature_set: str = "eGeMAPSv02"
    opensmile_feature_level: str = "Functionals"


@dataclass(frozen=True)
class ImageConfig:
    """Optional raw stimulus image export settings."""

    output_mode: str = "label"


@dataclass(frozen=True)
class OutputConfig:
    """JSON rendering options."""

    indent: int = 2
    ensure_ascii: bool = False


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    paths: PathConfig
    speech: SpeechConfig
    output: OutputConfig
    image: ImageConfig = field(default_factory=ImageConfig)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"配置项 {name!r} 必须是映射。")
    return value


def load_config(path: str | Path) -> AppConfig:
    """Load and validate a YAML configuration file."""

    # Imported lazily so programmatic tests can construct AppConfig without
    # requiring the YAML parser at module import time.
    import yaml

    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream) or {}
    except yaml.YAMLError as exc:
        raise ValueError(
            f"无法解析 YAML 配置 {config_path}。Windows 路径请使用单引号 "
            "（例如 'D:\\data\\raw'）或把反斜杠改为正斜杠。"
        ) from exc

    paths = _mapping(raw.get("paths"), "paths")
    speech = _mapping(raw.get("speech", {}), "speech")
    image = _mapping(raw.get("image", {}), "image")
    output = _mapping(raw.get("output", {}), "output")

    image_mode = str(image.get("output_mode", "label")).strip().lower()
    if image_mode not in {"label", "raw", "both"}:
        raise ValueError("image.output_mode 必须是 label、raw 或 both。")

    cache = speech.get("model_cache_directory")
    cache_path: Path | None = None
    if cache:
        cache_path = Path(str(cache))
        if not cache_path.is_absolute():
            # Relative cache paths are anchored to the YAML file, not whichever
            # working directory happened to launch the CLI.
            cache_path = (config_path.parent / cache_path).resolve()
    return AppConfig(
        paths=PathConfig(
            data_root=Path(str(paths["data_root"])),
            output_root=Path(str(paths["output_root"])),
        ),
        speech=SpeechConfig(
            enabled=bool(speech.get("enabled", False)),
            transcription_enabled=bool(speech.get("transcription_enabled", True)),
            acoustic_features_enabled=bool(
                speech.get("acoustic_features_enabled", True)
            ),
            transcription_model=str(speech.get("transcription_model", "small")),
            language=str(speech.get("language", "zh")),
            beam_size=int(speech.get("beam_size", 1)),
            vad_filter=bool(speech.get("vad_filter", True)),
            device=str(speech.get("device", "auto")),
            compute_type=str(speech.get("compute_type", "default")),
            model_cache_directory=cache_path,
            opensmile_feature_set=str(
                speech.get("opensmile_feature_set", "eGeMAPSv02")
            ),
            opensmile_feature_level=str(
                speech.get("opensmile_feature_level", "Functionals")
            ),
        ),
        output=OutputConfig(
            indent=int(output.get("indent", 2)),
            ensure_ascii=bool(output.get("ensure_ascii", False)),
        ),
        image=ImageConfig(output_mode=image_mode),
    )
