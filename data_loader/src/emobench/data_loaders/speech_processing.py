"""Optional, reusable speech transcription and acoustic feature extraction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

from emobench.config import SpeechConfig


class SpeechProcessor:
    """Lazily load speech dependencies so table-only parsing remains lightweight."""

    def __init__(
        self,
        config: SpeechConfig,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.progress = progress
        self._whisper_model: Any = None
        self._smile: Any = None

    def transcription_metadata(self, enabled_for_task: bool = True) -> dict[str, Any]:
        enabled = self.config.enabled and self.config.transcription_enabled and enabled_for_task
        return {
            "enabled": enabled,
            "backend": "faster-whisper",
            "model": self.config.transcription_model,
            "language": self.config.language,
            "beam_size": self.config.beam_size,
            "vad_filter": self.config.vad_filter,
        }

    def acoustic_metadata(self, *, vad_trimmed: bool = False) -> dict[str, Any]:
        return {
            "enabled": self.config.enabled and self.config.acoustic_features_enabled,
            "backend": "opensmile",
            "feature_set": self.config.opensmile_feature_set,
            "feature_level": self.config.opensmile_feature_level,
            "vad_trimmed": vad_trimmed,
        }

    def process(
        self,
        audio_path: str | None,
        *,
        transcription_enabled_for_task: bool,
        vad_trimmed: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Process one audio file; failures are returned as structured states."""

        transcription = self._transcribe(audio_path, transcription_enabled_for_task)
        acoustics = self._extract_acoustics(audio_path, vad_trimmed=vad_trimmed)
        return transcription, acoustics

    def prepare_transcription_model(self) -> Path | None:
        """Download/cache and load the configured ASR model without patient data."""

        if not self.config.enabled or not self.config.transcription_enabled:
            raise ValueError("语音转录未启用，请先设置 speech.enabled=true。")
        self._load_whisper_model()
        return self.config.model_cache_directory

    def _load_whisper_model(self) -> Any:
        """Load faster-whisper once and keep it for subsequent trials."""

        if self._whisper_model is None:
            if self.progress is not None:
                self.progress(
                    f"[speech] loading model={self.config.transcription_model} "
                    f"device={self.config.device}"
                )
            from faster_whisper import WhisperModel

            kwargs: dict[str, Any] = {
                "device": self.config.device,
                "compute_type": self.config.compute_type,
            }
            if self.config.model_cache_directory is not None:
                self.config.model_cache_directory.mkdir(parents=True, exist_ok=True)
                kwargs["download_root"] = str(self.config.model_cache_directory)
            self._whisper_model = WhisperModel(
                self.config.transcription_model,
                **kwargs,
            )
            if self.progress is not None:
                self.progress("[speech] model ready")
        return self._whisper_model

    def _transcribe(self, audio_path: str | None, enabled_for_task: bool) -> dict[str, Any]:
        metadata = self.transcription_metadata(enabled_for_task)
        if not metadata["enabled"]:
            return {**metadata, "status": "disabled", "text": None, "segments": [], "error_type": None, "error_message": None}
        if audio_path is None or not Path(audio_path).is_file():
            return {**metadata, "status": "failed", "text": None, "segments": [], "error_type": "missing_audio", "error_message": "Referenced audio file does not exist."}
        try:
            model = self._load_whisper_model()
            segments_iter, info = model.transcribe(
                audio_path,
                language=self.config.language,
                beam_size=self.config.beam_size,
                vad_filter=self.config.vad_filter,
            )
            segments = [
                {
                    "start_seconds": float(segment.start),
                    "end_seconds": float(segment.end),
                    "text": segment.text.strip(),
                }
                for segment in segments_iter
            ]
            return {
                **metadata,
                "status": "success",
                "language_probability": float(info.language_probability),
                "text": "".join(item["text"] for item in segments).strip(),
                "segments": segments,
                "error_type": None,
                "error_message": None,
            }
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            return {
                **metadata,
                "status": "failed",
                "text": None,
                "segments": [],
                "error_type": type(exc).__name__,
                "error_message": self._safe_error_message(exc, audio_path),
            }

    def _extract_acoustics(
        self,
        audio_path: str | None,
        *,
        vad_trimmed: bool = False,
    ) -> dict[str, Any]:
        metadata = self.acoustic_metadata(vad_trimmed=vad_trimmed)
        if not metadata["enabled"]:
            return {**metadata, "status": "disabled", "feature_count": None, "values": {}, "error_type": None, "error_message": None}
        if audio_path is None or not Path(audio_path).is_file():
            return {**metadata, "status": "failed", "feature_count": None, "values": {}, "error_type": "missing_audio", "error_message": "Referenced audio file does not exist."}
        try:
            if self._smile is None:
                import opensmile

                feature_set = getattr(opensmile.FeatureSet, self.config.opensmile_feature_set)
                feature_level = getattr(opensmile.FeatureLevel, self.config.opensmile_feature_level)
                self._smile = opensmile.Smile(
                    feature_set=feature_set,
                    feature_level=feature_level,
                )
            frame = self._smile.process_file(audio_path)
            if frame.empty:
                raise ValueError("openSMILE 未返回特征。")
            values: dict[str, float | None] = {}
            for name, value in frame.iloc[0].items():
                numeric = float(value)
                values[str(name)] = numeric if math.isfinite(numeric) else None
            return {
                **metadata,
                "status": "success",
                "feature_count": len(values),
                "values": values,
                "error_type": None,
                "error_message": None,
            }
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError) as exc:
            return {
                **metadata,
                "status": "failed",
                "feature_count": None,
                "values": {},
                "error_type": type(exc).__name__,
                "error_message": self._safe_error_message(exc, audio_path),
            }

    @staticmethod
    def _safe_error_message(exc: BaseException, media_path: str | None) -> str:
        """Keep diagnostic library errors while redacting patient media paths."""

        message = str(exc)
        if media_path:
            message = message.replace(media_path, "<audio>")
            message = message.replace(Path(media_path).name, "<audio>")
        return message[:500]
