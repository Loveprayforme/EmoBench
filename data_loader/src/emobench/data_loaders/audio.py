"""Detect participant speech and materialize normalized trial audio."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .discovery import AssessmentContext


SAMPLE_RATE = 16_000
LEADING_PADDING_MS = 200
TRAILING_PADDING_MS = 300


@dataclass(frozen=True)
class MaterializedAudio:
    """Paths and metadata shared by JSON output and speech processors."""

    processing_path: str
    relative_path: str
    duration_ms: int
    trim: dict[str, Any]
    quality_flags: tuple[str, ...] = ()


def speech_bounds_from_timestamps(
    timestamps: list[dict[str, int]],
    sample_count: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    leading_padding_ms: int = LEADING_PADDING_MS,
    trailing_padding_ms: int = TRAILING_PADDING_MS,
) -> tuple[int, int] | None:
    """Return one continuous interval spanning all detected participant speech.

    Internal pauses are intentionally retained: only silence before the first
    detected utterance and after the last utterance is removed.
    """

    if not timestamps or sample_count <= 0:
        return None
    leading_samples = round(leading_padding_ms * sample_rate / 1000)
    trailing_samples = round(trailing_padding_ms * sample_rate / 1000)
    start = max(0, int(timestamps[0]["start"]) - leading_samples)
    end = min(sample_count, int(timestamps[-1]["end"]) + trailing_samples)
    return (start, end) if end > start else None


class AudioMaterializer:
    """Use Silero VAD to trim leading/trailing non-speech and write a WAV."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.resolve()

    def audio_path(self, context: AssessmentContext, trial_index: int) -> Path:
        return (
            self.output_root
            / "audio"
            / context.patient.patient_id
            / context.task_type
            / context.assessment_timestamp
            / f"trial_{trial_index:04d}"
            / "audio.wav"
        )

    def materialize(
        self,
        source: Path,
        context: AssessmentContext,
        trial_index: int,
    ) -> MaterializedAudio:
        """Normalize one recording and crop it to its outer speech boundaries."""

        target = self.audio_path(context, trial_index)
        target.parent.mkdir(parents=True, exist_ok=True)

        # faster-whisper already depends on Silero VAD. Reusing it keeps speech
        # detection consistent with ASR without introducing another model.
        import numpy as np
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        audio = np.asarray(decode_audio(str(source), sampling_rate=SAMPLE_RATE))
        if audio.ndim != 1 or audio.size == 0:
            raise ValueError("录音无法解码为单声道音频。")

        vad_options = VadOptions(
            min_speech_duration_ms=250,
            min_silence_duration_ms=500,
            speech_pad_ms=0,
        )
        timestamps = get_speech_timestamps(audio, vad_options)
        bounds = speech_bounds_from_timestamps(timestamps, int(audio.size))

        flags: tuple[str, ...] = ()
        if bounds is None:
            start_sample, end_sample = 0, int(audio.size)
            applied = False
            flags = ("no_speech_detected",)
        else:
            start_sample, end_sample = bounds
            applied = start_sample > 0 or end_sample < int(audio.size)

        clipped = audio[start_sample:end_sample]
        temporary = target.with_suffix(".wav.tmp")
        try:
            self._write_pcm16_wav(temporary, clipped)
            temporary.replace(target)
        except (OSError, ValueError):
            temporary.unlink(missing_ok=True)
            raise

        speech_start_ms = round(start_sample * 1000 / SAMPLE_RATE)
        speech_end_ms = round(end_sample * 1000 / SAMPLE_RATE)
        duration_ms = round(clipped.size * 1000 / SAMPLE_RATE)
        return MaterializedAudio(
            processing_path=str(target),
            relative_path=target.relative_to(self.output_root).as_posix(),
            duration_ms=duration_ms,
            trim={
                "applied": applied,
                "detector": "silero-vad",
                "speech_start_ms": speech_start_ms if bounds is not None else None,
                "speech_end_ms": speech_end_ms if bounds is not None else None,
                "leading_padding_ms": LEADING_PADDING_MS,
                "trailing_padding_ms": TRAILING_PADDING_MS,
                "source_duration_ms": round(audio.size * 1000 / SAMPLE_RATE),
            },
            quality_flags=flags,
        )

    @staticmethod
    def _write_pcm16_wav(path: Path, audio: Any) -> None:
        """Write normalized float audio as portable mono 16 kHz PCM."""

        import numpy as np

        if audio.size == 0:
            raise ValueError("裁剪后的录音为空。")
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(SAMPLE_RATE)
            output.writeframes(pcm.tobytes())
