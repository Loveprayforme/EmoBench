"""Materialize patient reaction video clips inside the structured output tree."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av

from .discovery import AssessmentContext


class VideoMaterializer:
    """Decode a source video interval and re-encode a standalone MP4 clip."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root.resolve()

    def clip_path(
        self,
        context: AssessmentContext,
        trial_index: int,
    ) -> Path:
        return (
            self.output_root
            / "media"
            / context.patient.directory.name
            / context.task_type
            / context.assessment_timestamp
            / f"trial_{trial_index:04d}"
            / "video.mp4"
        )

    def materialize(
        self,
        source: Path,
        start_ms: int,
        end_ms: int,
        context: AssessmentContext,
        trial_index: int,
    ) -> tuple[str, int]:
        """Write an exact trial clip and return its output-root-relative path."""

        if end_ms <= start_ms:
            raise ValueError("视频切片结束时间必须晚于开始时间。")
        target = self.clip_path(context, trial_index)
        if target.is_file() and target.stat().st_size > 0:
            return target.relative_to(self.output_root).as_posix(), end_ms - start_ms
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".mp4.tmp")

        start_seconds = start_ms / 1000.0
        end_seconds = end_ms / 1000.0
        try:
            input_container = av.open(str(source))
            output_container = None
            try:
                if not input_container.streams.video:
                    raise ValueError("源文件不包含视频流。")
                input_stream = input_container.streams.video[0]
                rate = input_stream.average_rate or Fraction(25, 1)
                output_container = av.open(str(temporary), mode="w", format="mp4")
                output_stream = output_container.add_stream("libx264", rate=rate)
                output_stream.width = input_stream.codec_context.width
                output_stream.height = input_stream.codec_context.height
                output_stream.pix_fmt = "yuv420p"

                # Seek near the requested start and discard preroll frames. Output
                # PTS is rebuilt from zero so each MP4 is independently playable.
                input_container.seek(
                    int(start_seconds * av.time_base),
                    backward=True,
                    any_frame=False,
                )
                frame_index = 0
                for frame in input_container.decode(video=0):
                    if frame.time is None:
                        continue
                    frame_time = float(frame.time)
                    if frame_time < start_seconds:
                        continue
                    if frame_time >= end_seconds:
                        break
                    frame.pts = frame_index
                    frame.time_base = Fraction(rate.denominator, rate.numerator)
                    frame_index += 1
                    for packet in output_stream.encode(frame):
                        output_container.mux(packet)
                for packet in output_stream.encode():
                    output_container.mux(packet)
                if frame_index == 0:
                    raise ValueError("视频切片区间内没有可解码帧。")
            finally:
                input_container.close()
                if output_container is not None:
                    output_container.close()
        except (av.error.FFmpegError, OSError, ValueError):
            temporary.unlink(missing_ok=True)
            raise

        temporary.replace(target)
        return target.relative_to(self.output_root).as_posix(), end_ms - start_ms
