"""Task-directory registry and loader construction."""

from __future__ import annotations

from typing import Callable

from .base import BaseTaskLoader
from .audio import AudioMaterializer
from .behavior import (
    DotProbeLoader,
    EmotionalLetterSearchLoader,
    EmotionalOddballLoader,
    EmotionalStroopLoader,
)
from .image import ImageMaterializer
from .speech_processing import SpeechProcessor
from .media import VideoMaterializer
from .speech_tasks import (
    EmotionalQALoader,
    PassageReadingLoader,
    SpeechBaselineLoader,
    WordReadingLoader,
)
from .viewing import ImageViewingLoader, VideoViewingLoader


TASK_DIRECTORY_TO_TYPE = {
    "情绪oddball": "emotional_oddball",
    "情绪stroop": "emotional_stroop",
    "情绪字母搜索": "emotional_letter_search",
    "点探测": "dot_probe",
    "词语朗读": "word_reading",
    "短文朗读": "passage_reading",
    "情绪问答": "emotional_qa",
    "视频浏览": "video_viewing",
    "图片浏览": "image_viewing",
    "语音基线": "speech_baseline",
}

_TYPE_TO_CLASS: dict[str, type[BaseTaskLoader]] = {
    "emotional_oddball": EmotionalOddballLoader,
    "emotional_stroop": EmotionalStroopLoader,
    "emotional_letter_search": EmotionalLetterSearchLoader,
    "dot_probe": DotProbeLoader,
    "word_reading": WordReadingLoader,
    "passage_reading": PassageReadingLoader,
    "emotional_qa": EmotionalQALoader,
    "video_viewing": VideoViewingLoader,
    "image_viewing": ImageViewingLoader,
    "speech_baseline": SpeechBaselineLoader,
}


def build_loader(
    task_type: str,
    speech_processor: SpeechProcessor,
    video_materializer: VideoMaterializer,
    progress: Callable[[str], None] | None = None,
    *,
    image_materializer: ImageMaterializer | None = None,
    audio_materializer: AudioMaterializer | None = None,
    image_output_mode: str = "label",
) -> BaseTaskLoader:
    """Instantiate the unique loader registered for a task type."""

    try:
        loader_class = _TYPE_TO_CLASS[task_type]
    except KeyError as exc:
        raise ValueError(f"不支持的任务类型: {task_type}") from exc
    return loader_class(
        speech_processor,
        video_materializer,
        progress=progress,
        image_materializer=image_materializer,
        audio_materializer=audio_materializer,
        image_output_mode=image_output_mode,
    )
