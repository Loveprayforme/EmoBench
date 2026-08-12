"""EmoBench task-aware data loading package."""

from .config import AppConfig, load_config

__all__ = ["AppConfig", "PatientLoaderPipeline", "load_config"]


def __getattr__(name: str):
    """Keep the public pipeline import lazy for evaluation-only environments."""

    if name == "PatientLoaderPipeline":
        from .pipeline import PatientLoaderPipeline

        return PatientLoaderPipeline
    raise AttributeError(name)
