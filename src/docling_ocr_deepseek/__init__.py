"""DeepSeek OCR plugin for Docling."""

from ._version import __version__
from .model import DeepseekOcrModel
from .options import (
    DeepseekInferenceBackend,
    DeepseekOcrOptions,
    DeepseekPictureDescriptionOptions,
    DeepseekPromptMode,
)
from .picture_description_model import DeepseekPictureDescriptionModel


__all__ = [
    "DeepseekInferenceBackend",
    "DeepseekOcrModel",
    "DeepseekOcrOptions",
    "DeepseekPictureDescriptionModel",
    "DeepseekPictureDescriptionOptions",
    "DeepseekPromptMode",
    "__version__",
]
