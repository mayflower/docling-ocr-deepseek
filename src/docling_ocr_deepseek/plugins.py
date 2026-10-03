"""Entry-point registration for Docling."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping

from .model import DeepseekOcrModel
from .picture_description_model import DeepseekPictureDescriptionModel


def ocr_engines() -> Mapping[str, list[type]]:
    """Expose available OCR engine classes to Docling."""
    return {
        "ocr_engines": [
            DeepseekOcrModel,
        ]
    }


def picture_description() -> Mapping[str, list[type]]:
    """Expose available picture description model classes to Docling."""
    return {
        "picture_description": [
            DeepseekPictureDescriptionModel,
        ]
    }
