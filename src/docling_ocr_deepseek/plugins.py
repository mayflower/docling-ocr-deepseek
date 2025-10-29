"""Entry-point registration for Docling."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .model import DeepseekOcrModel


def ocr_engines() -> Mapping[str, list[type]]:
    """Expose available OCR engine classes to Docling."""
    return {
        "ocr_engines": [
            DeepseekOcrModel,
        ]
    }
