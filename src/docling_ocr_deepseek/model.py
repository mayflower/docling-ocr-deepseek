"""Docling integration of the DeepSeek OCR engine."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Optional, Type

from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import OcrOptions
from docling.datamodel.settings import settings
from docling.models.base_ocr_model import BaseOcrModel
from docling.utils.profiling import TimeRecorder

from .deepseek_runner import DeepseekRunner, DeepseekSpan
from .options import DeepseekOcrOptions

_log = logging.getLogger(__name__)


class DeepseekOcrModel(BaseOcrModel):
    """Bridge DeepSeek-OCR outputs into Docling's pipeline."""

    runner: DeepseekRunner

    def __init__(
        self,
        *,
        enabled: bool,
        artifacts_path: Optional[Path],
        options: DeepseekOcrOptions,
        accelerator_options: AcceleratorOptions,
    ):
        super().__init__(
            enabled=enabled,
            artifacts_path=artifacts_path,
            options=options,
            accelerator_options=accelerator_options,
        )
        self.options = options
        self.runner = DeepseekRunner(options=options)
        self._debug_logged_pages: set[int] = set()
        self._page_scale = max(1.0, options.page_scale)

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        if not self.enabled:
            yield from page_batch
            return

        self.runner.ensure_loaded()

        for page in page_batch:
            if page._backend is None or not page._backend.is_valid():
                yield page
                continue

            ocr_rects = self.get_ocr_rects(page)
            if not ocr_rects:
                yield page
                continue

            with TimeRecorder(conv_res, "ocr"):
                all_ocr_cells: list[TextCell] = []
                for rect in ocr_rects:
                    width = rect.r - rect.l
                    height = rect.b - rect.t
                    if width <= 0 or height <= 0:
                        continue

                    try:
                        high_res_image = page._backend.get_page_image(
                            scale=self._page_scale, cropbox=rect
                        )
                    except Exception as exc:  # pragma: no cover - backend guard
                        _log.warning("Failed to rasterize OCR region: %s", exc)
                        continue

                    if high_res_image is None:
                        continue

                    result = self.runner.run(
                        high_res_image,
                        prompt_mode=self.options.prompt_mode,
                    )

                    cells = self._spans_to_cells(
                        result.spans,
                        rect=rect,
                        image_size=high_res_image.size,
                        scale=self._page_scale,
                        index_offset=len(all_ocr_cells),
                    )

                    all_ocr_cells.extend(cells)

                self.post_process_cells(all_ocr_cells, page)

                if page.page_no not in self._debug_logged_pages:
                    sample = ", ".join(cell.text[:50] for cell in all_ocr_cells[:3])
                    _log.info(
                        "DeepSeek OCR page %s produced %s cells: %s",
                        page.page_no,
                        len(all_ocr_cells),
                        sample,
                    )
                    self._debug_logged_pages.add(page.page_no)

            if settings.debug.visualize_ocr:
                self.draw_ocr_rects_and_cells(conv_res, page, ocr_rects)

            yield page

    @classmethod
    def get_options_type(cls) -> Type[OcrOptions]:
        return DeepseekOcrOptions

    @staticmethod
    def _spans_to_cells(
        spans: Iterable[DeepseekSpan],
        *,
        rect: BoundingBox,
        image_size: tuple[int, int],
        scale: float,
        index_offset: int = 0,
    ) -> list[TextCell]:
        """Convert DeepSeek spans into Docling TextCells."""
        cells: list[TextCell] = []
        width_px = max(1, image_size[0])
        height_px = max(1, image_size[1])

        for local_index, span in enumerate(spans):
            text = span.text.strip()
            if not text:
                continue

            label = (span.label or "").lower()
            if label == "image":
                continue

            if (
                span.x1 is None
                or span.y1 is None
                or span.x2 is None
                or span.y2 is None
            ):
                left = rect.l
                top = rect.t
                right = rect.r
                bottom = rect.b
            else:
                x1 = _clamp01(span.x1)
                y1 = _clamp01(span.y1)
                x2 = _clamp01(span.x2)
                y2 = _clamp01(span.y2)

                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1

                left = rect.l + (x1 * width_px) / scale
                right = rect.l + (x2 * width_px) / scale
                top = rect.t + (y1 * height_px) / scale
                bottom = rect.t + (y2 * height_px) / scale

            bbox = BoundingBox(
                l=left,
                t=top,
                r=right,
                b=bottom,
                coord_origin=CoordOrigin.TOPLEFT,
            )

            rect_obj = BoundingRectangle.from_bounding_box(bbox)
            cells.append(
                TextCell(
                    index=index_offset + len(cells),
                    text=text,
                    orig=text,
                    from_ocr=True,
                    confidence=span.confidence if span.confidence is not None else 1.0,
                    rect=rect_obj,
                )
            )

        return cells


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
