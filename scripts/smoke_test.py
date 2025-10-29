from __future__ import annotations

import math

import sys
from pathlib import Path

from docling_core.types.doc import BoundingBox, CoordOrigin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists():
    sys.path.insert(0, str(SRC_DIR))

from docling_ocr_deepseek.deepseek_runner import DeepseekRunner
from docling_ocr_deepseek.model import DeepseekOcrModel
from docling_ocr_deepseek.options import DeepseekOcrOptions, DeepseekPromptMode


def main() -> None:
    options = DeepseekOcrOptions()
    runner = DeepseekRunner(options)

    sample = (
        "<|ref|>Sample text<|/ref|><|det|>[[[0, 0, 999, 999]]]<|/det|>"
        "<|ref|>Second line<|/ref|><|det|>[[[100, 200, 800, 900]]]<|/det|>"
    )

    spans = runner._parse_output(sample, prompt_mode=DeepseekPromptMode.GROUNDING)
    print(f"Parsed {len(spans)} spans from sample grounding output")

    rect = BoundingBox(
        l=15.0,
        t=30.0,
        r=215.0,
        b=430.0,
        coord_origin=CoordOrigin.TOPLEFT,
    )
    cells = DeepseekOcrModel._spans_to_cells(
        spans,
        rect=rect,
        image_size=(400, 800),
        scale=2.0,
        index_offset=10,
    )

    for cell in cells:
        bbox = cell.rect.to_bounding_box()
        print(
            f"Cell#{cell.index}: '{cell.text}' "
            f"[l={bbox.l:.2f}, t={bbox.t:.2f}, r={bbox.r:.2f}, b={bbox.b:.2f}] "
            f"len={len(cell.text)}"
        )

    assert len(cells) == 2
    assert math.isclose(cells[0].rect.to_bounding_box().l, rect.l, rel_tol=1e-6)
    assert cells[-1].index == 11

    print("Smoke test completed successfully.")


if __name__ == "__main__":
    main()
