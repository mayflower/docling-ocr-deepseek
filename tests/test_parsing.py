import math

from docling_core.types.doc import BoundingBox, CoordOrigin

from docling_ocr_deepseek.deepseek_runner import DeepseekRunner, DeepseekSpan
from docling_ocr_deepseek.model import DeepseekOcrModel
from docling_ocr_deepseek.options import DeepseekOcrOptions, DeepseekPromptMode
from docling_ocr_deepseek.plugins import ocr_engines
from docling_ocr_deepseek.prompts import resolve_prompt
from docling_ocr_deepseek.deepseek_runner import _clean_stream_output, _select_attention_backend


def test_grounding_output_parsing():
    options = DeepseekOcrOptions()
    runner = DeepseekRunner(options)

    sample = (
        "<|ref|>Sample text<|/ref|><|det|>[[[0, 0, 999, 999]]]<|/det|>\n"
        "Actual sample text.\n\n"
        "<|ref|>Second line<|/ref|><|det|>[[[100, 200, 800, 900]]]<|/det|>\n"
        "Second line content."
    )

    spans = runner._parse_output(sample, prompt_mode=DeepseekPromptMode.GROUNDING)
    assert len(spans) == 2

    first, second = spans
    assert first.text == "Actual sample text."
    assert math.isclose(first.x1 or 0.0, 0.0, abs_tol=1e-6)
    assert math.isclose(first.y1 or 0.0, 0.0, abs_tol=1e-6)
    assert math.isclose(first.x2 or 0.0, 1.0, abs_tol=1e-6)
    assert math.isclose(first.y2 or 0.0, 1.0, abs_tol=1e-6)

    assert second.text == "Second line content."
    assert second.x1 and second.x1 > 0.0
    assert second.y1 and second.y1 > 0.0


def test_span_projection_to_text_cells():
    spans = [
        DeepseekSpan(text="Hello", x1=0.0, y1=0.0, x2=1.0, y2=1.0),
        DeepseekSpan(text="Fallback"),
    ]
    rect = BoundingBox(
        l=0,
        t=0,
        r=200,
        b=400,
        coord_origin=CoordOrigin.TOPLEFT,
    )
    cells = DeepseekOcrModel._spans_to_cells(
        spans,
        rect=rect,
        image_size=(400, 800),
        scale=2.0,
        index_offset=5,
    )

    assert len(cells) == 2
    first_cell, second_cell = cells
    assert first_cell.index == 5
    first_box = first_cell.rect.to_bounding_box()
    assert math.isclose(first_box.l, 0.0, abs_tol=1e-6)
    assert math.isclose(first_box.r, 200.0, abs_tol=1e-6)
    assert math.isclose(first_box.b, 400.0, abs_tol=1e-6)

    second_box = second_cell.rect.to_bounding_box()
    assert second_box.l == rect.l and second_box.r == rect.r
    assert second_cell.index == 6


def test_plugin_registration_lists_deepseek_model():
    registered = ocr_engines()
    assert "ocr_engines" in registered
    assert DeepseekOcrModel in registered["ocr_engines"]


def test_clean_stream_output_strips_diagnostics():
    payload = """
=====================
BASE:  torch.Size([1, 64, 1280])
NO PATCHES
=====================
<｜begin▁of▁sentence｜>Hello world
"""
    assert _clean_stream_output(payload) == "Hello world"


def test_default_prompts_align_with_model_expectations():
    markdown_prompt = resolve_prompt(DeepseekPromptMode.MARKDOWN, {})
    text_prompt = resolve_prompt(DeepseekPromptMode.TEXT, {})
    assert "<|grounding|>" in markdown_prompt
    assert markdown_prompt.strip().startswith("<image>")
    assert text_prompt.strip().startswith("<image>")
    assert "Free OCR." in text_prompt


def test_attention_backend_falls_back_when_flash_attn_missing(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "flash_attn", None)
    assert _select_attention_backend("flash_attention_2") == "eager"
    assert _select_attention_backend("eager") == "eager"
