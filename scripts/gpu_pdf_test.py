from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists():
    sys.path.insert(0, str(SRC_DIR))

PDF_PATH = PROJECT_ROOT / "tests" / "data" / "DeepSeek_OCR_paper.pdf"


def main() -> None:
    assert PDF_PATH.exists(), f"Missing test artefact: {PDF_PATH}"

    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
    )
    from docling_ocr_deepseek.options import DeepseekOcrOptions
    from docling.models.factories import get_ocr_factory
    from docling_ocr_deepseek.model import DeepseekOcrModel

    # Ensure the factory reloads plugin entry points so our OCR engine shows up
    get_ocr_factory.cache_clear()
    factory = get_ocr_factory(allow_external_plugins=True)
    try:
        factory.register(
            DeepseekOcrModel,
            plugin_name="docling_ocr_deepseek",
            plugin_module_name="docling_ocr_deepseek.plugins",
        )
    except ValueError:
        pass  # already registered

    opts = PdfPipelineOptions()
    opts.allow_external_plugins = True
    opts.do_ocr = True
    opts.ocr_options = DeepseekOcrOptions(
        force_full_page_ocr=True,
        attn_implementation="eager",
    )

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )

    from docling_ocr_deepseek.deepseek_runner import _strip_grounding_markup

    result = converter.convert(str(PDF_PATH))
    markdown = result.document.export_to_markdown()
    clean_markdown = _strip_grounding_markup(markdown)
    print(clean_markdown[:1000])


if __name__ == "__main__":
    main()
