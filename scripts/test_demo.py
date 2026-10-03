#!/usr/bin/env python3
"""Test script for DeepSeek OCR plugin with demo.pdf."""

import sys
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

# Import our plugin options
from docling_ocr_deepseek.options import (
    DeepseekOcrOptions,
    DeepseekPictureDescriptionOptions,
)


def main():
    pdf_path = Path.home() / "Downloads" / "demo.pdf"
    if not pdf_path.exists():
        print(f"Error: {pdf_path} not found")
        sys.exit(1)

    print(f"Testing with: {pdf_path}")

    # Configure pipeline with DeepSeek models
    pipeline_options = PdfPipelineOptions()

    # Enable external plugins (required for third-party plugins like deepseek)
    pipeline_options.allow_external_plugins = True

    # Enable OCR with DeepSeek
    pipeline_options.do_ocr = True
    pipeline_options.ocr_options = DeepseekOcrOptions()

    # Enable picture descriptions with DeepSeek
    pipeline_options.generate_picture_images = True
    pipeline_options.images_scale = 2.0
    pipeline_options.do_picture_description = True
    pipeline_options.picture_description_options = DeepseekPictureDescriptionOptions()

    # Create converter
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )

    print("Converting document...")
    result = converter.convert(pdf_path)

    print("\n" + "=" * 60)
    print("CONVERSION RESULT")
    print("=" * 60)

    # Export to markdown
    md_output = result.document.export_to_markdown()
    print("\nMarkdown Output:")
    print("-" * 40)
    print(md_output[:5000] if len(md_output) > 5000 else md_output)
    if len(md_output) > 5000:
        print(f"\n... (truncated, total {len(md_output)} chars)")

    # Check for pictures and their descriptions
    print("\n" + "-" * 40)
    print("Pictures found:")
    for item in result.document.iterate_items():
        if hasattr(item, "label") and "picture" in str(item.label).lower():
            print(f"  - {item}")
            if hasattr(item, "caption"):
                print(f"    Caption: {item.caption}")

    # Check for tables
    print("\n" + "-" * 40)
    print("Tables found:")
    for item in result.document.iterate_items():
        if hasattr(item, "label") and "table" in str(item.label).lower():
            print(f"  - {item}")

    print("\nDone!")


if __name__ == "__main__":
    main()
