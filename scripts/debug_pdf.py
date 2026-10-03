#!/usr/bin/env python3
"""Debug script to see what's in demo.pdf."""

import sys
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def main():
    pdf_path = Path.home() / "Downloads" / "demo.pdf"
    if not pdf_path.exists():
        print(f"Error: {pdf_path} not found")
        sys.exit(1)

    print(f"Testing with: {pdf_path}")

    # Simple conversion with defaults (no OCR, no picture description)
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False  # Disable OCR
    pipeline_options.do_picture_description = False

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )

    print("Converting document...")
    result = converter.convert(pdf_path)

    print("\n" + "=" * 60)
    print("DOCUMENT STRUCTURE")
    print("=" * 60)

    print(f"\nNumber of pages: {len(result.document.pages)}")

    # List all items with their types
    print("\n--- All Document Items ---")
    for idx, item in enumerate(result.document.iterate_items()):
        item_type = type(item).__name__
        label = getattr(item, "label", "N/A")
        text_preview = ""
        if hasattr(item, "text"):
            text_preview = str(item.text)[:50] if item.text else ""
        print(f"{idx:3d}. [{item_type:25s}] label={label} text={text_preview!r}")

    # Export to markdown
    print("\n" + "-" * 40)
    print("Markdown Output:")
    print("-" * 40)
    md_output = result.document.export_to_markdown()
    print(md_output[:3000] if len(md_output) > 3000 else md_output)
    if len(md_output) > 3000:
        print(f"\n... (truncated, total {len(md_output)} chars)")

    # Check for picture items specifically
    print("\n" + "-" * 40)
    print("Picture items specifically:")
    for idx, item in enumerate(result.document.iterate_items()):
        label = getattr(item, "label", None)
        if label and "picture" in str(label).lower():
            print(f"  Picture {idx}: {item}")
            print(f"    Type: {type(item)}")
            print(f"    Label: {label}")
            if hasattr(item, "image"):
                print(f"    Has image: {item.image is not None}")
            if hasattr(item, "annotations"):
                print(f"    Annotations: {item.annotations}")

    print("\nDone!")


if __name__ == "__main__":
    main()
