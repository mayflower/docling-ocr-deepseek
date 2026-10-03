# Docling DeepSeek OCR Plugin

This package integrates the [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR) model with [Docling](https://github.com/docling-project/docling) through the plugin system. It provides:

1. **OCR Engine** - Extract text from scanned documents with layout-aware bounding boxes
2. **Picture Description** - Generate detailed descriptions of images/figures in documents
3. **Table Structure Detection** - Analyze and extract table structures from document images
4. **Layout Analysis** - Detect and classify document layout elements

## Features

- Powerful vision-language model built on DeepSeek-VL2
- **Layout-aware OCR with bounding boxes** via grounding mode
- **Picture/figure description** for document enrichment
- **Table structure extraction** with markdown output
- **Document layout analysis** identifying headings, paragraphs, figures, etc.
- Multilingual support (~100 languages)
- High token efficiency (64-100 vision tokens per page)

## Requirements

- **NVIDIA GPU with CUDA support** (required - CPU not supported)
- Python 3.10+ with `torch` and `transformers` matching the pinned versions in `pyproject.toml`
- Docling >= 2.57.0 with external plugins enabled
- ~7GB VRAM

## Installation

### From PyPI (not yet available)

```bash
pip install docling-ocr-deepseek
```

### From Source

```bash
git clone https://github.com/mayflower/docling-ocr-deepseek.git
cd docling-ocr-deepseek
pip install -e .
```

For development with tests:

```bash
pip install -e .[test]
```

## Quick Start

### Python API

```python
from docling import DocumentConverter, InputFormat
from docling.datamodel.pipeline_options import PdfFormatOption, PdfPipelineOptions
from docling_ocr_deepseek import DeepseekOcrOptions

opts = PdfPipelineOptions()
opts.allow_external_plugins = True
opts.do_ocr = True
opts.ocr_options = DeepseekOcrOptions(force_full_page_ocr=True)

converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
)
result = converter.convert("scanned.pdf")
print(result.document.export_to_markdown())
```

### CLI

```bash
docling --allow-external-plugins --ocr-engine deepseek_ocr scanned.pdf
```

## Picture Description

```python
from docling_ocr_deepseek import DeepseekPictureDescriptionOptions

opts = PdfPipelineOptions()
opts.allow_external_plugins = True
opts.do_picture_description = True
opts.generate_picture_images = True  # Required!
opts.picture_description_options = DeepseekPictureDescriptionOptions()
```

## Table Structure Detection

```python
from docling_ocr_deepseek import DeepseekTableStructureOptions

opts = PdfPipelineOptions()
opts.allow_external_plugins = True
opts.do_table_structure = True
opts.table_structure_options = DeepseekTableStructureOptions()
```

## Layout Analysis

```python
from docling_ocr_deepseek import DeepseekLayoutOptions

opts = PdfPipelineOptions()
opts.allow_external_plugins = True
opts.layout_options = DeepseekLayoutOptions()
```

## Attention Backends

DeepSeek-OCR defaults to `flash_attention_2`. If not available, it falls back to `eager`:

```python
DeepseekOcrOptions(attn_implementation="flash_attention_2")  # default
DeepseekOcrOptions(attn_implementation="eager")               # fallback
```

## Multi-GPU Support

```python
DeepseekOcrOptions(device="cuda:1")
```

Or:
```bash
CUDA_VISIBLE_DEVICES=1 docling --allow-external-plugins --ocr-engine deepseek_ocr doc.pdf
```

## Docling Integration

1. Install both packages in the same environment
2. Enable external plugins: `opts.allow_external_plugins = True`
3. Select the engine via options
4. For docling-serve: set `DOCLING_SERVE_ALLOW_EXTERNAL_PLUGINS=1`

## Development

```bash
pip install -e .[test]
pytest
```

## License

MIT
