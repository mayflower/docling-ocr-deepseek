# Docling DeepSeek OCR Plugin

This package integrates the [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR) model with [Docling](https://github.com/docling-project/docling) through the plugin system. It exposes DeepSeek as an OCR backend that can be selected in Docling pipelines or via the CLI.

## Requirements

- NVIDIA GPU with CUDA support (DeepSeek-OCR currently uses GPU-only kernels).
- Python 3.10+ with `torch` and `transformers` matching the pinned versions in `pyproject.toml`.
- Docling ≥ 2.57.0 with external plugins enabled.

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

The optional `[vllm]` extra wires up the vLLM backend (not implemented yet).

## Usage

### Python

```python
from docling import DocumentConverter, InputFormat
from docling.datamodel.pipeline_options import PdfFormatOption, PdfPipelineOptions
from docling_ocr_deepseek.options import DeepseekOcrOptions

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

For GPU debugging, set `DOCLING_DEBUG=1` to keep intermediate DeepSeek artifacts.

## Attention Backends

DeepSeek-OCR defaults to `flash_attention_2`. If `flash-attn` is not available in your environment, the plugin automatically falls back to the safe `eager` attention path.

```python
DeepseekOcrOptions(attn_implementation="flash_attention_2")  # default, requires flash-attn
DeepseekOcrOptions(attn_implementation="eager")               # no flash-attn dependency
```

When running on multi-GPU hosts, pin the device to a flash-attn capable card, for example:

```bash
export CUDA_VISIBLE_DEVICES=0
```

## Docling Integration Guide

1. **Install the plugin** alongside Docling (both must be in the same environment):

   ```bash
   pip install -U docling docling-ocr-deepseek
   ```

2. **Enable external plugins** in your pipeline options or CLI invocation:
   - Python: set `opts.allow_external_plugins = True`.
   - CLI: pass `--allow-external-plugins`.

3. **Select the OCR engine**:
   - Python: `opts.ocr_options = DeepseekOcrOptions(...)`.
   - CLI: `docling --allow-external-plugins --ocr-engine deepseek_ocr scanned.pdf`.

4. **Tune attention + device** (optional):
   - Use `DeepseekOcrOptions(attn_implementation="eager")` if flash-attn is absent.
   - Adjust `DeepseekOcrOptions(device="cuda:1")` or `CUDA_VISIBLE_DEVICES` if you have multiple GPUs.

5. **Docling-serve**: set `DOCLING_SERVE_ALLOW_EXTERNAL_PLUGINS=1` and install this package in the same Python environment as the service to expose the engine through the API/CLI.

## Development

- Run the light-weight tests with `pytest`.
- `AGENTS.md` tracks the agreed responsibilities for team members.
- The implementation lives under `src/docling_ocr_deepseek/`; keep code ASCII unless upstream uses Unicode.
- Manual GPU validation scripts:
  - `python scripts/smoke_test.py` (no model download)
  - `CUDA_VISIBLE_DEVICES=0 python scripts/gpu_end_to_end.py`
  - `CUDA_VISIBLE_DEVICES=0 python scripts/gpu_pdf_test.py` (uses `tests/data/DEU_20082508_lang_expose.pdf`)
