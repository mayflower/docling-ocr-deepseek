# Docling DeepSeek OCR Plugin – Agent Charter

## Agent Roles

**Systems Architect**
- Translate Docling’s plugin requirements into concrete module layout (`plugins`, `model`, `options`, `prompts`, `deepseek_runner`).
- Ensure registration via the `docling` entry point and compliance with `BaseOcrModel`/`OcrOptions`.
- Decide on configuration defaults (prompt modes, GPU expectations, fallbacks).

**DeepSeek Integration Specialist**
- Wrap Hugging Face / vLLM execution paths for DeepSeek-OCR, targeting GPU-first execution but handling CPU warnings.
- Parse grounding outputs (`<|ref|>`, `<|det|>`) into Docling OCR result shapes (lines, words, bounding boxes).
- Manage image preprocessing (base size, crop mode) and coordinate reprojection back to page space.

**Packaging & Dependency Steward**
- Build `pyproject.toml` with required Torch/Transformers/Flash-Attn pins and optional `vllm` extra.
- Guardrail packaging for MIT compatibility and external plugin discovery (`docling-ocr-deepseek` distribution).
- Document hardware expectations and runtime options in `README.md`.

**Testing & Validation Lead**
- Implement automated tests covering text extraction, bounding box range checks, and plugin registration.
- Run Docling’s “force full page OCR” and Tesseract comparison scenarios as regression baselines.
- Monitor future Docling API changes that affect OCR result classes or plugin hooks.

**Developer Experience & Docs Advocate**
- Capture usage examples for Python and CLI (`--allow-external-plugins --ocr-engine deepseek_ocr`).
- Provide troubleshooting flow for dependency installs, GPU drivers, and prompt selection.
- Highlight scenarios where DeepSeek should be preferred over built-in OCR engines.

## Coordination Notes

- Treat box reprojection accuracy as a critical milestone; prioritize a reliable parser before advanced tiling.
- Keep language option handling explicit: acknowledge that DeepSeek ignores Docling `lang` settings.
- Track Docling-serve integration requirements (environment vars for plugin loading) while scoping to the plugin first.
