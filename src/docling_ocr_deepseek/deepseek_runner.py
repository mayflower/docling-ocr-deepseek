"""Runtime wrapper around the DeepSeek-OCR model."""

from __future__ import annotations

import ast
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from PIL import Image

from .options import (
    DeepseekInferenceBackend,
    DeepseekOcrOptions,
    DeepseekPromptMode,
)
from .prompts import resolve_prompt

_log = logging.getLogger(__name__)

_GROUNDING_PATTERN = re.compile(
    r"<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>", re.DOTALL
)


@dataclass(slots=True)
class DeepseekSpan:
    """Normalized DeepSeek output span."""

    text: str
    label: Optional[str] = None
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    confidence: Optional[float] = None


@dataclass(slots=True)
class DeepseekResult:
    """Container for DeepSeek inference output."""

    spans: List[DeepseekSpan]
    raw_output: str


class DeepseekRunner:
    """Lazy-load and execute the DeepSeek model."""

    def __init__(self, options: DeepseekOcrOptions):
        self.options = options
        self._tokenizer = None
        self._model = None
        self._device = None

    def ensure_loaded(self) -> None:
        """Load the underlying model if not already available."""
        if self._model is not None:
            return

        if self.options.inference_backend != DeepseekInferenceBackend.TRANSFORMERS:
            raise NotImplementedError(
                "Only the Transformers backend is currently implemented for DeepSeek-OCR."
            )

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "Missing dependencies for DeepSeek-OCR integration. "
                "Install `torch` and `transformers`."
            ) from exc

        requested_device = self.options.device or "cuda"
        if "cuda" not in requested_device:
            raise RuntimeError(
                "DeepSeek-OCR currently requires a CUDA device. "
                "Set `device='cuda'` and ensure an NVIDIA GPU is available."
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device not available but required by DeepSeek-OCR. "
                "Check GPU visibility and drivers."
            )

        torch_device = torch.device(requested_device)
        if torch_device.index is not None:
            torch.cuda.set_device(torch_device.index)

        torch_dtype = _resolve_torch_dtype(self.options.dtype)

        tokenizer_kwargs = {
            "trust_remote_code": self.options.trust_remote_code,
        }
        if self.options.hf_token:
            tokenizer_kwargs["token"] = self.options.hf_token
        tokenizer_kwargs.update(self.options.tokenizer_kwargs)

        _log.info("Loading DeepSeek-OCR tokenizer from %s", self.options.model_repo_id)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.options.model_repo_id, **tokenizer_kwargs
        )

        attn_impl = _select_attention_backend(self.options.attn_implementation)

        model_kwargs = {
            "trust_remote_code": self.options.trust_remote_code,
            "use_safetensors": True,
            "_attn_implementation": attn_impl,
        }
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype
        if self.options.hf_token:
            model_kwargs["token"] = self.options.hf_token
        model_kwargs.update(self.options.model_kwargs)

        _log.info("Loading DeepSeek-OCR model (this can take a while)…")
        model = AutoModel.from_pretrained(
            self.options.model_repo_id,
            **model_kwargs,
        )
        model = model.eval().to(device=torch_device)
        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)

        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = self._tokenizer.eos_token_id
        if getattr(model.config, "eos_token_id", None) is None:
            model.config.eos_token_id = self._tokenizer.eos_token_id
        if getattr(model.config, "bos_token_id", None) is None:
            model.config.bos_token_id = self._tokenizer.bos_token_id
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None:
            if generation_config.pad_token_id is None:
                generation_config.pad_token_id = model.config.pad_token_id
            if generation_config.eos_token_id is None:
                generation_config.eos_token_id = model.config.eos_token_id

        self._model = model
        self._device = torch_device
        self._attn_implementation = attn_impl

    def run(
        self, image: Image.Image, *, prompt_mode: DeepseekPromptMode
    ) -> DeepseekResult:
        """Execute inference for a single image."""
        self.ensure_loaded()

        assert self._model is not None and self._tokenizer is not None

        prompt = resolve_prompt(prompt_mode, self.options.prompt_overrides)
        image_rgb = image.convert("RGB")

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "page.png"
            image_rgb.save(img_path, format="PNG")

            if self.options.output_path:
                output_dir = Path(self.options.output_path)
            else:
                output_dir = Path(tmpdir) / "outputs"
            output_dir.mkdir(parents=True, exist_ok=True)

            raw_output = self._invoke_model(
                image_path=img_path,
                output_dir=output_dir,
                prompt=prompt,
                prompt_mode=prompt_mode,
            )

        raw_output = raw_output or ""
        spans = self._parse_output(raw_output, prompt_mode=prompt_mode)
        cleaned_raw_output = _strip_grounding_markup(raw_output)

        if not spans and raw_output.strip():
            spans = [DeepseekSpan(text=cleaned_raw_output.strip())]

        _maybe_empty_cache()

        return DeepseekResult(spans=spans, raw_output=cleaned_raw_output)

    def _invoke_model(
        self,
        *,
        image_path: Path,
        output_dir: Path,
        prompt: str,
        prompt_mode: DeepseekPromptMode,
    ) -> Optional[str]:
        """Call the DeepSeek model's custom `infer` API."""
        assert self._model is not None and self._tokenizer is not None

        kwargs = {
            "prompt": prompt,
            "image_file": str(image_path),
            "output_path": str(output_dir),
            "base_size": self.options.base_size,
            "image_size": self.options.image_size,
            "crop_mode": self.options.crop_mode,
            "test_compress": False,
            "save_results": self.options.save_results,
        }

        _log.debug(
            "Running DeepSeek-OCR with prompt mode `%s` (base_size=%s, image_size=%s, crop_mode=%s)",
            prompt_mode.value,
            self.options.base_size,
            self.options.image_size,
            self.options.crop_mode,
        )

        raw = self._model.infer(self._tokenizer, **kwargs, eval_mode=True)
        if raw:
            return raw

        _log.debug(
            "DeepSeek-OCR returned empty string in eval mode; capturing streamed output."
        )
        _log.debug("Captured kwargs: base_size=%s image_size=%s crop_mode=%s", kwargs["base_size"], kwargs["image_size"], kwargs["crop_mode"])
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            self._model.infer(self._tokenizer, **kwargs, eval_mode=False)
        captured = buf.getvalue()
        cleaned = _clean_stream_output(captured)
        _log.debug(
            "Streamed output len=%s cleaned_len=%s preview=%r",
            len(captured),
            len(cleaned),
            captured[-200:],
        )
        return cleaned

    @staticmethod
    def supported_backends() -> Iterable[DeepseekInferenceBackend]:
        """Return the backends this runner can drive."""
        return (DeepseekInferenceBackend.TRANSFORMERS,)

    @staticmethod
    def _parse_output(
        output: str, *, prompt_mode: DeepseekPromptMode
    ) -> List[DeepseekSpan]:
        output = output.strip()
        if not output:
            return []

        if prompt_mode not in {DeepseekPromptMode.GROUNDING, DeepseekPromptMode.MARKDOWN}:
            return []

        spans: List[DeepseekSpan] = []
        matches = list(_GROUNDING_PATTERN.finditer(output))
        total_matches = len(matches)

        for idx, match in enumerate(matches):
            label = match.group(1).strip()
            coords_segment = match.group(2).strip()

            next_start = matches[idx + 1].start() if idx + 1 < total_matches else len(output)
            recognized_text = output[match.end() : next_start].strip()
            recognized_text = _remove_debug_lines(recognized_text)
            recognized_text = recognized_text.replace("  \n", "\n").strip()
            recognized_text = _strip_grounding_markup(recognized_text)

            if not recognized_text:
                continue

            for box in _iter_boxes(coords_segment):
                spans.append(
                    DeepseekSpan(
                        text=recognized_text,
                        label=label or None,
                        x1=box[0],
                        y1=box[1],
                        x2=box[2],
                        y2=box[3],
                    )
                )

        return spans


def _iter_boxes(coords_repr: str) -> Iterable[tuple[float, float, float, float]]:
    """Yield normalized boxes (0-1) from the DeepSeek grounding output."""
    try:
        raw = ast.literal_eval(coords_repr)
    except (ValueError, SyntaxError):
        _log.debug("Failed to parse DeepSeek bounding box payload: %s", coords_repr)
        return []

    boxes: list[tuple[float, float, float, float]] = []

    def _collect(obj) -> None:
        if isinstance(obj, (list, tuple)):
            if len(obj) == 4 and all(isinstance(v, (int, float)) for v in obj):
                boxes.append(tuple(_normalize_coord(v) for v in obj))  # type: ignore[arg-type]
            else:
                for item in obj:
                    _collect(item)

    _collect(raw)
    return boxes


def _normalize_coord(value: float) -> float:
    """Normalize DeepSeek's 0-999 coordinate system to 0-1."""
    try:
        normalized = float(value) / 999.0
    except (TypeError, ValueError):
        normalized = 0.0
    return max(0.0, min(1.0, normalized))


def _resolve_torch_dtype(dtype_name: Optional[str]):
    """Map option string to `torch.dtype` if possible."""
    if dtype_name is None:
        return None

    try:
        import torch
    except ImportError:
        return None

    normalized = dtype_name.lower()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "auto": None,
    }
    return mapping.get(normalized, getattr(torch, normalized, None))


def _select_attention_backend(requested: str) -> str:
    """Return an attention implementation that is supported in the environment."""
    if requested == "flash_attention_2":
        try:
            import flash_attn  # type: ignore  # noqa: F401
        except ImportError:
            _log.warning(
                "flash-attn is not installed; falling back to `attn_implementation='eager'`."
            )
            return "eager"
    return requested


def _clean_stream_output(payload: str) -> str:
    """Strip diagnostic chatter from streamed inference output."""
    lines: list[str] = []
    skipping = False
    for raw_line in payload.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("<image>"):
            skipping = True
            continue
        if skipping:
            # skip lines until an empty separator appears
            if not stripped:
                skipping = False
            continue

        if not stripped:
            continue
        if stripped.startswith("=") or stripped.startswith("BASE:") or stripped.startswith("PATCHES:"):
            continue
        if stripped.startswith("NO PATCHES"):
            continue
        if stripped.startswith("<｜begin▁of▁sentence｜>"):
            stripped = stripped.replace("<｜begin▁of▁sentence｜>", "", 1).strip()
        lines.append(stripped)
    return "\n".join(lines).strip()


def _remove_debug_lines(text: str) -> str:
    if not text:
        return ""

    filtered: list[str] = []
    debug_tokens = (
        "image size:",
        "valid image tokens",
        "output texts tokens",
        "compression ratio",
        "save results:",
    )
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("<image>"):
            continue
        low = stripped.lower()
        if any(low.startswith(token) for token in debug_tokens):
            continue
        filtered.append(stripped)
    return "\n".join(filtered).strip()


def _maybe_empty_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _strip_grounding_markup(text: str) -> str:
    import re

    pattern = re.compile(r"<\|ref\|>.*?<\|/ref\|><\|det\|>.*?<\|/det\|>", re.DOTALL)
    return pattern.sub("", text).strip()
