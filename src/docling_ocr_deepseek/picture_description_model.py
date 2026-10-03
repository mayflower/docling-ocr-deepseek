"""DeepSeek Picture Description Model for Docling."""

from __future__ import annotations

import io
import logging
import tempfile
import threading
from collections.abc import Iterable
from contextlib import redirect_stdout
from pathlib import Path

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import PictureDescriptionBaseOptions
from docling.models.picture_description_base_model import PictureDescriptionBaseModel
from PIL import Image

from .options import DeepseekPictureDescriptionOptions


_log = logging.getLogger(__name__)

_model_init_lock = threading.Lock()


class DeepseekPictureDescriptionModel(PictureDescriptionBaseModel):
    """DeepSeek-based picture description model.

    Uses the DeepSeek-OCR vision-language model to generate descriptions
    for images found in documents.
    """

    def __init__(
        self,
        *,
        enabled: bool,
        enable_remote_services: bool = False,
        artifacts_path: Path | str | None,
        options: DeepseekPictureDescriptionOptions,
        accelerator_options: AcceleratorOptions,
    ):
        super().__init__(
            enabled=enabled,
            enable_remote_services=enable_remote_services,
            artifacts_path=artifacts_path,
            options=options,
            accelerator_options=accelerator_options,
        )
        self.options = options
        self.provenance = "deepseek-ocr"
        self._tokenizer = None
        self._model = None
        self._device = None

        if self.enabled:
            self._load_model()

    def _load_model(self) -> None:
        """Load the DeepSeek model."""
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Missing dependencies for DeepSeek. Install `torch` and `transformers`."
            ) from exc

        requested_device = self.options.device or "cuda"
        if "cuda" not in requested_device:
            raise RuntimeError("DeepSeek-OCR requires a CUDA device.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device not available but required by DeepSeek-OCR.")

        torch_device = torch.device(requested_device)
        if torch_device.index is not None:
            torch.cuda.set_device(torch_device.index)

        torch_dtype = self._resolve_torch_dtype(self.options.dtype)

        with _model_init_lock:
            _log.info("Loading DeepSeek tokenizer for picture description...")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.options.model_repo_id,
                trust_remote_code=self.options.trust_remote_code,
                token=self.options.hf_token,
            )

            attn_impl = self._select_attention_backend(self.options.attn_implementation)

            model_kwargs: dict = {
                "trust_remote_code": self.options.trust_remote_code,
                "use_safetensors": True,
            }
            if torch_dtype is not None:
                model_kwargs["torch_dtype"] = torch_dtype
            if attn_impl:
                model_kwargs["_attn_implementation"] = attn_impl
            if self.options.hf_token:
                model_kwargs["token"] = self.options.hf_token

            _log.info("Loading DeepSeek model for picture description...")
            model = AutoModel.from_pretrained(
                self.options.model_repo_id,
                **model_kwargs,
            )
            model = model.eval().to(device=torch_device)
            if torch_dtype is not None:
                model = model.to(dtype=torch_dtype)

            # Set token IDs
            if getattr(model.config, "pad_token_id", None) is None:
                model.config.pad_token_id = self._tokenizer.eos_token_id
            if getattr(model.config, "eos_token_id", None) is None:
                model.config.eos_token_id = self._tokenizer.eos_token_id

            self._model = model
            self._device = torch_device

    @classmethod
    def get_options_type(cls) -> type[PictureDescriptionBaseOptions]:
        return DeepseekPictureDescriptionOptions

    def _annotate_images(self, images: Iterable[Image.Image]) -> Iterable[str]:
        """Generate descriptions for a batch of images.

        This is the main method called by the base class __call__.
        """
        for image in images:
            description = self._describe_image(image)
            yield description if description else ""

    def _describe_image(self, image: Image.Image) -> str | None:
        """Generate a description for a single image."""
        if self._model is None or self._tokenizer is None:
            return None

        image_rgb = image.convert("RGB")

        # Build prompt for description
        prompt = f"<image>\n{self.options.prompt}"

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "image.png"
            image_rgb.save(img_path, format="PNG")
            output_dir = Path(tmpdir) / "outputs"
            output_dir.mkdir(parents=True, exist_ok=True)

            kwargs = {
                "prompt": prompt,
                "image_file": str(img_path),
                "output_path": str(output_dir),
                "base_size": self.options.base_size,
                "image_size": self.options.image_size,
                "crop_mode": self.options.crop_mode,
                "test_compress": False,
                "save_results": False,
            }

            try:
                raw = self._model.infer(self._tokenizer, **kwargs, eval_mode=True)
                if not raw:
                    # Capture streamed output
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        self._model.infer(self._tokenizer, **kwargs, eval_mode=False)
                    raw = self._clean_output(buf.getvalue())
            except Exception as e:
                _log.warning("Failed to generate picture description: %s", e)
                return None

        self._maybe_empty_cache()
        return raw.strip() if raw else None

    def _clean_output(self, text: str) -> str:
        """Clean output from debug lines."""
        if not text:
            return ""

        lines = []
        skip_tokens = (
            "<image>",
            "image size:",
            "valid image tokens",
            "output texts tokens",
            "compression ratio",
            "save results:",
            "BASE:",
            "PATCHES:",
            "NO PATCHES",
        )
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            low = stripped.lower()
            if any(low.startswith(tok.lower()) for tok in skip_tokens):
                continue
            if stripped.startswith("="):
                continue
            if stripped.startswith("<｜begin▁of▁sentence｜>"):
                stripped = stripped.replace("<｜begin▁of▁sentence｜>", "", 1).strip()
            lines.append(stripped)
        return "\n".join(lines).strip()

    def _resolve_torch_dtype(self, dtype_name: str | None):
        if dtype_name is None:
            return None
        try:
            import torch
        except ImportError:
            return None
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "auto": None,
        }
        return mapping.get(dtype_name.lower(), getattr(torch, dtype_name.lower(), None))

    def _select_attention_backend(self, requested: str) -> str | None:
        if requested == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except ImportError:
                _log.warning("flash-attn not installed; falling back to eager attention.")
                return "eager"
        return requested

    @staticmethod
    def _maybe_empty_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
