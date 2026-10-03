"""Pydantic options for the DeepSeek OCR plugin."""

from __future__ import annotations

from enum import Enum
from typing import ClassVar, Literal

from docling.datamodel.pipeline_options import (
    OcrOptions,
    PictureDescriptionBaseOptions,
)
from pydantic import ConfigDict, Field


class DeepseekPromptMode(str, Enum):
    """Available prompting strategies acknowledged by DeepSeek-OCR."""

    GROUNDING = "grounding"
    MARKDOWN = "markdown"
    TEXT = "text"


class DeepseekInferenceBackend(str, Enum):
    """Inference backends supported by the plugin."""

    TRANSFORMERS = "transformers"
    VLLM = "vllm"


class DeepseekOcrOptions(OcrOptions):
    """Options exposed to Docling users for configuring the DeepSeek engine."""

    kind: ClassVar[Literal["deepseek_ocr"]] = "deepseek_ocr"

    lang: list[str] = Field(
        default_factory=list,
        description=(
            "DeepSeek-OCR is multilingual without explicit language configuration. "
            "Values provided here are ignored but accepted for compatibility."
        ),
    )
    model_repo_id: str = Field(
        default="deepseek-ai/DeepSeek-OCR",
        description="Hugging Face repository identifier for the DeepSeek-OCR model.",
    )
    prompt_mode: DeepseekPromptMode = Field(
        default=DeepseekPromptMode.GROUNDING,
        description="Prompt template selection that controls output format.",
    )
    prompt_overrides: dict[str, str] = Field(
        default_factory=dict,
        description="Override specific prompt templates; keys correspond to prompt modes.",
    )
    inference_backend: DeepseekInferenceBackend = Field(
        default=DeepseekInferenceBackend.TRANSFORMERS,
        description="Model execution backend.",
    )
    device: str | None = Field(
        default="cuda",
        description="Torch device string; defaults to GPU when available.",
    )
    dtype: str = Field(
        default="bfloat16",
        description="Torch dtype passed to the model initialization.",
    )
    max_new_tokens: int = Field(
        default=2048,
        description="Maximum tokens generated during inference.",
        ge=1,
    )
    temperature: float = Field(
        default=0.0,
        description="Sampling temperature for decoding.",
        ge=0.0,
    )
    do_sample: bool = Field(
        default=False,
        description="Enable stochastic decoding.",
    )
    crop_mode: bool = Field(
        default=True,
        description="Enable DeepSeek's internal crop mode for higher resolution tiling.",
    )
    base_size: int = Field(
        default=1024,
        description="DeepSeek base size parameter controlling initial scaling.",
        ge=1,
    )
    image_size: int = Field(
        default=640,
        description="DeepSeek inference image size.",
        ge=64,
    )
    timeout_s: float | None = Field(
        default=None,
        description="Optional timeout for inference calls.",
        ge=0.0,
    )
    save_results: bool = Field(
        default=False,
        description="Persist DeepSeek intermediate artifacts to disk when available.",
    )
    output_path: str | None = Field(
        default=None,
        description="Directory path for DeepSeek outputs when `save_results` is enabled.",
    )
    vllm_tensor_parallel_size: int = Field(
        default=1,
        description="Tensor parallelism degree when using vLLM backend.",
        ge=1,
    )
    hf_token: str | None = Field(
        default=None,
        description="Optional Hugging Face token for gated models.",
    )
    trust_remote_code: bool = Field(
        default=True,
        description="Allow loading custom model code from the repository.",
    )
    tokenizer_kwargs: dict[str, object] = Field(
        default_factory=dict,
        description="Additional kwargs forwarded to `AutoTokenizer.from_pretrained`.",
    )
    model_kwargs: dict[str, object] = Field(
        default_factory=dict,
        description="Additional kwargs forwarded to the underlying model loader.",
    )
    attn_implementation: str = Field(
        default="flash_attention_2",
        description="Attention implementation hint passed to the model (`flash_attention_2`, `sdpa`, ...).",
    )
    page_scale: float = Field(
        default=2.0,
        description="Scale factor applied when rasterizing PDF regions for inference.",
        ge=1.0,
        le=4.0,
    )

    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )


# Common base fields for all DeepSeek models
_DEEPSEEK_COMMON_FIELDS = {
    "model_repo_id": "deepseek-ai/DeepSeek-OCR",
    "device": "cuda",
    "dtype": "bfloat16",
    "attn_implementation": "flash_attention_2",
    "trust_remote_code": True,
}


class DeepseekPictureDescriptionOptions(PictureDescriptionBaseOptions):
    """Options for DeepSeek-based picture description."""

    kind: ClassVar[Literal["deepseek"]] = "deepseek"

    model_repo_id: str = Field(
        default="deepseek-ai/DeepSeek-OCR",
        description="Hugging Face repository identifier for the DeepSeek-OCR model.",
    )
    prompt: str = Field(
        default="Describe this image in detail. Focus on the main content, any text visible, and the overall context.",
        description="Prompt for image description.",
    )
    device: str | None = Field(
        default="cuda",
        description="Torch device string; defaults to GPU when available.",
    )
    dtype: str = Field(
        default="bfloat16",
        description="Torch dtype passed to the model initialization.",
    )
    max_new_tokens: int = Field(
        default=512,
        description="Maximum tokens generated during inference.",
        ge=1,
    )
    temperature: float = Field(
        default=0.0,
        description="Sampling temperature for decoding.",
        ge=0.0,
    )
    do_sample: bool = Field(
        default=False,
        description="Enable stochastic decoding.",
    )
    hf_token: str | None = Field(
        default=None,
        description="Optional Hugging Face token for gated models.",
    )
    trust_remote_code: bool = Field(
        default=True,
        description="Allow loading custom model code from the repository.",
    )
    attn_implementation: str = Field(
        default="flash_attention_2",
        description="Attention implementation hint passed to the model.",
    )
    crop_mode: bool = Field(
        default=True,
        description="Enable DeepSeek's internal crop mode for higher resolution tiling.",
    )
    base_size: int = Field(
        default=1024,
        description="DeepSeek base size parameter controlling initial scaling.",
        ge=1,
    )
    image_size: int = Field(
        default=640,
        description="DeepSeek inference image size.",
        ge=64,
    )

    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )
