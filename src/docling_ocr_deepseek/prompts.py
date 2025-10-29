"""Prompt templates and helpers for DeepSeek-OCR."""

from __future__ import annotations

from typing import Dict

from .options import DeepseekPromptMode

# Default prompt templates curated from the DeepSeek-OCR documentation
# and integration notes. They can be overridden via options.
DEFAULT_PROMPTS: Dict[DeepseekPromptMode, str] = {
    DeepseekPromptMode.GROUNDING: (
        "<image>\n"
        "<|grounding|>\n"
        "You are extracting text with layout awareness. "
        "Return a sequence of spans wrapped with <|ref|>text<|/ref|> tokens and "
        "the associated detection boxes using <|det|>[[x1,y1,x2,y2]]<|/det|>. "
        "Coordinates must be normalized between 0 and 1 relative to the image. "
        "Preserve reading order."
    ),
    DeepseekPromptMode.MARKDOWN: (
        "<image>\n"
        "<|grounding|>Convert the document to markdown."
    ),
    DeepseekPromptMode.TEXT: (
        "<image>\n"
        "Free OCR."
    ),
}


def resolve_prompt(
    mode: DeepseekPromptMode, overrides: Dict[str, str]
) -> str:
    """Return the prompt string for the requested mode."""
    if overrides:
        candidate = overrides.get(mode.value)
        if candidate:
            return candidate
    return DEFAULT_PROMPTS[mode]
