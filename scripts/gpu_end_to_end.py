from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists():
    sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from PIL import Image, ImageDraw, ImageFont

from docling_ocr_deepseek.deepseek_runner import DeepseekRunner
from docling_ocr_deepseek.options import DeepseekOcrOptions, DeepseekPromptMode


def _prepare_demo_image(path: Path) -> None:
    image = Image.new("RGB", (640, 512), color="white")
    draw = ImageDraw.Draw(image)
    text = "Docling OCR\nDeepSeek GPU Test"
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    draw.text((40, 80), text, fill="black", font=font)
    image.save(path, format="PNG")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is required for this test."

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        image_path = tmpdir_path / "demo.png"
        _prepare_demo_image(image_path)
        output_dir = tmpdir_path / "outputs"

        options = DeepseekOcrOptions(
            prompt_mode=DeepseekPromptMode.TEXT,
            base_size=512,
            image_size=512,
            crop_mode=False,
            save_results=False,
            output_path=str(output_dir),
            attn_implementation="eager",
        )
        runner = DeepseekRunner(options)

        result = runner.run(
            Image.open(image_path),
            prompt_mode=options.prompt_mode,
        )

    print("Raw model output:")
    print(result.raw_output)

    assert result.raw_output.strip(), "Expected non-empty output from DeepSeek-OCR."
    print("GPU end-to-end test completed.")


if __name__ == "__main__":
    main()
