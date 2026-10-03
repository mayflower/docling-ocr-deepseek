#!/usr/bin/env python3
"""Debug script for DeepSeek picture description."""

import io
import logging
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image


logging.basicConfig(level=logging.DEBUG)
_log = logging.getLogger(__name__)


def test_picture_description():
    """Test picture description directly with the model."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_repo = "deepseek-ai/DeepSeek-OCR"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_repo, trust_remote_code=True)

    print("Loading model...")
    model = AutoModel.from_pretrained(
        model_repo,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model = model.eval().cuda()

    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.eos_token_id
    if model.config.eos_token_id is None:
        model.config.eos_token_id = tokenizer.eos_token_id

    # Create a simple test image
    print("\nCreating test image...")
    test_img = Image.new("RGB", (200, 200), color="white")
    # Draw something on it
    from PIL import ImageDraw

    draw = ImageDraw.Draw(test_img)
    draw.rectangle([20, 20, 180, 180], outline="blue", width=3)
    draw.text((50, 90), "TEST", fill="black")

    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = Path(tmpdir) / "test.png"
        test_img.save(img_path, format="PNG")
        output_dir = Path(tmpdir) / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)

        prompt = "<image>\nDescribe this image in detail."

        print(f"\nPrompt: {prompt}")
        print(f"Image path: {img_path}")

        kwargs = {
            "prompt": prompt,
            "image_file": str(img_path),
            "output_path": str(output_dir),
            "base_size": 1024,
            "image_size": 640,
            "crop_mode": True,
            "test_compress": False,
            "save_results": False,
        }

        # Test 1: eval_mode=True
        print("\n--- Test 1: eval_mode=True ---")
        try:
            result = model.infer(tokenizer, **kwargs, eval_mode=True)
            print(f"Result type: {type(result)}")
            print(f"Result: {result!r}")
        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()

        # Test 2: eval_mode=False (streaming)
        print("\n--- Test 2: eval_mode=False (streaming) ---")
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                result2 = model.infer(tokenizer, **kwargs, eval_mode=False)
            captured = buf.getvalue()
            print(f"Result type: {type(result2)}")
            print(f"Result: {result2!r}")
            print(f"Captured stdout:\n{captured[:2000]}")
        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()

        # Test 3: Check model.infer signature
        print("\n--- Test 3: Check model.infer signature ---")
        import inspect

        try:
            sig = inspect.signature(model.infer)
            print(f"Signature: {sig}")
        except Exception as e:
            print(f"Could not get signature: {e}")

        # Test 4: Try different prompts
        print("\n--- Test 4: Different prompts ---")
        prompts_to_test = [
            "<image>\nDescribe this image.",
            "<image>\nWhat is shown in this image?",
            "<image>\nOCR this image.",
        ]

        for test_prompt in prompts_to_test:
            print(f"\nPrompt: {test_prompt}")
            kwargs["prompt"] = test_prompt
            try:
                result = model.infer(tokenizer, **kwargs, eval_mode=True)
                print(f"  Result: {repr(result)[:200] if result else 'None/Empty'}")
            except Exception as e:
                print(f"  Error: {e}")


if __name__ == "__main__":
    test_picture_description()
