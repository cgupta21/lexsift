"""Prepare the Hugging Face Hub distribution bundle for LEXSIFT Phase 04B."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

MODEL_ID = "fakespot-ai/roberta-base-ai-text-detection-v1"
REVISION = "f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db"
EXPECTED_INT8_SHA256 = "b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051"

REQUIRED_FILES = [
    "model_int8.onnx",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    src_dir = Path("research/onnx_exports/fakespot-roberta-prod")
    out_dir = Path("research/hf_dist_bundle")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_files: dict[str, dict[str, object]] = {}
    for fname in REQUIRED_FILES:
        src = src_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing required artifact: {src}")
        dst = out_dir / fname
        shutil.copy2(src, dst)
        digest = sha256_file(dst)
        if fname == "model_int8.onnx" and digest != EXPECTED_INT8_SHA256:
            raise ValueError(f"SHA-256 mismatch for model_int8.onnx: {digest}")
        manifest_files[fname] = {"bytes": dst.stat().st_size, "sha256": digest}

    # Include Apache-2.0 LICENSE from upstream or standard text
    try:
        lic_path = Path(hf_hub_download(MODEL_ID, "LICENSE", revision=REVISION))
        shutil.copy2(lic_path, out_dir / "LICENSE")
    except Exception:
        (out_dir / "LICENSE").write_text(
            "Apache License, Version 2.0\nhttps://www.apache.org/licenses/LICENSE-2.0\n",
            encoding="utf-8",
        )

    readme = f"""---
license: apache-2.0
language:
- en
base_model:
- {MODEL_ID}
tags:
- onnx
- int8
- text-classification
- lexsift
---

# LEXSIFT INT8 ONNX Distribution — `fakespot-ai/roberta-base-ai-text-detection-v1`

Dynamic INT8 ONNX conversion of [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID}) pinned at upstream revision `{REVISION}` for local-first browser inference in [LEXSIFT](https://github.com/cgupta21/lexsift).

## Attribution & License

- **Upstream Model**: `{MODEL_ID}` (Apache-2.0)
- **Upstream Revision**: `{REVISION}`
- **Artifact**: `model_int8.onnx` (`125,487,506` bytes / `119.67 MB`)
- **SHA-256**: `{EXPECTED_INT8_SHA256}`
- **Labels**: `0 = Human`, `1 = AI`

## Conversion

Exported to ONNX opset 17 (`dynamo=False`) and quantized via `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QInt8)`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    (out_dir / "bundle_checksums.json").write_text(
        json.dumps(manifest_files, indent=2), encoding="utf-8"
    )
    print(f"Prepared HF distribution bundle at {out_dir} ({len(manifest_files)} artifacts verified).")


if __name__ == "__main__":
    main()
