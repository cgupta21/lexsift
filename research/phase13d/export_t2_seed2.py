"""Merges T2_seed2 LoRA weights, verifies PyTorch parity, and exports ONNX FP32 + INT8."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from research.phase13c.train_candidates import LoRALinear, MODEL_ID, MODEL_REV, TOKENIZER_DIR

ROOT = Path(__file__).resolve().parent.parent.parent
CKPT_PATH = ROOT / "research" / "weights" / "phase13c" / "T2_seed2" / "best_state.pt"
OUT_DIR = ROOT / "research" / "onnx_exports" / "phase13d_t2_seed2"
REPORT_JSON = ROOT / "research" / "results" / "phase13d" / "export_manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)

    state = torch.load(CKPT_PATH, map_location="cpu")
    has_unmerged_lora = any("lora_a" in k for k in state.keys())
    print("Checkpoint has unmerged LoRA:", has_unmerged_lora, flush=True)

    # 1. Build unmerged LoRA model and load checkpoint
    unmerged = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=MODEL_REV, local_files_only=True, use_kernels=False)
    for layer in unmerged.roberta.encoder.layer:
        layer.attention.self.query = LoRALinear(layer.attention.self.query, r=8, alpha=16, dropout=0.0)
        layer.attention.self.value = LoRALinear(layer.attention.self.value, r=8, alpha=16, dropout=0.0)
    unmerged.load_state_dict(state)
    unmerged.eval()

    # 2. Build clean merged standard RoBERTa model
    merged = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=MODEL_REV, local_files_only=True, use_kernels=False)
    merged_state: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if ".lora_a" in k or ".lora_b" in k:
            continue
        if k.endswith(".base.weight"):
            prefix = k[: -len(".base.weight")]
            lora_a = state[f"{prefix}.lora_a"]
            lora_b = state[f"{prefix}.lora_b"]
            scale = 16.0 / 8.0
            delta = (lora_a @ lora_b).T * scale
            merged_state[f"{prefix}.weight"] = (v + delta).clone()
        elif k.endswith(".base.bias"):
            prefix = k[: -len(".base.bias")]
            merged_state[f"{prefix}.bias"] = v.clone()
        else:
            merged_state[k] = v.clone()
    merged.load_state_dict(merged_state)
    merged.eval()

    # 3. Verify merged vs unmerged PyTorch parity
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    sample_texts = [
        "We evaluate empirical scaling laws across diverse benchmark corpora.",
        "I tried fixing the old kitchen sink yesterday and ended up soaking the floor.",
        "The architectural specification defines stateless request routing across edge nodes.",
    ]
    enc = tokenizer(sample_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        u_logits = unmerged(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy()
        m_logits = merged(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.numpy()
    merge_max_diff = float(np.max(np.abs(u_logits - m_logits)))
    print(f"Merged vs Unmerged max abs logit diff: {merge_max_diff:.8f}", flush=True)
    assert merge_max_diff < 1e-4, f"Merge parity failed: {merge_max_diff}"

    # 4. Export ONNX FP32 with dynamic batch & sequence length
    fp32_path = OUT_DIR / "model_fp32.onnx"
    dummy_ids = enc["input_ids"][:1]
    dummy_mask = enc["attention_mask"][:1]
    torch.onnx.export(
        merged,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # 5. Quantize dynamically to INT8 (matching beta.5)
    int8_path = OUT_DIR / "model_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    # 6. Copy tokenizer & config artifacts
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(TOKENIZER_DIR / fname, OUT_DIR / fname)

    # Verify ONNX FP32 & INT8 run cleanly on sample_texts
    for tag, p in (("fp32", fp32_path), ("int8", int8_path)):
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        out = sess.run(["logits"], {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()})[0]
        diff = float(np.max(np.abs(out - m_logits)))
        print(f"ONNX {tag} vs PyTorch max abs logit diff on 3 samples: {diff:.6f}", flush=True)

    manifest = {
        "sourceCheckpointSha256": _sha256(CKPT_PATH),
        "hadUnmergedLora": has_unmerged_lora,
        "mergedVsUnmergedMaxLogitDiff": round(merge_max_diff, 8),
        "id2label": merged.config.id2label,
        "artifacts": {
            fname: {
                "bytes": (OUT_DIR / fname).stat().st_size,
                "mib": round((OUT_DIR / fname).stat().st_size / (1024 ** 2), 2),
                "sha256": _sha256(OUT_DIR / fname),
            }
            for fname in ("model_fp32.onnx", "model_int8.onnx", "config.json", "tokenizer.json", "tokenizer_config.json")
        },
    }
    REPORT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("EXPORT COMPLETE:", json.dumps(manifest["artifacts"], indent=2))


if __name__ == "__main__":
    main()
