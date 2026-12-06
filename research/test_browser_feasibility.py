"""Test ONNX export, INT8 dynamic quantization, numerical parity, and browser feasibility."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

TARGETS = [
    {
        "model_id": "fakespot-ai/roberta-base-ai-text-detection-v1",
        "short_name": "fakespot-roberta",
        "max_length": 512,
        "ai_index": 1,
    },
    {
        "model_id": "rasbt/ai-text-detector-modernbert",
        "short_name": "rasbt-modernbert",
        "max_length": 512,
        "ai_index": 1,
    },
    {
        "model_id": "openai-community/roberta-base-openai-detector",
        "short_name": "openai-roberta",
        "max_length": 512,
        "ai_index": 0,
    },
]


def load_test_subset(limit: int = 200) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open("research/datasets/test.jsonl", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) >= limit:
                    break
    return rows


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def run_ort_session(
    onnx_path: Path,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    ai_index: int,
    use_token_type_ids: bool,
) -> tuple[np.ndarray, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in sess.get_inputs()}

    probs: list[float] = []
    latencies: list[float] = []
    for i, text in enumerate(texts):
        enc = tokenizer(text, return_tensors="np", truncation=True, max_length=max_length)
        feed: dict[str, Any] = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        if use_token_type_ids and "token_type_ids" in input_names and "token_type_ids" in enc:
            feed["token_type_ids"] = enc["token_type_ids"].astype(np.int64)

        t0 = time.perf_counter()
        logits = sess.run(None, feed)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i > 0:  # skip first warmup
            latencies.append(dt_ms)
        soft = softmax_np(logits)
        probs.append(float(soft[0, ai_index]))

    return np.array(probs, dtype=np.float64), float(np.mean(latencies)) if latencies else 0.0


def test_model(spec: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    model_id = spec["model_id"]
    short_name = spec["short_name"]
    max_length = spec["max_length"]
    ai_index = spec["ai_index"]

    out_dir = Path("research/onnx_exports") / short_name
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32.onnx"
    int8_path = out_dir / "model_int8.onnx"

    print(f"\n=== Browser feasibility: {model_id} ===")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model = model.float().cpu().eval()

    texts = [r["text"] for r in rows]
    y_true = np.array([r["label"] for r in rows], dtype=int)

    # PyTorch FP32 reference
    pt_probs: list[float] = []
    with torch.no_grad():
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            logits = model(**enc).logits
            soft = torch.softmax(logits, dim=-1)
            pt_probs.append(float(soft[0, ai_index].item()))
    pt_arr = np.array(pt_probs, dtype=np.float64)

    # Export ONNX FP32
    dummy = tokenizer("Sample text for ONNX export.", return_tensors="pt")
    input_names = ["input_ids", "attention_mask"]
    inputs_tuple: tuple[Any, ...] = (dummy["input_ids"], dummy["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }

    export_err = None
    try:
        torch.onnx.export(
            model,
            inputs_tuple,
            str(fp32_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(str(fp32_path))
    except Exception as exc:  # noqa: BLE001
        export_err = str(exc)

    if export_err:
        return {"model_id": model_id, "onnx_export_ok": False, "error": export_err}

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    fp32_probs, fp32_ms = run_ort_session(fp32_path, tokenizer, texts, max_length, ai_index, False)

    # Dynamic INT8 quantization
    quant_err = None
    int8_mb = None
    int8_probs = None
    int8_ms = None
    try:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )
        int8_mb = int8_path.stat().st_size / (1024 * 1024)
        int8_probs, int8_ms = run_ort_session(int8_path, tokenizer, texts, max_length, ai_index, False)
    except Exception as exc:  # noqa: BLE001
        quant_err = str(exc)

    pt_auc = float(roc_auc_score(y_true, pt_arr))
    pt_acc = float(accuracy_score(y_true, (pt_arr >= 0.5).astype(int)))
    fp32_auc = float(roc_auc_score(y_true, fp32_probs))
    fp32_acc = float(accuracy_score(y_true, (fp32_probs >= 0.5).astype(int)))

    res: dict[str, Any] = {
        "model_id": model_id,
        "onnx_export_ok": True,
        "subset_n": len(rows),
        "pytorch_fp32_auroc": round(pt_auc, 4),
        "pytorch_fp32_acc": round(pt_acc, 4),
        "onnx_fp32_mb": round(fp32_mb, 2),
        "onnx_fp32_auroc": round(fp32_auc, 4),
        "onnx_fp32_acc": round(fp32_acc, 4),
        "onnx_fp32_mean_abs_diff": round(float(np.mean(np.abs(pt_arr - fp32_probs))), 6),
        "onnx_fp32_cpu_ms": round(fp32_ms, 2),
        "fits_cloudflare_pages_25mib_single_file": False,
    }

    if int8_probs is not None and int8_mb is not None and int8_ms is not None:
        int8_auc = float(roc_auc_score(y_true, int8_probs))
        int8_acc = float(accuracy_score(y_true, (int8_probs >= 0.5).astype(int)))
        res.update(
            {
                "onnx_int8_ok": True,
                "onnx_int8_mb": round(int8_mb, 2),
                "onnx_int8_auroc": round(int8_auc, 4),
                "onnx_int8_acc": round(int8_acc, 4),
                "onnx_int8_mean_abs_diff_vs_fp32": round(
                    float(np.mean(np.abs(pt_arr - int8_probs))), 6
                ),
                "onnx_int8_cpu_ms": round(int8_ms, 2),
                "fits_cloudflare_pages_25mib_single_file": int8_mb <= 25.0,
            }
        )
    else:
        res.update({"onnx_int8_ok": False, "onnx_int8_error": quant_err})

    return res


def main() -> None:
    rows = load_test_subset(200)
    results = [test_model(spec, rows) for spec in TARGETS]
    out_path = Path("research/results/browser_feasibility.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
