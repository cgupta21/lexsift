"""Phase 03B full-suite FP32 vs INT8 ONNX parity validation and production bundle preparation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import brier_score_loss, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from calibrate_detector import compute_ece_and_reliability, load_jsonl
from detector_engine import MAX_MODEL_TOKENS, MODEL_ID, MODEL_REVISION, clean_text


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def run_ort(
    onnx_path: Path, tokenizer: Any, texts: list[str]
) -> tuple[np.ndarray, np.ndarray, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probs: list[float] = []
    logit_diffs: list[float] = []
    latencies: list[float] = []

    for i, raw in enumerate(texts):
        prepared = clean_text(raw)
        enc = tokenizer(prepared, return_tensors="np", truncation=True, max_length=MAX_MODEL_TOKENS)
        feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        t0 = time.perf_counter()
        logits = sess.run(None, feed)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i >= 2:
            latencies.append(dt_ms)
        soft = softmax_np(logits)
        probs.append(float(soft[0, 1]))
        logit_diffs.append(float(logits[0, 1] - logits[0, 0]))

    return (
        np.array(probs, dtype=np.float64),
        np.array(logit_diffs, dtype=np.float64),
        float(np.mean(latencies)) if latencies else 0.0,
    )


def main() -> None:
    prod_dir = Path("research/onnx_exports/fakespot-roberta-prod")
    prod_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = prod_dir / "model_fp32.onnx"
    int8_path = prod_dir / "model_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.save_pretrained(prod_dir)

    if not fp32_path.exists() or not int8_path.exists():
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        model.config.save_pretrained(prod_dir)
        model = model.float().cpu().eval()

        if not fp32_path.exists():
            dummy = tokenizer("Sample text for ONNX export.", return_tensors="pt")
            torch.onnx.export(
                model,
                (dummy["input_ids"], dummy["attention_mask"]),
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
            onnx.checker.check_model(str(fp32_path))

        if not int8_path.exists():
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QInt8,
            )

    test_rows = load_jsonl(Path("research/datasets/test_v2_predictions.jsonl"))
    texts = [r["text"] for r in test_rows]
    y_true = np.array([r["label"] for r in test_rows], dtype=int)

    cal_res = json.loads(Path("research/results/calibration_results.json").read_text(encoding="utf-8"))
    thr_ai = float(cal_res["fitted_params"]["thr_ai_target_1pct_fpr_cal"])
    thr_human = float(cal_res["fitted_params"]["thr_human_target_5pct_fnr_cal"])
    temp = float(cal_res["fitted_params"]["temperature"])

    fp32_p, fp32_ld, fp32_ms = run_ort(fp32_path, tokenizer, texts)
    int8_p, int8_ld, int8_ms = run_ort(int8_path, tokenizer, texts)

    # Apply temperature scaling if selected, else raw
    method = cal_res["selected_method_from_cal_cv"]
    if method == "temperature":
        from scipy.special import expit

        fp32_cal = expit(fp32_ld / temp)
        int8_cal = expit(int8_ld / temp)
    else:
        fp32_cal = fp32_p
        int8_cal = int8_p

    agree_05 = float(np.mean((fp32_p >= 0.5) == (int8_p >= 0.5)))

    def three_class_vec(p: np.ndarray) -> np.ndarray:
        return np.where(p >= thr_ai, 2, np.where(p <= thr_human, 0, 1))

    agree_3class = float(np.mean(three_class_vec(fp32_cal) == three_class_vec(int8_cal)))

    fp32_brier = round(float(brier_score_loss(y_true, fp32_cal)), 4)
    int8_brier = round(float(brier_score_loss(y_true, int8_cal)), 4)
    fp32_ece, _ = compute_ece_and_reliability(y_true, fp32_cal)
    int8_ece, _ = compute_ece_and_reliability(y_true, int8_cal)

    h_mask = y_true == 0
    a_mask = y_true == 1

    out = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "test_n": len(test_rows),
        "calibration_method_applied": method,
        "fp32_bytes": fp32_path.stat().st_size,
        "fp32_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "fp32_sha256": sha256_file(fp32_path),
        "int8_bytes": int8_path.stat().st_size,
        "int8_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "int8_sha256": sha256_file(int8_path),
        "classification_agreement_0_5": round(agree_05, 4),
        "classification_agreement_3class": round(agree_3class, 4),
        "mean_abs_prob_diff": round(float(np.mean(np.abs(fp32_p - int8_p))), 6),
        "max_abs_prob_diff": round(float(np.max(np.abs(fp32_p - int8_p))), 6),
        "fp32_auroc": round(float(roc_auc_score(y_true, fp32_p)), 4),
        "int8_auroc": round(float(roc_auc_score(y_true, int8_p)), 4),
        "fp32_brier_cal": fp32_brier,
        "int8_brier_cal": int8_brier,
        "fp32_ece_cal": fp32_ece,
        "int8_ece_cal": int8_ece,
        "fp32_fpr_at_0_5": round(float(np.mean(fp32_p[h_mask] >= 0.5)), 4),
        "int8_fpr_at_0_5": round(float(np.mean(int8_p[h_mask] >= 0.5)), 4),
        "fp32_recall_at_0_5": round(float(np.mean(fp32_p[a_mask] >= 0.5)), 4),
        "int8_recall_at_0_5": round(float(np.mean(int8_p[a_mask] >= 0.5)), 4),
        "fp32_fpr_at_thr_ai": round(float(np.mean(fp32_cal[h_mask] >= thr_ai)), 4),
        "int8_fpr_at_thr_ai": round(float(np.mean(int8_cal[h_mask] >= thr_ai)), 4),
        "fp32_recall_at_thr_ai": round(float(np.mean(fp32_cal[a_mask] >= thr_ai)), 4),
        "int8_recall_at_thr_ai": round(float(np.mean(int8_cal[a_mask] >= thr_ai)), 4),
        "fp32_cpu_ms_per_sample": round(fp32_ms, 2),
        "int8_cpu_ms_per_sample": round(int8_ms, 2),
    }

    out_path = Path("research/results/quantization_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
