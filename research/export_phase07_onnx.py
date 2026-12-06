import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "onnx_exports" / "phase07_finetuned_candidate"
OUT_DIR = ROOT / "onnx_exports" / "phase07_finetuned_candidate_int8"
EVAL_PATH = ROOT / "datasets" / "phase07_dev_eval.jsonl"
CAL_JSON = ROOT / "results" / "phase07_finetune_eval.json"


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + float(np.exp(-z)))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(SRC_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(SRC_DIR))
    model.eval()

    dummy = tokenizer("Sample text for ONNX export.", return_tensors="pt")
    fp32_path = OUT_DIR / "model_fp32.onnx"
    int8_path = OUT_DIR / "model_int8.onnx"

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
        opset_version=14,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    cal_info = json.loads(CAL_JSON.read_text(encoding="utf-8"))
    coef = float(cal_info["platt_coef"])
    intercept = float(cal_info["platt_intercept"])
    thr_ai = float(cal_info["thr_ai"])
    thr_h = float(cal_info["thr_h"])

    rows = [json.loads(l) for l in EVAL_PATH.open("r", encoding="utf-8") if l.strip()]
    max_prob_diff = 0.0
    int8_probs = []
    latencies_ms = []

    for r in rows:
        enc = tokenizer(r["text"], truncation=True, max_length=512, return_tensors="np")
        feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        l_fp32 = sess_fp32.run(None, feed)[0][0]
        t0 = time.perf_counter()
        l_int8 = sess_int8.run(None, feed)[0][0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        p_fp32 = sigmoid(coef * float(l_fp32[1] - l_fp32[0]) + intercept)
        p_int8 = sigmoid(coef * float(l_int8[1] - l_int8[0]) + intercept)
        max_prob_diff = max(max_prob_diff, abs(p_fp32 - p_int8))
        int8_probs.append(p_int8)

    y = np.array([r["label"] for r in rows], dtype=int)
    p = np.array(int8_probs, dtype=float)
    fp = int(np.sum((p >= thr_ai) & (y == 0)))
    hn = int(np.sum((p <= thr_h) & (y == 0)))
    tp = int(np.sum((p >= thr_ai) & (y == 1)))
    covered = int(np.sum((p >= thr_ai) | (p <= thr_h)))

    summary = {
        "fp32_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "max_prob_diff_fp32_vs_int8": round(max_prob_diff, 4),
        "int8_mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "int8_p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "int8_fpr": round(fp / max(1, int(np.sum(y == 0))), 4),
        "int8_ai_recall": round(tp / max(1, int(np.sum(y == 1))), 4),
        "int8_human_specificity": round(hn / max(1, int(np.sum(y == 0))), 4),
        "int8_coverage": round(covered / len(rows), 4),
        "int8_auroc": round(float(roc_auc_score(y, p)), 4),
    }
    (ROOT / "results" / "phase07_onnx_parity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ONNX_INT8_PARITY:", json.dumps(summary))


if __name__ == "__main__":
    main()
