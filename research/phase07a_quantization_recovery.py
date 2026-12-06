import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "onnx_exports" / "phase07_finetuned_candidate"
EXP_DIR = ROOT / "onnx_exports" / "phase07_finetuned_candidate_int8"
CAL_PATH = ROOT / "datasets" / "phase07_dev_cal.jsonl"
EVAL_PATH = ROOT / "datasets" / "phase07_dev_eval.jsonl"
OUT_JSON = ROOT / "results" / "phase07a_quantization_results.json"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]


def sigmoid_arr(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 4)


def run_onnx(sess: ort.InferenceSession, tokenizer: Any, rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[float]]:
    margins = []
    latencies = []
    for r in rows:
        enc = tokenizer(r["text"], truncation=True, max_length=512, return_tensors="np")
        feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        t0 = time.perf_counter()
        logits = sess.run(None, feed)[0][0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        margins.append(float(logits[1] - logits[0]))
    return np.array(margins, dtype=float), latencies


def select_thresholds_1pct(y_cal: np.ndarray, p_cal: np.ndarray) -> tuple[float, float]:
    h_probs = np.sort(p_cal[y_cal == 0])
    max_fp = max(0, int(math.floor(0.01 * len(h_probs))))
    thr_ai = float(h_probs[-1]) + 1e-4 if max_fp == 0 else float(h_probs[-(max_fp + 1)]) + 1e-4
    thr_ai = min(0.9995, max(0.5, thr_ai))

    a_probs = np.sort(p_cal[y_cal == 1])
    max_fn = max(0, int(math.floor(0.02 * len(a_probs))))
    thr_h = max(0.01, min(thr_ai - 0.05, float(a_probs[max_fn]) - 1e-4))
    return (round(thr_ai, 4), round(thr_h, 4))


def eval_probs(rows: list[dict[str, Any]], p: np.ndarray, thr_ai: float, thr_h: float) -> dict[str, Any]:
    y = np.array([r["label"] for r in rows], dtype=int)
    fp = int(np.sum((p >= thr_ai) & (y == 0)))
    hn = int(np.sum((p <= thr_h) & (y == 0)))
    tp = int(np.sum((p >= thr_ai) & (y == 1)))
    covered = int(np.sum((p >= thr_ai) | (p <= thr_h)))
    n_h = int(np.sum(y == 0))
    n_a = int(np.sum(y == 1))
    return {
        "n": len(rows),
        "humans_n": n_h,
        "ais_n": n_a,
        "fpr": round(fp / max(1, n_h), 4),
        "ai_recall": round(tp / max(1, n_a), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "human_specificity": round(hn / max(1, n_h), 4),
        "coverage": round(covered / max(1, len(rows)), 4),
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": compute_ece(y, p),
    }


def evaluate_calibration_methods(
    name: str,
    m_cal: np.ndarray,
    y_cal: np.ndarray,
    m_eval: np.ndarray,
    eval_rows: list[dict[str, Any]],
    p_fp32_eval: np.ndarray,
    size_mb: float,
    latencies: list[float],
) -> dict[str, Any]:
    results: dict[str, Any] = {
        "name": name,
        "size_mb": round(size_mb, 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
    }

    # 1. Platt scaling on quantized margins
    platt = LogisticRegression()
    platt.fit(m_cal.reshape(-1, 1), y_cal)
    p_cal_pl = platt.predict_proba(m_cal.reshape(-1, 1))[:, 1]
    p_ev_pl = platt.predict_proba(m_eval.reshape(-1, 1))[:, 1]
    thr_ai_pl, thr_h_pl = select_thresholds_1pct(y_cal, p_cal_pl)
    results["platt"] = {
        "coef": round(float(platt.coef_[0][0]), 4),
        "intercept": round(float(platt.intercept_[0]), 4),
        "thr_ai": thr_ai_pl,
        "thr_h": thr_h_pl,
        "max_prob_diff_vs_fp32": round(float(np.max(np.abs(p_ev_pl - p_fp32_eval))), 4),
        "mean_prob_diff_vs_fp32": round(float(np.mean(np.abs(p_ev_pl - p_fp32_eval))), 4),
        "dev_eval": eval_probs(eval_rows, p_ev_pl, thr_ai_pl, thr_h_pl),
    }

    # 2. Temperature scaling
    def nll_temp(t: float) -> float:
        p = np.clip(sigmoid_arr(m_cal / max(0.05, t)), 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_cal, p))

    opt = minimize_scalar(nll_temp, bounds=(0.1, 10.0), method="bounded")
    temp = float(opt.x)
    p_cal_t = sigmoid_arr(m_cal / temp)
    p_ev_t = sigmoid_arr(m_eval / temp)
    thr_ai_t, thr_h_t = select_thresholds_1pct(y_cal, p_cal_t)
    results["temperature"] = {
        "temperature": round(temp, 4),
        "thr_ai": thr_ai_t,
        "thr_h": thr_h_t,
        "dev_eval": eval_probs(eval_rows, p_ev_t, thr_ai_t, thr_h_t),
    }

    # 3. Isotonic regression
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(m_cal, y_cal)
    p_cal_iso = iso.predict(m_cal)
    p_ev_iso = iso.predict(m_eval)
    thr_ai_iso, thr_h_iso = select_thresholds_1pct(y_cal, p_cal_iso)
    results["isotonic"] = {
        "thr_ai": thr_ai_iso,
        "thr_h": thr_h_iso,
        "dev_eval": eval_probs(eval_rows, p_ev_iso, thr_ai_iso, thr_h_iso),
    }

    return results


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(SRC_DIR))
    cal_rows = load_jsonl(CAL_PATH)
    eval_rows = load_jsonl(EVAL_PATH)
    y_cal = np.array([r["label"] for r in cal_rows], dtype=int)

    fp32_path = EXP_DIR / "model_fp32.onnx"
    int8_dyn_path = EXP_DIR / "model_int8.onnx"

    # FP32 baseline on all 387 + 398
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    m_cal_fp32, _ = run_onnx(sess_fp32, tokenizer, cal_rows)
    m_eval_fp32, lat_fp32 = run_onnx(sess_fp32, tokenizer, eval_rows)
    platt_fp32 = LogisticRegression()
    platt_fp32.fit(m_cal_fp32.reshape(-1, 1), y_cal)
    p_cal_fp32 = platt_fp32.predict_proba(m_cal_fp32.reshape(-1, 1))[:, 1]
    p_eval_fp32 = platt_fp32.predict_proba(m_eval_fp32.reshape(-1, 1))[:, 1]
    thr_ai_fp32, thr_h_fp32 = select_thresholds_1pct(y_cal, p_cal_fp32)

    report: dict[str, Any] = {
        "fp32_all398": {
            "size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
            "thr_ai": thr_ai_fp32,
            "thr_h": thr_h_fp32,
            "dev_eval": eval_probs(eval_rows, p_eval_fp32, thr_ai_fp32, thr_h_fp32),
        },
        "candidates": [],
    }

    # Candidate 1: Existing dynamic INT8 recalibrated directly on dev_cal
    sess_int8 = ort.InferenceSession(str(int8_dyn_path), providers=["CPUExecutionProvider"])
    m_cal_q0, _ = run_onnx(sess_int8, tokenizer, cal_rows)
    m_eval_q0, lat_q0 = run_onnx(sess_int8, tokenizer, eval_rows)
    c0 = evaluate_calibration_methods(
        "int8_dynamic_recalibrated",
        m_cal_q0,
        y_cal,
        m_eval_q0,
        eval_rows,
        p_eval_fp32,
        int8_dyn_path.stat().st_size / (1024 * 1024),
        lat_q0,
    )
    report["candidates"].append(c0)
    print("C0_INT8_DYN_RECAL:", json.dumps(c0["platt"]), flush=True)

    # Pre-process FP32 ONNX for cleaner quantization
    prep_path = EXP_DIR / "model_fp32_prep.onnx"
    quant_pre_process(str(fp32_path), str(prep_path))

    # Candidate 2: Per-channel dynamic INT8
    int8_pc_path = EXP_DIR / "model_int8_per_channel.onnx"
    quantize_dynamic(
        model_input=str(prep_path),
        model_output=str(int8_pc_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    sess_pc = ort.InferenceSession(str(int8_pc_path), providers=["CPUExecutionProvider"])
    m_cal_pc, _ = run_onnx(sess_pc, tokenizer, cal_rows)
    m_eval_pc, lat_pc = run_onnx(sess_pc, tokenizer, eval_rows)
    c1 = evaluate_calibration_methods(
        "int8_per_channel",
        m_cal_pc,
        y_cal,
        m_eval_pc,
        eval_rows,
        p_eval_fp32,
        int8_pc_path.stat().st_size / (1024 * 1024),
        lat_pc,
    )
    report["candidates"].append(c1)
    print("C1_INT8_PER_CHANNEL:", json.dumps(c1["platt"]), flush=True)

    # Candidate 3: Selective quantization (exclude classifier + layer 11 MatMuls + embeddings)
    model_proto = onnx.load(str(prep_path))
    exclude_nodes = [
        n.name
        for n in model_proto.graph.node
        if n.name
        and (
            "classifier" in n.name
            or "layer.11" in n.name
            or "layer.10" in n.name
            or "embeddings" in n.name
        )
    ]
    int8_sel_path = EXP_DIR / "model_int8_selective.onnx"
    quantize_dynamic(
        model_input=str(prep_path),
        model_output=str(int8_sel_path),
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=exclude_nodes,
    )
    sess_sel = ort.InferenceSession(str(int8_sel_path), providers=["CPUExecutionProvider"])
    m_cal_sel, _ = run_onnx(sess_sel, tokenizer, cal_rows)
    m_eval_sel, lat_sel = run_onnx(sess_sel, tokenizer, eval_rows)
    c2 = evaluate_calibration_methods(
        "int8_selective_exclude_top2_cls",
        m_cal_sel,
        y_cal,
        m_eval_sel,
        eval_rows,
        p_eval_fp32,
        int8_sel_path.stat().st_size / (1024 * 1024),
        lat_sel,
    )
    report["candidates"].append(c2)
    print("C2_INT8_SELECTIVE:", json.dumps(c2["platt"]), flush=True)

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
