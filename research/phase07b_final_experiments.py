import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from transformers import AutoTokenizer

from phase07_experiments import extract_linguistic_features
from phase07a_quantization_recovery import (
    CAL_PATH,
    EVAL_PATH,
    EXP_DIR,
    SRC_DIR,
    compute_ece,
    load_jsonl,
    run_onnx,
)

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "datasets" / "phase07_dev_train.jsonl"
OUT_JSON = ROOT / "results" / "phase07b_final_experiments.json"


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


class TextCalibrationReader(CalibrationDataReader):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any) -> None:
        self.samples = []
        for r in rows:
            enc = tokenizer(r["text"], truncation=True, max_length=512, return_tensors="np")
            self.samples.append({
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            })
        self.idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.samples):
            return None
        s = self.samples[self.idx]
        self.idx += 1
        return s


def eval_with_ci(rows: list[dict[str, Any]], p: np.ndarray, thr_ai: float, thr_h: float) -> dict[str, Any]:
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
        "fpr_ci95": wilson_ci(fp, n_h),
        "ai_recall": round(tp / max(1, n_a), 4),
        "ai_recall_ci95": wilson_ci(tp, n_a),
        "precision": round(tp / max(1, tp + fp), 4),
        "human_specificity": round(hn / max(1, n_h), 4),
        "coverage": round(covered / max(1, len(rows)), 4),
        "auroc": round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) == 2 else None,
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": compute_ece(y, p),
    }


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(SRC_DIR))
    train_rows = load_jsonl(TRAIN_PATH)
    cal_rows = load_jsonl(CAL_PATH)
    eval_rows = load_jsonl(EVAL_PATH)

    y_tr = np.array([r["label"] for r in train_rows], dtype=int)
    y_cal = np.array([r["label"] for r in cal_rows], dtype=int)

    int8_path = EXP_DIR / "model_int8.onnx"
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    m_cal_q, _ = run_onnx(sess_int8, tokenizer, cal_rows)
    m_eval_q, lat_q = run_onnx(sess_int8, tokenizer, eval_rows)

    results: dict[str, Any] = {}

    # B1: Conservative INT8-specific Platt calibration (strict 0-FP threshold on dev_cal)
    platt = LogisticRegression()
    platt.fit(m_cal_q.reshape(-1, 1), y_cal)
    p_cal_pl = platt.predict_proba(m_cal_q.reshape(-1, 1))[:, 1]
    p_eval_pl = platt.predict_proba(m_eval_q.reshape(-1, 1))[:, 1]

    h_cal = np.sort(p_cal_pl[y_cal == 0])
    a_cal = np.sort(p_cal_pl[y_cal == 1])
    thr_ai_0fp = min(0.9995, float(h_cal[-1]) + 1e-4)
    thr_h_2fn = max(0.01, float(a_cal[max(0, int(math.floor(0.02 * len(a_cal))))]) - 1e-4)

    results["B1_c0_conservative_0fp_cal"] = {
        "size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "coef": round(float(platt.coef_[0][0]), 4),
        "intercept": round(float(platt.intercept_[0]), 4),
        "thr_ai": round(thr_ai_0fp, 4),
        "thr_h": round(thr_h_2fn, 4),
        "dev_eval": eval_with_ci(eval_rows, p_eval_pl, thr_ai_0fp, thr_h_2fn),
    }
    print("B1_CONSERVATIVE_C0:", json.dumps(results["B1_c0_conservative_0fp_cal"]), flush=True)

    # B2: C0 INT8 + Exp D Linguistic Features
    m_tr_q, _ = run_onnx(sess_int8, tokenizer, train_rows[:300])
    x_tr_d = np.array([[m_tr_q[i]] + extract_linguistic_features(train_rows[i]["text"]) for i in range(300)])
    x_ca_d = np.array([[m_cal_q[i]] + extract_linguistic_features(cal_rows[i]["text"]) for i in range(len(cal_rows))])
    x_ev_d = np.array([[m_eval_q[i]] + extract_linguistic_features(eval_rows[i]["text"]) for i in range(len(eval_rows))])

    lr_d = LogisticRegression(max_iter=500)
    lr_d.fit(x_tr_d, y_tr[:300])
    p_ca_d = lr_d.predict_proba(x_ca_d)[:, 1]
    p_ev_d = lr_d.predict_proba(x_ev_d)[:, 1]

    h_ca_d = np.sort(p_ca_d[y_cal == 0])
    a_ca_d = np.sort(p_ca_d[y_cal == 1])
    thr_ai_d = min(0.9995, float(h_ca_d[-1]) + 1e-4)
    thr_h_d = max(0.01, float(a_ca_d[max(0, int(math.floor(0.02 * len(a_ca_d))))]) - 1e-4)

    results["B2_c0_plus_linguistic_exp_d"] = {
        "size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "thr_ai": round(thr_ai_d, 4),
        "thr_h": round(thr_h_d, 4),
        "dev_eval": eval_with_ci(eval_rows, p_ev_d, thr_ai_d, thr_h_d),
    }
    print("B2_C0_EXP_D:", json.dumps(results["B2_c0_plus_linguistic_exp_d"]), flush=True)

    # B3: Static INT8 QDQ quantization using 100 representative train samples
    prep_path = EXP_DIR / "model_fp32_prep.onnx"
    static_path = EXP_DIR / "model_int8_static_qdq.onnx"
    reader = TextCalibrationReader(train_rows[:100], tokenizer)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(static_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
    )
    sess_st = ort.InferenceSession(str(static_path), providers=["CPUExecutionProvider"])
    m_cal_st, _ = run_onnx(sess_st, tokenizer, cal_rows)
    m_eval_st, lat_st = run_onnx(sess_st, tokenizer, eval_rows)

    pl_st = LogisticRegression()
    pl_st.fit(m_cal_st.reshape(-1, 1), y_cal)
    p_ca_st = pl_st.predict_proba(m_cal_st.reshape(-1, 1))[:, 1]
    p_ev_st = pl_st.predict_proba(m_eval_st.reshape(-1, 1))[:, 1]
    h_ca_st = np.sort(p_ca_st[y_cal == 0])
    a_ca_st = np.sort(p_ca_st[y_cal == 1])
    thr_ai_st = min(0.9995, float(h_ca_st[-1]) + 1e-4)
    thr_h_st = max(0.01, float(a_ca_st[max(0, int(math.floor(0.02 * len(a_ca_st))))]) - 1e-4)

    results["B3_static_qdq_int8"] = {
        "size_mb": round(static_path.stat().st_size / (1024 * 1024), 2),
        "mean_latency_ms": round(float(np.mean(lat_st)), 2),
        "thr_ai": round(thr_ai_st, 4),
        "thr_h": round(thr_h_st, 4),
        "dev_eval": eval_with_ci(eval_rows, p_ev_st, thr_ai_st, thr_h_st),
    }
    print("B3_STATIC_QDQ:", json.dumps(results["B3_static_qdq_int8"]), flush=True)

    # Per-domain breakdown for B1
    by_dom: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(eval_rows):
        by_dom[str(r.get("slice_tag", "unknown"))].append(idx)
    results["B1_by_slice"] = {
        sl: eval_with_ci([eval_rows[i] for i in idxs], p_eval_pl[idxs], thr_ai_0fp, thr_h_2fn)
        for sl, idxs in sorted(by_dom.items())
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
