"""Phase 13D Quantization Parity & Candidate Comparison on cal.jsonl + dev_eval.jsonl."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from backend.pipeline import (
    PLATT_COEF,
    PLATT_INTERCEPT,
    THR_AI_LIKE,
    THR_HUMAN_LIKE,
    build_token_windows,
    compute_deduplicated_token_weights,
)
from research.phase12d.calibration import _sigmoid
from research.phase12d.preprocessing import clean_text_lex013
from research.phase13c.eval_utils import evaluate_all_slices, fit_and_select_thresholds

ROOT = Path(__file__).resolve().parent.parent.parent
P13B_DIR = ROOT / "research" / "datasets" / "phase13b"
EXPORT_DIR = ROOT / "research" / "onnx_exports" / "phase13d_t2_seed2"
PROD_INT8 = ROOT / "research" / "hf_dist_bundle" / "model_int8.onnx"
TOK_PATH = EXPORT_DIR / "tokenizer.json"
P13C_RES = ROOT / "research" / "results" / "phase13c" / "phase13c_results.json"
OUT_JSON = ROOT / "research" / "results" / "phase13d" / "quantization_comparison.json"


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _run_onnx_margins(onnx_path: Path, tok: Tokenizer, rows: list[dict[str, Any]]) -> tuple[list[float], float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    margins: list[float] = []
    t0 = time.perf_counter()
    for r in rows:
        cleaned = clean_text_lex013(r["text"].strip())
        ids = list(tok.encode(cleaned, add_special_tokens=False).ids)
        wins, _ = build_token_windows(ids, window_content_tokens=510, overlap_tokens=64, max_windows=120)
        if not wins:
            wins = [{"windowIndex": 0, "tokenStart": 0, "tokenEnd": len(ids), "tokenIds": ids[:510]}]
        wts = compute_deduplicated_token_weights(wins)
        w_sum = sum(wts) or 1.0
        m_acc = 0.0
        for w, wt in zip(wins, wts):
            seq = [0] + list(w["tokenIds"])[:510] + [2]
            arr = np.array([seq], dtype=np.int64)
            mask = np.ones_like(arr, dtype=np.int64)
            lg = sess.run(["logits"], {"input_ids": arr, "attention_mask": mask})[0][0]
            m_acc += (float(lg[1]) - float(lg[0])) * wt / w_sum
        margins.append(float(m_acc))
    mean_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(rows)), 2)
    return margins, mean_ms


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    tok.no_truncation()

    cal_rows = _load(P13B_DIR / "cal.jsonl")
    dev_rows = _load(P13B_DIR / "dev_eval.jsonl")
    p13c = json.loads(P13C_RES.read_text("utf-8"))

    # 1. T2_seed2 ONNX FP32
    fp32_cal_m, _ = _run_onnx_margins(EXPORT_DIR / "model_fp32.onnx", tok, cal_rows)
    fp32_dev_m, fp32_ms = _run_onnx_margins(EXPORT_DIR / "model_fp32.onnx", tok, dev_rows)
    a32, b32, th32, ta32 = fit_and_select_thresholds(
        fp32_cal_m, [int(r["label"]) for r in cal_rows], [int(r["word_count"]) for r in cal_rows], max_cal_fpr=0.005
    )
    fp32_eval = evaluate_all_slices(dev_rows, fp32_dev_m, a32, b32, th32, ta32)

    # 2. T2_seed2 ONNX INT8
    int8_cal_m, _ = _run_onnx_margins(EXPORT_DIR / "model_int8.onnx", tok, cal_rows)
    int8_dev_m, int8_ms = _run_onnx_margins(EXPORT_DIR / "model_int8.onnx", tok, dev_rows)

    # INT8 evaluated with FP32 calibration vs INT8-recalibrated on cal.jsonl
    int8_using_fp32_cal = evaluate_all_slices(dev_rows, int8_dev_m, a32, b32, th32, ta32)
    a8, b8, th8, ta8 = fit_and_select_thresholds(
        int8_cal_m, [int(r["label"]) for r in cal_rows], [int(r["word_count"]) for r in cal_rows], max_cal_fpr=0.005
    )
    int8_recal_eval = evaluate_all_slices(dev_rows, int8_dev_m, a8, b8, th8, ta8)

    # Margin & score parity FP32 vs INT8
    margin_diffs = [abs(x - y) for x, y in zip(fp32_dev_m, int8_dev_m)]
    fp32_probs = [_sigmoid(a32 * m + b32) for m in fp32_dev_m]
    int8_probs_recal = [_sigmoid(a8 * m + b8) for m in int8_dev_m]
    int8_probs_same_cal = [_sigmoid(a32 * m + b32) for m in int8_dev_m]

    def _cls(p: float, wc: int, th: float, ta: float) -> str:
        if wc < 50:
            return "Uncertain"
        return "AI-like" if p >= ta else ("Human-like" if p <= th else "Uncertain")

    agree_same_cal = sum(
        1 for p1, p2, r in zip(fp32_probs, int8_probs_same_cal, dev_rows)
        if _cls(p1, r["word_count"], th32, ta32) == _cls(p2, r["word_count"], th32, ta32)
    )
    agree_recal = sum(
        1 for p1, p2, r in zip(fp32_probs, int8_probs_recal, dev_rows)
        if _cls(p1, r["word_count"], th32, ta32) == _cls(p2, r["word_count"], th8, ta8)
    )

    # 3. Frozen deployed Fakespot INT8 (with prod calibration)
    prod_dev_m, prod_ms = _run_onnx_margins(PROD_INT8, tok, dev_rows)
    prod_eval = evaluate_all_slices(dev_rows, prod_dev_m, PLATT_COEF, PLATT_INTERCEPT, THR_HUMAN_LIKE, THR_AI_LIKE)

    # Freeze INT8 calibration config
    cal_int8_cfg = {
        "method": "platt",
        "plattCoef": round(a8, 6),
        "plattIntercept": round(b8, 6),
        "thrHumanLike": th8,
        "thrAiLike": ta8,
        "minRecommendedWords": 50,
    }
    (EXPORT_DIR / "calibration_int8.json").write_text(json.dumps(cal_int8_cfg, indent=2), encoding="utf-8")

    report = {
        "quantizationParityDevEval": {
            "count": len(dev_rows),
            "maxAbsMarginDiff": round(max(margin_diffs), 4),
            "meanAbsMarginDiff": round(sum(margin_diffs) / len(margin_diffs), 4),
            "maxAbsProbDiffSameCal": round(max(abs(x - y) for x, y in zip(fp32_probs, int8_probs_same_cal)), 4),
            "meanAbsProbDiffSameCal": round(sum(abs(x - y) for x, y in zip(fp32_probs, int8_probs_same_cal)) / len(dev_rows), 4),
            "classAgreementSameCal": round(agree_same_cal / len(dev_rows), 4),
            "classAgreementRecalibrated": round(agree_recal / len(dev_rows), 4),
        },
        "calibrations": {
            "t2Seed2Fp32Cal": {"plattCoef": round(a32, 6), "plattIntercept": round(b32, 6), "thrHuman": th32, "thrAi": ta32},
            "t2Seed2Int8Cal": cal_int8_cfg,
        },
        "candidates": {
            "deployedFakespotInt8": {"meanMs": prod_ms, **prod_eval},
            "recalibratedT0Fp32": p13c["T0"]["calFittedDevEval"],
            "t2Seed2PyTorchFp32": p13c["T2_seed2"]["calFittedDevEval"],
            "t2Seed2OnnxFp32": {"meanMs": fp32_ms, **fp32_eval},
            "t2Seed2OnnxInt8_fp32Cal": {"meanMs": int8_ms, **int8_using_fp32_cal},
            "t2Seed2OnnxInt8_recal": {"meanMs": int8_ms, **int8_recal_eval},
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("QUANTIZATION COMPARISON COMPLETE.")
    print("PARITY:", json.dumps(report["quantizationParityDevEval"], indent=2))
    for k, v in report["candidates"].items():
        el = v["eligible50wPlus"]
        ov = v["overall"]
        print(f"  {k:28s}: ov_rec={ov['aiRecall']} ov_fpr={ov['explicitFpr']} ov_hrec={ov['humanRecognitionRate']} | el_rec={el['aiRecall']} el_hrec={el['humanRecognitionRate']} el_cov={el['classificationCoverage']} el_auroc={el['auroc']}")


if __name__ == "__main__":
    main()
