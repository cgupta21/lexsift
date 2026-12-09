"""Reconcile Phase 13D measurements, INT8 disagreements, FPs, and control lineage isolation."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import onnxruntime as ort
from tokenizers import Tokenizer

from backend.pipeline import MAX_DOCUMENT_WINDOWS, RobertaOnnxEngine, _sigmoid, build_token_windows, compute_deduplicated_token_weights
from research.phase12d.preprocessing import validate_and_assess_input_lex013
from research.phase12e.hybrid import _infer_window_logits

ROOT = Path(__file__).resolve().parent.parent.parent
P13C_SPLITS = ROOT / "research" / "datasets" / "phase13c_splits"
P13B_DIR = ROOT / "research" / "datasets" / "phase13b"
EXPORT_DIR = ROOT / "research" / "onnx_exports" / "phase13d_t2_seed2"
Q_COMP_PATH = ROOT / "research" / "results" / "phase13d" / "quantization_comparison.json"
OUT_PATH = ROOT / "research" / "results" / "phase13e1" / "phase13d_reconciliation.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _lineage_keys(r: dict[str, Any]) -> set[str]:
    prov = r.get("provenance") or {}
    keys: set[str] = set()
    for field in ("lineage_group", "source_doc_id", "author_id", "prompt_family"):
        val = prov.get(field)
        if val:
            keys.add(f"{field}:{val}")
    return keys


def _load_engine(onnx_path: Path) -> RobertaOnnxEngine:
    eng = RobertaOnnxEngine()
    eng.tokenizer = Tokenizer.from_file(str(EXPORT_DIR / "tokenizer.json"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    eng.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    return eng


def _infer_doc(eng: RobertaOnnxEngine, text: str, cal: dict[str, Any], thr_h_key: str, thr_ai_key: str) -> dict[str, Any]:
    sf = validate_and_assess_input_lex013(text)
    assert eng.tokenizer is not None
    full_ids = list(eng.tokenizer.encode(sf.cleaned_text, add_special_tokens=False).ids)
    wins, _ = build_token_windows(full_ids, window_content_tokens=510, overlap_tokens=64, max_windows=MAX_DOCUMENT_WINDOWS)
    if not wins:
        wins = [{"windowIndex": 0, "tokenStart": 0, "tokenEnd": len(full_ids), "tokenIds": full_ids[:510]}]
    logits = [_infer_window_logits(eng, w["tokenIds"]) for w in wins]
    wts = compute_deduplicated_token_weights(wins)
    w_sum = sum(wts) or 1.0
    agg_h = sum(lg[0] * wt for lg, wt in zip(logits, wts)) / w_sum
    agg_a = sum(lg[1] * wt for lg, wt in zip(logits, wts)) / w_sum
    margin = agg_a - agg_h
    prob = _sigmoid(float(cal["plattCoef"]) * margin + float(cal["plattIntercept"]))
    cov_tokens = len({t for w in wins for t in range(w["tokenStart"], w["tokenEnd"])})
    cov_ratio = (cov_tokens / len(full_ids)) if full_ids else 0.0
    if sf.insufficient_length or sf.unsupported_language or cov_ratio < 0.75:
        verdict = "Uncertain"
    elif prob >= float(cal[thr_ai_key]):
        verdict = "AI-like"
    elif prob <= float(cal[thr_h_key]):
        verdict = "Human-like"
    else:
        verdict = "Uncertain"
    return {
        "margin": margin,
        "prob": prob,
        "verdict": verdict,
        "wordCount": sf.word_count,
        "eligible": (not sf.insufficient_length and not sf.unsupported_language and cov_ratio >= 0.75),
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    q_comp = json.loads(Q_COMP_PATH.read_text("utf-8"))
    dev_eval = _load_jsonl(P13B_DIR / "dev_eval.jsonl")

    # 1. Confirm denominators
    denoms = {}
    for name, c in q_comp["candidates"].items():
        denoms[name] = {
            "overallTotal": c["overall"].get("count"),
            "overallHuman": c["overall"].get("humanCount"),
            "overallAi": c["overall"].get("aiCount"),
            "eligibleTotal": c["eligible50wPlus"].get("count"),
            "eligibleHuman": c["eligible50wPlus"].get("humanCount"),
            "eligibleAi": c["eligible50wPlus"].get("aiCount"),
        }

    # 2. Per-record FP32 vs INT8 recalibrated comparison
    fp32_cal = q_comp["calibrations"]["t2Seed2Fp32Cal"]
    int8_cal = json.loads((EXPORT_DIR / "calibration_int8.json").read_text("utf-8"))

    eng_fp32 = _load_engine(EXPORT_DIR / "model_fp32.onnx")
    eng_int8 = _load_engine(EXPORT_DIR / "model_int8.onnx")

    disagreements = []
    int8_human_fps = []
    threshold_adjacent = []

    for r in dev_eval:
        res_fp32 = _infer_doc(eng_fp32, r["text"], fp32_cal, "thrHuman", "thrAi")
        res_int8 = _infer_doc(eng_int8, r["text"], int8_cal, "thrHumanLike", "thrAiLike")

        if res_fp32["verdict"] != res_int8["verdict"]:
            disagreements.append({
                "id": r["id"],
                "label": r["label"],
                "generator": (r.get("provenance") or {}).get("generator_model") or r.get("generator"),
                "category": r.get("category"),
                "wordCount": res_int8["wordCount"],
                "fp32Prob": round(res_fp32["prob"], 6),
                "fp32Verdict": res_fp32["verdict"],
                "int8Prob": round(res_int8["prob"], 6),
                "int8Verdict": res_int8["verdict"],
                "absMarginDiff": round(abs(res_fp32["margin"] - res_int8["margin"]), 4),
                "absProbDiff": round(abs(res_fp32["prob"] - res_int8["prob"]), 6),
            })

        if r["label"] == "human" and res_int8["verdict"] == "AI-like":
            int8_human_fps.append({
                "id": r["id"],
                "category": r.get("category"),
                "source": (r.get("provenance") or {}).get("source"),
                "wordCount": res_int8["wordCount"],
                "eligible": res_int8["eligible"],
                "fp32Prob": round(res_fp32["prob"], 6),
                "fp32Verdict": res_fp32["verdict"],
                "int8Prob": round(res_int8["prob"], 6),
                "int8Verdict": res_int8["verdict"],
                "marginFp32": round(res_fp32["margin"], 4),
                "marginInt8": round(res_int8["margin"], 4),
                "textPreview": r["text"][:220],
            })

        # Threshold-adjacent: within 0.05 of INT8 thresholds
        if (
            abs(res_int8["prob"] - float(int8_cal["thrHumanLike"])) <= 0.05
            or abs(res_int8["prob"] - float(int8_cal["thrAiLike"])) <= 0.05
        ):
            threshold_adjacent.append({
                "id": r["id"],
                "label": r["label"],
                "fp32Prob": round(res_fp32["prob"], 6),
                "int8Prob": round(res_int8["prob"], 6),
                "absProbDiff": round(abs(res_fp32["prob"] - res_int8["prob"]), 6),
                "fp32Verdict": res_fp32["verdict"],
                "int8Verdict": res_int8["verdict"],
            })

    # 3. Verify 77 mixed and 128 ai_assisted_human controls have zero train/cal lineage exposure
    train_rows = _load_jsonl(P13B_DIR / "train.jsonl")
    cal_rows = _load_jsonl(P13B_DIR / "cal.jsonl")
    controls = _load_jsonl(P13B_DIR / "controls.jsonl")

    train_cal_keys: set[str] = set()
    train_cal_hashes: set[str] = set()
    for r in train_rows + cal_rows:
        train_cal_keys |= _lineage_keys(r)
        train_cal_hashes.add(hashlib.sha256(_norm_text(r["text"]).encode("utf-8")).hexdigest())

    unexposed_mixed = []
    unexposed_assisted = []
    exposed_mixed = []
    for c in controls:
        keys = _lineage_keys(c)
        h = hashlib.sha256(_norm_text(c["text"]).encode("utf-8")).hexdigest()
        is_exposed = bool(keys & train_cal_keys) or (h in train_cal_hashes)
        if c.get("category") == "mixed_authorship":
            if is_exposed:
                exposed_mixed.append(c["id"])
            else:
                unexposed_mixed.append(c["id"])
        elif c.get("category") == "ai_assisted_human":
            if not is_exposed:
                unexposed_assisted.append(c["id"])

    out = {
        "denominators": denoms,
        "int8CalibrationFrozen": int8_cal,
        "fp32VsInt8DisagreementCount": len(disagreements),
        "fp32VsInt8Disagreements": disagreements,
        "int8HumanFalsePositivesCount": len(int8_human_fps),
        "int8HumanFalsePositives": int8_human_fps,
        "thresholdAdjacentCount": len(threshold_adjacent),
        "thresholdAdjacentMeanAbsProbDiff": round(
            sum(x["absProbDiff"] for x in threshold_adjacent) / max(1, len(threshold_adjacent)), 6
        ),
        "thresholdAdjacentMaxAbsProbDiff": round(
            max((x["absProbDiff"] for x in threshold_adjacent), default=0.0), 6
        ),
        "controlsLineageVerification": {
            "unexposedMixedCount": len(unexposed_mixed),
            "exposedMixedCount": len(exposed_mixed),
            "unexposedAiAssistedCount": len(unexposed_assisted),
            "zeroTrainCalOverlapConfirmed": (len(unexposed_mixed) == 77 and len(unexposed_assisted) == 128),
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "disagreementCount": len(disagreements),
        "int8HumanFpCount": len(int8_human_fps),
        "thresholdAdjacentCount": len(threshold_adjacent),
        "thresholdAdjacentMeanAbsProbDiff": out["thresholdAdjacentMeanAbsProbDiff"],
        "thresholdAdjacentMaxAbsProbDiff": out["thresholdAdjacentMaxAbsProbDiff"],
        "controlsLineageVerification": out["controlsLineageVerification"],
    }, indent=2))


if __name__ == "__main__":
    main()
