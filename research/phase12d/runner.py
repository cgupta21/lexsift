"""Checkpointed, resumable Phase 12D model comparison and calibration runner."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil
from tokenizers import Tokenizer

from backend.pipeline import (
    MAX_DOCUMENT_WINDOWS,
    MIN_CONFIDENT_WINDOW_TOKENS,
    PLATT_COEF,
    PLATT_INTERCEPT,
    THR_AI_LIKE,
    THR_HUMAN_LIKE,
    _find_window_char_range,
    apply_platt_calibration,
    build_token_windows,
    clean_text,
    compute_deduplicated_token_weights,
    validate_and_assess_input,
)
from research.phase12a.metrics import (
    compute_auroc,
    compute_binary_metrics,
    compute_passage_metrics,
    wilson_ci,
)
from research.phase12a.schema import BenchmarkRecord
from research.phase12c.strategies import _split_segments_with_tokens
from research.phase12d.calibration import (
    _sigmoid,
    apply_isotonic,
    evaluate_calibrated_probs,
    fit_isotonic,
    fit_length_aware_platt,
    fit_platt,
    fit_temperature,
    select_conservative_thresholds,
)
from research.phase12d.partitions import build_phase12d_splits
from research.phase12d.preprocessing import clean_text_lex013, validate_and_assess_input_lex013

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "research" / "results" / "phase12d"
CKPT_DIR = OUT_DIR / "checkpoints"
HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"


@dataclass(frozen=True)
class ModelCandidate:
    id: str
    onnx_path: Path
    tokenizer_path: Path
    strategy: str  # "fixed510" | "adap256"
    preprocessing: str  # "orig" | "lex013"
    inverted_labels: bool = False  # True for openai-roberta (0=AI, 1=Human)
    bos_token: str | None = None
    eos_token: str | None = None


def _resolve_hf_snapshot(repo_dir: str) -> Path:
    return next((HF_CACHE / repo_dir / "snapshots").iterdir())


def get_candidates() -> list[ModelCandidate]:
    mb_snap = _resolve_hf_snapshot("models--rasbt--ai-text-detector-modernbert")
    oa_snap = _resolve_hf_snapshot("models--openai-community--roberta-base-openai-detector")
    b2_tok = ROOT / "research" / "onnx_exports" / "phase07_finetuned_candidate" / "tokenizer.json"
    b2_dir = ROOT / "research" / "onnx_exports" / "phase07_finetuned_candidate_int8"
    prod_onnx = ROOT / "research" / "hf_dist_bundle" / "model_int8.onnx"
    prod_tok = ROOT / "research" / "hf_dist_bundle" / "tokenizer.json"

    return [
        ModelCandidate("prod_510_orig", prod_onnx, prod_tok, "fixed510", "orig"),
        ModelCandidate("prod_510_lex013", prod_onnx, prod_tok, "fixed510", "lex013"),
        ModelCandidate("prod_adap256_lex013", prod_onnx, prod_tok, "adap256", "lex013"),
        ModelCandidate("b2_int8_510_lex013", b2_dir / "model_int8.onnx", b2_tok, "fixed510", "lex013"),
        ModelCandidate("b2_int8_adap256_lex013", b2_dir / "model_int8.onnx", b2_tok, "adap256", "lex013"),
        ModelCandidate("b2_fp32_510_lex013", b2_dir / "model_fp32.onnx", b2_tok, "fixed510", "lex013"),
        ModelCandidate(
            "modernbert_int8_510_lex013",
            ROOT / "research" / "onnx_exports" / "rasbt-modernbert" / "model_int8.onnx",
            mb_snap / "tokenizer.json",
            "fixed510",
            "lex013",
            bos_token="[CLS]",
            eos_token="[SEP]",
        ),
        ModelCandidate(
            "openai_int8_510_lex013",
            ROOT / "research" / "onnx_exports" / "openai-roberta" / "model_int8.onnx",
            oa_snap / "tokenizer.json",
            "fixed510",
            "lex013",
            inverted_labels=True,
        ),
    ]


def _run_candidate_on_records(
    cand: ModelCandidate,
    records: list[BenchmarkRecord],
    split_tag: str,
) -> list[dict[str, Any]]:
    ckpt_file = CKPT_DIR / f"{cand.id}__{split_tag}.jsonl"
    if ckpt_file.exists():
        rows = [json.loads(l) for l in ckpt_file.read_text("utf-8").splitlines() if l.strip()]
        if len(rows) == len(records):
            print(f"[RESUME] {cand.id} ({split_tag}): {len(rows)} records loaded from checkpoint.", flush=True)
            return rows

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(cand.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(cand.tokenizer_path))
    tokenizer.no_truncation()

    bos_id = tokenizer.token_to_id(cand.bos_token) if cand.bos_token else 0
    eos_id = tokenizer.token_to_id(cand.eos_token) if cand.eos_token else 2
    if bos_id is None:
        bos_id = 0
    if eos_id is None:
        eos_id = 2

    # Helper adapter reusing _split_segments_with_tokens for adap256
    class _ShimEngine:
        def __init__(self, tok: Tokenizer) -> None:
            self.tokenizer = tok

    shim = _ShimEngine(tokenizer)
    results: list[dict[str, Any]] = []

    for rec in records:
        t0 = time.perf_counter()
        try:
            sg = (
                validate_and_assess_input(rec.text)
                if cand.preprocessing == "orig"
                else validate_and_assess_input_lex013(rec.text)
            )
            cleaned = (
                clean_text(rec.text.strip())
                if cand.preprocessing == "orig"
                else clean_text_lex013(rec.text.strip())
            )
            if cand.strategy == "fixed510":
                full_ids = list(tokenizer.encode(cleaned, add_special_tokens=False).ids)
                total_tokens = len(full_ids)
                wins, _ = build_token_windows(full_ids, 510, 64, MAX_DOCUMENT_WINDOWS)
            else:
                wins, total_tokens = _split_segments_with_tokens(shim, rec.text, "adaptive", 256, 0)

            weights = compute_deduplicated_token_weights(wins)
            passages: list[dict[str, Any]] = []
            w_margin_sum = 0.0
            total_w = 0.0
            search_from = 0
            has_ai = has_hu = False
            min_p, max_p = 1.0, 0.0

            for idx, win in enumerate(wins):
                wids = win["tokenIds"]
                inp = np.array([[bos_id, *wids, eos_id]], dtype=np.int64)
                mask = np.ones_like(inp, dtype=np.int64)
                logits = session.run(None, {"input_ids": inp, "attention_mask": mask})[0][0]
                if cand.inverted_labels:
                    la, lh = float(logits[0]), float(logits[1])
                else:
                    lh, la = float(logits[0]), float(logits[1])

                tok_c = win["tokenEnd"] - win["tokenStart"]
                uw = weights[idx] if idx < len(weights) else float(tok_c)
                p_ai = apply_platt_calibration(lh, la)
                short_w = len(wins) > 1 and tok_c < MIN_CONFIDENT_WINDOW_TOKENS
                w_cls = "Uncertain"
                if not short_w and not sg.insufficient_length and not sg.unsupported_language:
                    if p_ai >= THR_AI_LIKE:
                        w_cls = "AI-like"
                        has_ai = True
                    elif p_ai <= THR_HUMAN_LIKE:
                        w_cls = "Human-like"
                        has_hu = True
                if not short_w:
                    min_p = min(min_p, p_ai)
                    max_p = max(max_p, p_ai)
                ew = uw * 0.25 if short_w else uw
                w_margin_sum += (la - lh) * ew
                total_w += ew

                dec = tokenizer.decode(wids, skip_special_tokens=True)
                so, eo = _find_window_char_range(dec, rec.text, search_from, win["tokenStart"], win["tokenEnd"], total_tokens)
                search_from = eo
                passages.append(
                    {
                        "windowIndex": win["windowIndex"],
                        "startOffset": so,
                        "endOffset": eo,
                        "classification": w_cls,
                        "aiProbability": round(p_ai, 4),
                    }
                )

            avg_margin = w_margin_sum / total_w if total_w > 0 else 0.0
            cal_p = _sigmoid(PLATT_COEF * avg_margin + PLATT_INTERCEPT)
            het = len(wins) > 1 and ((has_ai and has_hu) or ((max_p - min_p) >= 0.55))
            cls = "Uncertain"
            if not sg.insufficient_length and not sg.unsupported_language and not het:
                if cal_p >= THR_AI_LIKE:
                    cls = "AI-like"
                elif cal_p <= THR_HUMAN_LIKE:
                    cls = "Human-like"

            results.append(
                {
                    "id": rec.id,
                    "authorship_category": rec.authorship_category,
                    "writing_style": rec.writing_style,
                    "length_bucket": rec.length_bucket,
                    "wordCount": sg.word_count,
                    "margin": round(avg_margin, 6),
                    "calibratedAiProb": round(cal_p, 4),
                    "classification": cls,
                    "heterogeneous": het,
                    "passages": passages,
                    "passageBoundaries": [
                        {"start_char": b.start_char, "end_char": b.end_char, "authorship_label": b.authorship_label}
                        for b in rec.passage_boundaries
                    ],
                    "processingTimeMs": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": None,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "id": rec.id,
                    "authorship_category": rec.authorship_category,
                    "writing_style": rec.writing_style,
                    "length_bucket": rec.length_bucket,
                    "wordCount": rec.word_count,
                    "margin": 0.0,
                    "calibratedAiProb": None,
                    "classification": "Uncertain",
                    "heterogeneous": False,
                    "passages": [],
                    "passageBoundaries": [],
                    "processingTimeMs": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": str(exc),
                }
            )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_file.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")
    rss_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    print(f"[DONE] {cand.id} ({split_tag}): n={len(results)}, rss={rss_mb} MB", flush=True)
    return results


def _binary_margins_labels(rows: list[dict[str, Any]]) -> tuple[list[float], list[int], list[int]]:
    margins, labels, wcs = [], [], []
    for r in rows:
        if r["authorship_category"] in {"human", "raw_ai", "paraphrased_ai"} and r["error"] is None:
            margins.append(float(r["margin"]))
            labels.append(0 if r["authorship_category"] == "human" else 1)
            wcs.append(int(r["wordCount"]))
    return margins, labels, wcs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = build_phase12d_splits(max_cal_binary=200, max_sel_binary=280, max_sel_mixed=80)
    cal_split: list[BenchmarkRecord] = splits["calSplit"]
    sel_split: list[BenchmarkRecord] = splits["selSplit"]
    candidates = get_candidates()

    # Stage 1: Evaluate all candidates on sel_split; run cal_split for shortlisted candidates
    sel_results: dict[str, list[dict[str, Any]]] = {}
    cal_results: dict[str, list[dict[str, Any]]] = {}
    model_summaries: list[dict[str, Any]] = []

    for cand in candidates:
        # Skip cal_split on b2_fp32 (used only for quantization parity on sel_split)
        if cand.id != "b2_fp32_510_lex013":
            cal_results[cand.id] = _run_candidate_on_records(cand, cal_split, "cal")
        sel_rows = _run_candidate_on_records(cand, sel_split, "sel")
        sel_results[cand.id] = sel_rows

        bm = compute_binary_metrics(sel_rows)
        pm = compute_passage_metrics(sel_rows)
        err_cnt = sum(1 for r in sel_rows if r["error"] is not None)
        lats = [r["processingTimeMs"] for r in sel_rows]
        model_summaries.append(
            {
                "id": cand.id,
                "onnxMb": round(cand.onnx_path.stat().st_size / (1024 * 1024), 2),
                "tokMb": round(cand.tokenizer_path.stat().st_size / (1024 * 1024), 2),
                "strategy": cand.strategy,
                "preprocessing": cand.preprocessing,
                "errorCount": err_cnt,
                "meanLatencyMs": round(sum(lats) / max(1, len(lats)), 2),
                "binary": bm,
                "passageMetrics": pm,
            }
        )

    # Calibration comparison for prod_510_lex013, b2_int8_510_lex013, and b2_int8_adap256_lex013
    cal_comparisons: dict[str, Any] = {}
    for cid in ("prod_510_lex013", "b2_int8_510_lex013", "b2_int8_adap256_lex013"):
        cm, cy, cwc = _binary_margins_labels(cal_results[cid])
        sm, sy, swc = _binary_margins_labels(sel_results[cid])

        a_platt, b_platt = fit_platt(cm, cy)
        temp_t = fit_temperature(cm, cy)
        iso_curve = fit_isotonic(cm, cy)
        len_platt = fit_length_aware_platt(cm, cwc, cy)

        methods = {
            "prod_platt": ([_sigmoid(PLATT_COEF * m + PLATT_INTERCEPT) for m in cm], [_sigmoid(PLATT_COEF * m + PLATT_INTERCEPT) for m in sm]),
            "fitted_platt": ([_sigmoid(a_platt * m + b_platt) for m in cm], [_sigmoid(a_platt * m + b_platt) for m in sm]),
            "temperature": ([_sigmoid(m / temp_t) for m in cm], [_sigmoid(m / temp_t) for m in sm]),
            "isotonic": ([apply_isotonic(m, iso_curve) for m in cm], [apply_isotonic(m, iso_curve) for m in sm]),
            "length_aware_platt": (
                [_sigmoid((len_platt["lt150"][0] if wc < 150 else len_platt["ge150"][0]) * m + (len_platt["lt150"][1] if wc < 150 else len_platt["ge150"][1])) for m, wc in zip(cm, cwc)],
                [_sigmoid((len_platt["lt150"][0] if wc < 150 else len_platt["ge150"][0]) * m + (len_platt["lt150"][1] if wc < 150 else len_platt["ge150"][1])) for m, wc in zip(sm, swc)],
            ),
        }

        comp: dict[str, Any] = {"params": {"platt": [a_platt, b_platt], "temp": temp_t, "lenPlatt": len_platt}}
        for mname, (cp, sp) in methods.items():
            th_opt, ta_opt = select_conservative_thresholds(cp, cy, cwc, max_cal_fpr=0.01)
            comp[mname] = {
                "prodThresholds": evaluate_calibrated_probs(sp, sy, swc, THR_HUMAN_LIKE, THR_AI_LIKE),
                "calSelectedThresholds": evaluate_calibrated_probs(sp, sy, swc, th_opt, ta_opt),
            }
        cal_comparisons[cid] = comp

    # Quantization delta: b2_int8 vs b2_fp32 on sel_split
    int8_probs = [r["calibratedAiProb"] for r in sel_results["b2_int8_510_lex013"] if r["calibratedAiProb"] is not None]
    fp32_probs = [r["calibratedAiProb"] for r in sel_results["b2_fp32_510_lex013"] if r["calibratedAiProb"] is not None]
    quant_delta = {
        "maxAbsProbDiff": round(max((abs(a - b) for a, b in zip(int8_probs, fp32_probs)), default=0.0), 4),
        "meanAbsProbDiff": round(sum(abs(a - b) for a, b in zip(int8_probs, fp32_probs)) / max(1, len(int8_probs)), 4),
    }

    # Short-text 5-bucket breakdown for prod_510_lex013 vs b2_int8_510_lex013
    short_buckets: dict[str, Any] = {}
    for cid in ("prod_510_lex013", "b2_int8_510_lex013"):
        rows = sel_results[cid]
        b_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            wc = r["wordCount"]
            bk = "<50w" if wc < 50 else ("50-99w" if wc < 100 else ("100-299w" if wc < 300 else ("300-799w" if wc < 800 else "800+w")))
            b_map[bk].append(r)
        short_buckets[cid] = {bk: compute_binary_metrics(b_map[bk]) for bk in ("<50w", "50-99w", "100-299w", "300-799w", "800+w") if b_map[bk]}

    final_report = {
        "splitSummary": {
            "trainExposedExcluded": splits["trainExposedExcluded"],
            "calSplitCount": len(cal_split),
            "selSplitCount": len(sel_split),
        },
        "models": model_summaries,
        "calibrationComparison": cal_comparisons,
        "b2QuantizationDelta": quant_delta,
        "lengthBreakdown5Buckets": short_buckets,
    }
    (OUT_DIR / "phase12d_report.json").write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")

    with (OUT_DIR / "phase12d_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "onnx_mb", "strategy", "prep", "errors", "ai_recall", "explicit_fpr", "human_recog", "coverage", "auroc", "ece", "passage_f1", "boundary_iou", "mean_ms"])
        for m in model_summaries:
            b, pm = m["binary"], m["passageMetrics"]
            w.writerow([m["id"], m["onnxMb"], m["strategy"], m["preprocessing"], m["errorCount"], b.get("aiRecall"), b.get("explicitFpr"), b.get("humanRecognitionRate"), b.get("classificationCoverage"), b.get("auroc"), b.get("ece"), pm.get("passageF1"), pm.get("meanBoundaryIoU"), m["meanLatencyMs"]])

    print("PHASE 12D COMPLETE. Saved phase12d_report.json and phase12d_comparison.csv.", flush=True)


if __name__ == "__main__":
    main()
