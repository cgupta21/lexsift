"""Phase 12E benchmark runner comparing hybrid vs fixed510 vs adaptive256 on selSplit."""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import re
from pathlib import Path
from typing import Any

import onnxruntime as ort
import psutil
from tokenizers import Tokenizer

from backend.pipeline import RobertaOnnxEngine
from research.phase12a.metrics import (
    compute_binary_metrics,
    compute_passage_metrics,
    wilson_ci,
)
from research.phase12d.partitions import build_phase12d_splits
from research.phase12e.hybrid import run_hybrid_inference

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "research" / "results" / "phase12e"
CKPT_DIR = OUT_DIR / "checkpoints"
P12D_CKPT_DIR = ROOT / "research" / "results" / "phase12d" / "checkpoints"
MODEL_PATH = ROOT / "research" / "hf_dist_bundle" / "model_int8.onnx"
TOKENIZER_PATH = ROOT / "research" / "hf_dist_bundle" / "tokenizer.json"

_WORD_CHAR_RE = re.compile(r"[\w]", re.UNICODE)


def _is_word_char(ch: str) -> bool:
    return bool(ch) and ch != "_" and bool(_WORD_CHAR_RE.match(ch))


def _check_source_mapping_invariants(text: str, res: dict[str, Any]) -> dict[str, int]:
    """Verifies LEX-007 invariants: zero mid-word cuts, zero overlaps, exact text reconstruction."""
    spans = res.get("spans") or []
    mid_word = 0
    overlap = 0
    for p in res.get("passages") or []:
        s, e = int(p["startOffset"]), int(p["endOffset"])
        if 0 < s < len(text) and _is_word_char(text[s]) and _is_word_char(text[s - 1]):
            mid_word += 1
        if 0 < e < len(text) and _is_word_char(text[e - 1]) and _is_word_char(text[e]):
            mid_word += 1

    prev_end = 0
    reconstructed = []
    for sp in spans:
        s, e = int(sp["startOffset"]), int(sp["endOffset"])
        if s < prev_end:
            overlap += 1
        prev_end = e
        reconstructed.append(sp["text"])

    lossless_ok = 1 if (not spans or "".join(reconstructed) == text) else 0
    return {"midWordCuts": mid_word, "spanOverlaps": overlap, "losslessOk": lossless_ok}


def _evaluate_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    binary = compute_binary_metrics(rows)
    passage = compute_passage_metrics(rows)

    mixed_preds = [r for r in rows if r["authorship_category"] == "mixed_authorship"]
    het_count = sum(1 for r in mixed_preds if r.get("heterogeneous"))
    n_mixed = len(mixed_preds)
    tp = binary["tp"]
    fp = binary["fp"]
    n_h = fp + binary["tn"] + binary["abstainedHuman"]
    n_a = tp + binary["fn"] + binary["abstainedAi"]

    latencies = sorted(float(r.get("totalMs") or r.get("processingTimeMs") or 0.0) for r in rows)
    n_lat = len(latencies)
    p50 = latencies[n_lat // 2] if n_lat else 0.0
    p95 = latencies[min(n_lat - 1, int(n_lat * 0.95))] if n_lat else 0.0
    mean_ms = sum(latencies) / n_lat if n_lat else 0.0

    return {
        "binary": binary,
        "passageMetrics": passage,
        "mixedHeterogeneousCount": het_count,
        "mixedTotalCount": n_mixed,
        "mixedHeterogeneousRate": round(het_count / n_mixed, 4) if n_mixed else 0.0,
        "aiRecallCi95": wilson_ci(tp, n_a),
        "explicitFprCi95": wilson_ci(fp, n_h),
        "humanRecogCi95": wilson_ci(binary["tn"], n_h),
        "latency": {"meanMs": round(mean_ms, 2), "p50Ms": round(p50, 2), "p95Ms": round(p95, 2)},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    splits = build_phase12d_splits()
    sel_split = splits["selSplit"]
    corpus_map = {r.id: r for r in sel_split}

    # Load Phase 12D checkpoints for fixed510 and adap256 controls
    fixed_rows = [json.loads(l) for l in (P12D_CKPT_DIR / "prod_510_lex013__sel.jsonl").read_text("utf-8").splitlines() if l.strip()]
    adap_rows = [json.loads(l) for l in (P12D_CKPT_DIR / "prod_adap256_lex013__sel.jsonl").read_text("utf-8").splitlines() if l.strip()]

    hybrid_ckpt = CKPT_DIR / "hybrid_510_adap256_lex013__sel.jsonl"
    existing_hybrid: dict[str, dict[str, Any]] = {}
    if hybrid_ckpt.exists():
        for line in hybrid_ckpt.read_text("utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing_hybrid[obj["id"]] = obj

    if len(existing_hybrid) < len(sel_split):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        engine = RobertaOnnxEngine()
        engine.session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
        engine.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        engine.tokenizer.no_truncation()

        with hybrid_ckpt.open("a", encoding="utf-8") as fh:
            for rec in sel_split:
                if rec.id in existing_hybrid:
                    continue
                res = run_hybrid_inference(engine, rec.text)
                inv = _check_source_mapping_invariants(rec.text, res)
                row = {
                    "id": rec.id,
                    "authorship_category": rec.authorship_category,
                    "writing_style": rec.writing_style,
                    "length_bucket": rec.length_bucket,
                    "wordCount": res["wordCount"],
                    "margin": res["margin"],
                    "calibratedAiProb": res["calibratedAiProb"],
                    "classification": res["classification"],
                    "heterogeneous": res["heterogeneous"],
                    "passages": res["passages"],
                    "passageBoundaries": [dataclasses.asdict(pb) for pb in (rec.passage_boundaries or [])],
                    "docWindowsRun": res["docWindowsRun"],
                    "passageWindowsTotal": res["passageWindowsTotal"],
                    "passageWindowsReused": res["passageWindowsReused"],
                    "passageWindowsNew": res["passageWindowsNew"],
                    "selectiveSkipped": res["selectiveSkipped"],
                    "docInferenceMs": res["docInferenceMs"],
                    "passageInferenceMs": res["passageInferenceMs"],
                    "totalMs": res["totalMs"],
                    "invariants": inv,
                    "error": res["error"],
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                existing_hybrid[rec.id] = row

    hybrid_rows = [existing_hybrid[r.id] for r in sel_split]
    peak_rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

    fixed_eval = _evaluate_predictions(fixed_rows)
    adap_eval = _evaluate_predictions(adap_rows)
    hybrid_eval = _evaluate_predictions(hybrid_rows)

    # Reuse & invariant summaries
    total_doc_wins = sum(r["docWindowsRun"] for r in hybrid_rows)
    total_pas_wins = sum(r["passageWindowsTotal"] for r in hybrid_rows)
    total_reused = sum(r["passageWindowsReused"] for r in hybrid_rows)
    total_new = sum(r["passageWindowsNew"] for r in hybrid_rows)
    selective_skips = sum(1 for r in hybrid_rows if r["selectiveSkipped"])
    mid_word_cuts = sum(r["invariants"]["midWordCuts"] for r in hybrid_rows)
    span_overlaps = sum(r["invariants"]["spanOverlaps"] for r in hybrid_rows)
    lossless_failures = sum(1 for r in hybrid_rows if r["invariants"]["losslessOk"] != 1)

    report = {
        "splitCount": len(sel_split),
        "peakRssMb": peak_rss_mb,
        "candidates": {
            "prod_510_lex013": fixed_eval,
            "prod_adap256_lex013": adap_eval,
            "hybrid_510_adap256_lex013": hybrid_eval,
        },
        "hybridEfficiency": {
            "totalDocWindowsRun": total_doc_wins,
            "totalPassageWindows": total_pas_wins,
            "passageWindowsReused": total_reused,
            "passageWindowsNew": total_new,
            "reuseRate": round(total_reused / total_pas_wins, 4) if total_pas_wins else 0.0,
            "selectiveSkippedDocs": selective_skips,
            "meanDocMs": round(sum(r["docInferenceMs"] for r in hybrid_rows) / len(hybrid_rows), 2),
            "meanPassageMs": round(sum(r["passageInferenceMs"] for r in hybrid_rows) / len(hybrid_rows), 2),
        },
        "lex007Invariants": {
            "docsChecked": len(hybrid_rows),
            "midWordCuts": mid_word_cuts,
            "spanOverlaps": span_overlaps,
            "losslessFailures": lossless_failures,
        },
    }

    (OUT_DIR / "phase12e_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with (OUT_DIR / "phase12e_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "ai_recall", "explicit_fpr", "human_recog", "coverage", "sel_acc", "auroc", "ece", "passage_f1", "boundary_iou", "mixed_het_rate", "mean_ms"])
        for cid, ev in report["candidates"].items():
            b = ev["binary"]
            p = ev["passageMetrics"]
            w.writerow([
                cid, b["aiRecall"], b["explicitFpr"], b["humanRecognitionRate"],
                b["classificationCoverage"], b["selectiveAccuracy"], b["auroc"], b["ece"],
                p["passageF1"], p["meanBoundaryIoU"], ev["mixedHeterogeneousRate"], ev["latency"]["meanMs"],
            ])

    print(f"PHASE 12E COMPLETE. peakRssMb={peak_rss_mb}, reuseRate={report['hybridEfficiency']['reuseRate']}, midWordCuts={mid_word_cuts}, spanOverlaps={span_overlaps}, losslessFailures={lossless_failures}")


if __name__ == "__main__":
    main()
