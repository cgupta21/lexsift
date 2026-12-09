"""Phase 13E.4 Comprehensive Metrics, Passage Safety, Scripted Dialogue Subgroup, Gates & Archive Lock."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase12a.metrics import compute_passage_metrics
from research.phase13e2.analyze_phase13e2 import (
    _cluster_bootstrap_rate,
    _compute_binary_metrics,
    _latency_stats,
    _length_bucket,
    _load_jsonl,
    _wilson_ci,
)

ROOT = Path(__file__).resolve().parent.parent.parent
P13E4_DIR = ROOT / "research" / "datasets" / "phase13e4_holdout"
OUT_DIR = ROOT / "research" / "results" / "phase13e4"
CKPT_JSONL = OUT_DIR / "checkpoints" / "paired_browser_eval.jsonl"
ORIG_CKPT_JSONL = OUT_DIR / "checkpoints" / "ai_assisted_originals_eval.jsonl"
LOAD_META_PATH = OUT_DIR / "browser_load_meta.json"
PROTOCOL_PATH = ROOT / "research" / "phase13e4" / "validation_protocol_13e4.json"
REPORT_JSON = OUT_DIR / "phase13e4_report.json"
ARCHIVE_LOCK_JSON = OUT_DIR / "ARCHIVE_LOCK.json"


def _eval_passage_safety(
    mixed_rows: list[dict[str, Any]],
    human_rows: list[dict[str, Any]],
    mixed_src: dict[str, Any],
    model_key: str,
) -> dict[str, Any]:
    mixed_eval_input = []
    lossless_failures = invalid_offsets = het_count = 0
    doc_verdicts: Counter[str] = Counter()
    gt_h_chars_total = false_h_chars = 0

    for r in mixed_rows:
        src = mixed_src[r["id"]]
        m = r[model_key]
        if model_key == "candidate" and not m.get("losslessOk", True):
            lossless_failures += 1
        if m.get("heterogeneous"):
            het_count += 1
        doc_verdicts[str(m.get("classification") or "ERROR")] += 1
        passages = m.get("passages") or []
        prev_end = 0
        for p in passages:
            s_o, e_o = int(p.get("startOffset", 0)), int(p.get("endOffset", 0))
            if s_o < prev_end or e_o < s_o or e_o > len(src["text"]):
                invalid_offsets += 1
            prev_end = max(prev_end, e_o)
        norm_b = [
            {
                "authorship_label": "ai" if b.get("label") == "AI-like" else "human",
                "start_char": int(b["startOffset"]),
                "end_char": int(b["endOffset"]),
            }
            for b in (src.get("passage_boundaries") or [])
        ]
        gt_h = set()
        for b in norm_b:
            if b["authorship_label"] == "human":
                gt_h.update(range(b["start_char"], b["end_char"]))
        pred_a = set()
        for p in passages:
            if p.get("classification") == "AI-like":
                pred_a.update(range(int(p["startOffset"]), int(p["endOffset"])))
        gt_h_chars_total += len(gt_h)
        false_h_chars += len(gt_h & pred_a)
        mixed_eval_input.append({"id": r["id"], "passages": passages, "passageBoundaries": norm_b})

    pm = compute_passage_metrics(mixed_eval_input) if mixed_eval_input else {}
    pure_h_highlighted = 0
    pure_h_chars_total = 0
    pure_h_chars_highlighted = 0
    for r in human_rows:
        passages = (r[model_key].get("passages") or [])
        ai_ps = [p for p in passages if p.get("classification") == "AI-like"]
        if ai_ps:
            pure_h_highlighted += 1
        doc_len = max(1, len(r.get("text") or "")) if r.get("text") else max(1, int((r.get("word_count") or 1) * 6))
        pure_h_chars_total += doc_len
        hl_chars = set()
        for p in ai_ps:
            hl_chars.update(range(int(p.get("startOffset", 0)), int(p.get("endOffset", 0))))
        pure_h_chars_highlighted += len(hl_chars)

    return {
        "mixedCount": len(mixed_rows),
        "heterogeneousCount": het_count,
        "docVerdicts": dict(doc_verdicts),
        "losslessFailures": lossless_failures,
        "invalidOrOverlappingOffsets": invalid_offsets,
        "passageMetrics": pm,
        "mixedCharLevelFalseHighlight": {
            "falseHumanHighlightChars": false_h_chars,
            "totalHumanCharsInMixed": gt_h_chars_total,
            "falseHumanHighlightRate": round(false_h_chars / max(1, gt_h_chars_total), 4),
        },
        "pureHumanDocHighlighting": {
            "pureHumanDocsEvaluated": len(human_rows),
            "pureHumanDocsWithAiHighlight": pure_h_highlighted,
            "pureHumanDocHighlightRate": round(pure_h_highlighted / max(1, len(human_rows)), 4),
            "pureHumanDocHighlightWilsonCi95": _wilson_ci(pure_h_highlighted, len(human_rows)),
        },
    }


def main() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text("utf-8"))
    load_meta = json.loads(LOAD_META_PATH.read_text("utf-8"))
    rows = _load_jsonl(CKPT_JSONL)
    orig_rows = _load_jsonl(ORIG_CKPT_JSONL)
    mixed_src = {r["id"]: r for r in _load_jsonl(P13E4_DIR / "phase13e4_mixed.jsonl")}
    human_src = {r["id"]: r for r in _load_jsonl(P13E4_DIR / "phase13e4_human.jsonl")}

    binary_rows = [r for r in rows if r["authorship_category"] in ("human", "raw_ai", "paraphrased_ai")]
    eligible_rows = [r for r in binary_rows if (r.get("word_count") or 0) >= 50]
    human_rows = [r for r in binary_rows if r["label"] == 0]
    ai_rows = [r for r in binary_rows if r["label"] == 1]
    assist_rows = [r for r in rows if r["authorship_category"] == "ai_assisted_human"]
    mixed_rows = [r for r in rows if r["authorship_category"] == "mixed_authorship"]

    # Attach text length to human_rows for pure-human char denominator
    for r in human_rows:
        if r["id"] in human_src:
            r["text"] = human_src[r["id"]]["text"]

    metrics = {
        "baseline": {
            "overall": _compute_binary_metrics(binary_rows, "baseline"),
            "eligible50wPlus": _compute_binary_metrics(eligible_rows, "baseline"),
        },
        "candidate": {
            "overall": _compute_binary_metrics(binary_rows, "candidate"),
            "eligible50wPlus": _compute_binary_metrics(eligible_rows, "candidate"),
        },
    }

    cand_fps = [r for r in human_rows if r["candidate"].get("classification") == "AI-like"]
    base_fps = [r for r in human_rows if r["baseline"].get("classification") == "AI-like"]
    cluster_fpr = _cluster_bootstrap_rate([
        (str((r.get("provenance") or {}).get("author_id") or r["id"]), 1 if r["candidate"].get("classification") == "AI-like" else 0)
        for r in human_rows
    ])
    cluster_hrec = _cluster_bootstrap_rate([
        (str((r.get("provenance") or {}).get("author_id") or r["id"]), 1 if r["candidate"].get("classification") == "Human-like" else 0)
        for r in human_rows
    ])

    scripted_h = [r for r in human_rows if r.get("safety_subgroup") == "scripted_dialogue"]
    non_scripted_h = [r for r in human_rows if r.get("safety_subgroup") != "scripted_dialogue"]

    safety = {
        "humanTotal": len(human_rows),
        "candidateFpCount": len(cand_fps),
        "candidateFpr": round(len(cand_fps) / max(1, len(human_rows)), 4),
        "candidateWilsonCi95": _wilson_ci(len(cand_fps), len(human_rows)),
        "candidateClusterBootstrapFpr": cluster_fpr,
        "candidateClusterBootstrapHumanRecog": cluster_hrec,
        "baselineFpCount": len(base_fps),
        "scriptedDialogueSubgroup": {
            "count": len(scripted_h),
            "candidateFpCount": sum(1 for r in scripted_h if r["candidate"].get("classification") == "AI-like"),
            "candidateHumanRecog": round(sum(1 for r in scripted_h if r["candidate"].get("classification") == "Human-like") / max(1, len(scripted_h)), 4),
            "baselineFpCount": sum(1 for r in scripted_h if r["baseline"].get("classification") == "AI-like"),
        },
        "nonScriptedHuman": {
            "count": len(non_scripted_h),
            "candidateFpCount": sum(1 for r in non_scripted_h if r["candidate"].get("classification") == "AI-like"),
            "candidateHumanRecog": round(sum(1 for r in non_scripted_h if r["candidate"].get("classification") == "Human-like") / max(1, len(non_scripted_h)), 4),
        },
        "fpsBySource": dict(Counter(str((r.get("provenance") or {}).get("source")) for r in cand_fps)),
        "fpsByStyle": dict(Counter(str(r.get("writing_style")) for r in cand_fps)),
        "fpsByLengthBucket": dict(Counter(_length_bucket(int(r.get("word_count") or 0)) for r in cand_fps)),
    }

    gen_subgroups: dict[str, Any] = {}
    for gen in sorted({str((r.get("provenance") or {}).get("generator") or "unknown") for r in ai_rows}):
        sub = [r for r in ai_rows if str((r.get("provenance") or {}).get("generator")) == gen]
        b_tp = sum(1 for r in sub if r["baseline"].get("classification") == "AI-like")
        c_tp = sum(1 for r in sub if r["candidate"].get("classification") == "AI-like")
        gen_subgroups[gen] = {
            "count": len(sub),
            "baselineAiRecall": round(b_tp / max(1, len(sub)), 4),
            "candidateAiRecall": round(c_tp / max(1, len(sub)), 4),
            "candidateWilsonCi95": _wilson_ci(c_tp, len(sub)),
        }
    for cat in ("raw_ai", "paraphrased_ai"):
        sub = [r for r in ai_rows if r["authorship_category"] == cat]
        b_tp = sum(1 for r in sub if r["baseline"].get("classification") == "AI-like")
        c_tp = sum(1 for r in sub if r["candidate"].get("classification") == "AI-like")
        gen_subgroups[cat] = {
            "count": len(sub),
            "baselineAiRecall": round(b_tp / max(1, len(sub)), 4),
            "candidateAiRecall": round(c_tp / max(1, len(sub)), 4),
            "candidateWilsonCi95": _wilson_ci(c_tp, len(sub)),
        }

    length_subgroups = {
        lb: {"baseline": _compute_binary_metrics(sub, "baseline"), "candidate": _compute_binary_metrics(sub, "candidate")}
        for lb in ("50-99w", "100-149w", "150-299w", "300-799w", "800+w")
        if (sub := [r for r in binary_rows if _length_bucket(int(r.get("word_count") or 0)) == lb])
    }
    style_subgroups = {
        st: {"baseline": _compute_binary_metrics(sub, "baseline"), "candidate": _compute_binary_metrics(sub, "candidate")}
        for st in sorted({str(r.get("writing_style") or "unknown") for r in binary_rows})
        if (sub := [r for r in binary_rows if str(r.get("writing_style") or "unknown") == st])
    }

    passage_safety = {
        "candidate": _eval_passage_safety(mixed_rows, human_rows, mixed_src, "candidate"),
        "baseline": _eval_passage_safety(mixed_rows, human_rows, mixed_src, "baseline"),
    }

    orig_map = {r["id"]: r for r in orig_rows}
    assist_summary: dict[str, Any] = {}
    for lvl in ("spelling_correction", "grammar_correction", "light_proofreading", "stylistic_editing", "substantial_rewriting"):
        sub = [r for r in assist_rows if r.get("edit_level") == lvl]
        assist_summary[lvl] = {
            "count": len(sub),
            "candidateVerdicts": dict(Counter(str(r["candidate"].get("classification") or "ERROR") for r in sub)),
            "baselineVerdicts": dict(Counter(str(r["baseline"].get("classification") or "ERROR") for r in sub)),
            "originalHumanCandidateVerdicts": dict(Counter(str(orig_map[r["id"]]["candidate"].get("classification") or "ERROR") for r in sub if r["id"] in orig_map)),
            "shiftedToAiLikeFromOriginal": sum(
                1 for r in sub
                if r["id"] in orig_map
                and orig_map[r["id"]]["candidate"].get("classification") != "AI-like"
                and r["candidate"].get("classification") == "AI-like"
            ),
        }

    base_lat = [float(r["baseline"]["inferMs"]) for r in rows if r["baseline"].get("ok")]
    cand_lat = [float(r["candidate"]["inferMs"]) for r in rows if r["candidate"].get("ok")]
    heaps = [float(r["heapMb"]) for r in rows if isinstance(r.get("heapMb"), (int, float))]
    pas_wins = [int(r["candidate"].get("passageWindowsTotal") or 0) for r in rows if r["candidate"].get("ok")]
    pas_reused = [int(r["candidate"].get("passageWindowsReused") or 0) for r in rows if r["candidate"].get("ok")]
    perf = {
        "coldLoad": load_meta,
        "baselineLatency": _latency_stats(base_lat),
        "candidateLatency": _latency_stats(cand_lat),
        "maxMainThreadHeapMb": max(heaps, default=None),
        "totalPassageWindows": sum(pas_wins),
        "totalPassageWindowsReused": sum(pas_reused),
        "windowReuseRate": round(sum(pas_reused) / max(1, sum(pas_wins)), 4),
        "baselineTechnicalFailures": sum(1 for r in rows if not r["baseline"].get("ok")),
        "candidateTechnicalFailures": sum(1 for r in rows if not r["candidate"].get("ok")),
    }

    c_elig = metrics["candidate"]["eligible50wPlus"]
    c_pas = passage_safety["candidate"]
    gates = {
        "eligibleAiRecall": {"target": ">= 0.80", "observed": c_elig["aiRecall"], "pass": c_elig["aiRecall"] >= 0.80},
        "eligibleHumanRecognition": {"target": ">= 0.90", "observed": c_elig["humanRecognition"], "pass": c_elig["humanRecognition"] >= 0.90},
        "eligibleCoverage": {"target": ">= 0.85", "observed": c_elig["classificationCoverage"], "pass": c_elig["classificationCoverage"] >= 0.85},
        "humanFprUpper95WilsonCi": {"target": "<= 0.01", "observed": safety["candidateWilsonCi95"][1], "pass": safety["candidateWilsonCi95"][1] <= 0.01},
        "passageF1": {"target": ">= 0.80", "observed": c_pas["passageMetrics"].get("passageF1", 0.0), "pass": c_pas["passageMetrics"].get("passageF1", 0.0) >= 0.80},
        "boundaryIou": {"target": ">= 0.60", "observed": c_pas["passageMetrics"].get("meanBoundaryIoU", 0.0), "pass": c_pas["passageMetrics"].get("meanBoundaryIoU", 0.0) >= 0.60},
        "sourceReconstructionCorruption": {"target": "== 0", "observed": c_pas["losslessFailures"] + c_pas["invalidOrOverlappingOffsets"], "pass": (c_pas["losslessFailures"] + c_pas["invalidOrOverlappingOffsets"]) == 0},
        "browserTechnicalFailures": {"target": "== 0", "observed": perf["candidateTechnicalFailures"] + int(load_meta.get("consoleErrorCount", 0)), "pass": (perf["candidateTechnicalFailures"] + int(load_meta.get("consoleErrorCount", 0))) == 0},
    }
    all_passed = all(g["pass"] for g in gates.values())

    report = {
        "evaluatedAt": datetime.now(timezone.utc).isoformat(),
        "protocolVersion": protocol["protocolVersion"],
        "totalRecordsEvaluated": len(rows),
        "classificationMetrics": metrics,
        "independentSafety": safety,
        "generatorSubgroups": gen_subgroups,
        "lengthSubgroups": length_subgroups,
        "styleSubgroups": style_subgroups,
        "passageSafetyComparison": passage_safety,
        "aiAssistedHumanDiagnostics": assist_summary,
        "browserPerformance": perf,
        "acceptanceGates": gates,
        "recommendation": "GO" if all_passed else "NO-GO",
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    lock = {
        "status": "ARCHIVED_EVALUATED_HOLDOUT_PHASE13E4",
        "doNotReuseForTrainingOrCalibration": True,
        "lockedAt": datetime.now(timezone.utc).isoformat(),
        "recommendation": report["recommendation"],
        "artifacts": {
            "research/datasets/phase13e4_holdout/manifest.json": _sha256(P13E4_DIR / "manifest.json"),
            "research/datasets/phase13e4_holdout/phase13e4_human.jsonl": _sha256(P13E4_DIR / "phase13e4_human.jsonl"),
            "research/datasets/phase13e4_holdout/phase13e4_ai.jsonl": _sha256(P13E4_DIR / "phase13e4_ai.jsonl"),
            "research/datasets/phase13e4_holdout/phase13e4_ai_assisted.jsonl": _sha256(P13E4_DIR / "phase13e4_ai_assisted.jsonl"),
            "research/datasets/phase13e4_holdout/phase13e4_mixed.jsonl": _sha256(P13E4_DIR / "phase13e4_mixed.jsonl"),
            "research/results/phase13e4/phase13e4_report.json": _sha256(REPORT_JSON),
            "research/results/phase13e4/checkpoints/paired_browser_eval.jsonl": _sha256(CKPT_JSONL),
        },
    }
    ARCHIVE_LOCK_JSON.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(json.dumps({"recommendation": report["recommendation"], "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
