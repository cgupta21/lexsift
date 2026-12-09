"""Phase 13E.6B Document-Only Metrics, Subgroup/Stress Analysis, Gates & Archive Lock."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase13e2.analyze_phase13e2 import (
    _cluster_bootstrap_rate,
    _compute_binary_metrics,
    _latency_stats,
    _length_bucket,
    _load_jsonl,
    _wilson_ci,
)

ROOT = Path(__file__).resolve().parent.parent.parent
P13E6B_DIR = ROOT / "research" / "datasets" / "phase13e6b_holdout"
OUT_DIR = ROOT / "research" / "results" / "phase13e6b"
CKPT_JSONL = OUT_DIR / "checkpoints" / "paired_browser_eval.jsonl"
ORIG_CKPT_JSONL = OUT_DIR / "checkpoints" / "ai_assisted_originals_eval.jsonl"
STRESS_CKPT_JSONL = OUT_DIR / "checkpoints" / "dialogue_stress_eval.jsonl"
LOAD_META_PATH = OUT_DIR / "browser_load_meta.json"
PROTOCOL_PATH = ROOT / "research" / "phase13e6a" / "validation_protocol_13e6b.json"
REPORT_JSON = OUT_DIR / "phase13e6b_report.json"
ARCHIVE_LOCK_JSON = OUT_DIR / "ARCHIVE_LOCK.json"


def main() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text("utf-8"))
    load_meta = json.loads(LOAD_META_PATH.read_text("utf-8"))
    rows = _load_jsonl(CKPT_JSONL)
    orig_rows = _load_jsonl(ORIG_CKPT_JSONL)
    stress_rows = _load_jsonl(STRESS_CKPT_JSONL)

    binary_rows = [r for r in rows if r["authorship_category"] in ("human", "raw_ai", "paraphrased_ai")]
    eligible_rows = [r for r in binary_rows if (r.get("word_count") or 0) >= 50]
    human_rows = [r for r in binary_rows if r["label"] == 0]
    ai_rows = [r for r in binary_rows if r["label"] == 1]
    assist_rows = [r for r in rows if r["authorship_category"] == "ai_assisted_human"]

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

    dlg_h = [r for r in human_rows if r.get("safety_subgroup") == "scripted_dialogue"]
    dlg_a = [r for r in ai_rows if r.get("safety_subgroup") == "scripted_dialogue"]
    dlg_all = dlg_h + dlg_a

    safety = {
        "humanTotal": len(human_rows),
        "candidateFpCount": len(cand_fps),
        "candidateFpr": round(len(cand_fps) / max(1, len(human_rows)), 4),
        "candidateWilsonCi95": _wilson_ci(len(cand_fps), len(human_rows)),
        "candidateClusterBootstrapFpr": cluster_fpr,
        "candidateClusterBootstrapHumanRecog": cluster_hrec,
        "baselineFpCount": len(base_fps),
        "fpsBySource": dict(Counter(str((r.get("provenance") or {}).get("source")) for r in cand_fps)),
        "fpsByStyle": dict(Counter(str(r.get("writing_style")) for r in cand_fps)),
        "fpsByLengthBucket": dict(Counter(_length_bucket(int(r.get("word_count") or 0)) for r in cand_fps)),
        "dialogueSubgroup": {
            "humanCount": len(dlg_h),
            "aiCount": len(dlg_a),
            "candidate": _compute_binary_metrics(dlg_all, "candidate") if dlg_all else {},
            "baseline": _compute_binary_metrics(dlg_all, "baseline") if dlg_all else {},
        },
    }

    stress_summary = {
        "count": len(stress_rows),
        "safeguardTriggeredCount": sum(1 for s in stress_rows if s["candidate"].get("scriptedDialogueDetected")),
        "candidateFpCount": sum(1 for s in stress_rows if s["candidate"].get("classification") == "AI-like"),
        "candidateHumanRecog": round(sum(1 for s in stress_rows if s["candidate"].get("classification") == "Human-like") / max(1, len(stress_rows)), 4),
        "baselineFpCount": sum(1 for s in stress_rows if s["baseline"].get("classification") == "AI-like"),
        "byVariant": {
            v: {
                "count": len(sub := [s for s in stress_rows if s["stress_variant"] == v]),
                "triggered": sum(1 for s in sub if s["candidate"].get("scriptedDialogueDetected")),
                "fp": sum(1 for s in sub if s["candidate"].get("classification") == "AI-like"),
                "humanLike": sum(1 for s in sub if s["candidate"].get("classification") == "Human-like"),
            }
            for v in sorted({s["stress_variant"] for s in stress_rows})
        },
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
    perf = {
        "coldLoad": load_meta,
        "baselineLatency": _latency_stats(base_lat),
        "candidateLatency": _latency_stats(cand_lat),
        "maxMainThreadHeapMb": max(heaps, default=None),
        "baselineTechnicalFailures": sum(1 for r in rows if not r["baseline"].get("ok")),
        "candidateTechnicalFailures": sum(1 for r in rows if not r["candidate"].get("ok")),
    }

    c_elig = metrics["candidate"]["eligible50wPlus"]
    gates = {
        "eligibleAiRecall": {"target": ">= 0.80", "observed": c_elig["aiRecall"], "pass": c_elig["aiRecall"] >= 0.80},
        "eligibleHumanRecognition": {"target": ">= 0.90", "observed": c_elig["humanRecognition"], "pass": c_elig["humanRecognition"] >= 0.90},
        "eligibleCoverage": {"target": ">= 0.85", "observed": c_elig["classificationCoverage"], "pass": c_elig["classificationCoverage"] >= 0.85},
        "humanFprUpper95WilsonCi": {"target": "<= 0.01", "observed": safety["candidateWilsonCi95"][1], "pass": safety["candidateWilsonCi95"][1] <= 0.01},
        "meanWarmInferMs": {"target": "<= 2000", "observed": perf["candidateLatency"]["meanMs"], "pass": perf["candidateLatency"]["meanMs"] <= 2000},
        "browserTechnicalFailures": {"target": "== 0", "observed": perf["candidateTechnicalFailures"] + int(load_meta.get("consoleErrorCount", 0)), "pass": (perf["candidateTechnicalFailures"] + int(load_meta.get("consoleErrorCount", 0))) == 0},
    }
    all_passed = all(g["pass"] for g in gates.values())

    report = {
        "evaluatedAt": datetime.now(timezone.utc).isoformat(),
        "protocolVersion": protocol["protocolVersion"],
        "totalMainRecordsEvaluated": len(rows),
        "classificationMetrics": metrics,
        "independentSafety": safety,
        "dialogueStressControls": stress_summary,
        "generatorSubgroups": gen_subgroups,
        "lengthSubgroups": length_subgroups,
        "styleSubgroups": style_subgroups,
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
        "status": "ARCHIVED_EVALUATED_HOLDOUT_PHASE13E6B",
        "doNotReuseForTrainingOrCalibration": True,
        "lockedAt": datetime.now(timezone.utc).isoformat(),
        "recommendation": report["recommendation"],
        "artifacts": {
            "research/datasets/phase13e6b_holdout/manifest.json": _sha256(P13E6B_DIR / "manifest.json"),
            "research/datasets/phase13e6b_holdout/phase13e6b_human.jsonl": _sha256(P13E6B_DIR / "phase13e6b_human.jsonl"),
            "research/datasets/phase13e6b_holdout/phase13e6b_ai.jsonl": _sha256(P13E6B_DIR / "phase13e6b_ai.jsonl"),
            "research/datasets/phase13e6b_holdout/phase13e6b_ai_assisted.jsonl": _sha256(P13E6B_DIR / "phase13e6b_ai_assisted.jsonl"),
            "research/datasets/phase13e6b_holdout/phase13e6b_dialogue_stress.jsonl": _sha256(P13E6B_DIR / "phase13e6b_dialogue_stress.jsonl"),
            "research/results/phase13e6b/phase13e6b_report.json": _sha256(REPORT_JSON),
            "research/results/phase13e6b/checkpoints/paired_browser_eval.jsonl": _sha256(CKPT_JSONL),
        },
    }
    ARCHIVE_LOCK_JSON.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(json.dumps({"recommendation": report["recommendation"], "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
