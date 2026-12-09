"""Phase 13E.2 Comprehensive Metrics, Grouped CIs, Acceptance Gates & Archive Lock."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase12a.metrics import compute_passage_metrics

ROOT = Path(__file__).resolve().parent.parent.parent
P13E_DIR = ROOT / "research" / "datasets" / "phase13e_holdout"
OUT_DIR = ROOT / "research" / "results" / "phase13e2"
CKPT_JSONL = OUT_DIR / "checkpoints" / "paired_browser_eval.jsonl"
ORIG_CKPT_JSONL = OUT_DIR / "checkpoints" / "ai_assisted_originals_eval.jsonl"
LOAD_META_PATH = OUT_DIR / "browser_load_meta.json"
PROTOCOL_PATH = ROOT / "research" / "phase13e1" / "validation_protocol_13e.json"
REPORT_JSON = OUT_DIR / "phase13e2_report.json"
ARCHIVE_LOCK_JSON = OUT_DIR / "ARCHIVE_LOCK.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _auroc_auprc(y_true: list[int], y_score: list[float]) -> tuple[float | None, float | None]:
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return None, None
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0], reverse=True)
    # AUROC via rank sum / trapezoidal
    tp = fp = 0
    prev_tpr = prev_fpr = 0.0
    auroc = 0.0
    auprc = 0.0
    prev_rec = 0.0
    for sc, yt in pairs:
        if yt == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / pos
        fpr = fp / neg
        prec = tp / (tp + fp)
        auroc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        auprc += (tpr - prev_rec) * prec
        prev_tpr, prev_fpr, prev_rec = tpr, fpr, tpr
    return round(auroc, 4), round(auprc, 4)


def _ece_brier(y_true: list[int], y_score: list[float], bins: int = 10) -> tuple[float | None, float | None]:
    if not y_true:
        return None, None
    n = len(y_true)
    brier = sum((p - y) ** 2 for y, p in zip(y_true, y_score)) / n
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(y_score) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        acc = sum(y_true[i] for i in idx) / len(idx)
        conf = sum(y_score[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - conf)
    return round(ece, 4), round(brier, 4)


def _cluster_bootstrap_rate(
    items: list[tuple[str, int]],
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict[str, Any]:
    if not items:
        return {"point": 0.0, "ci95": [0.0, 0.0], "clusters": 0}
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for cid, val in items:
        by_cluster[cid].append(val)
    clusters = list(by_cluster.values())
    k_clusters = len(clusters)
    rng = random.Random(seed)
    rates: list[float] = []
    for _ in range(n_boot):
        num = den = 0
        for _c in range(k_clusters):
            cl = clusters[rng.randrange(k_clusters)]
            num += sum(cl)
            den += len(cl)
        rates.append(num / max(1, den))
    rates.sort()
    pt = sum(v for _, v in items) / len(items)
    return {
        "point": round(pt, 4),
        "ci95": [round(rates[int(0.025 * n_boot)], 4), round(rates[int(0.975 * n_boot)], 4)],
        "clusters": k_clusters,
    }


def _compute_binary_metrics(rows: list[dict[str, Any]], model_key: str) -> dict[str, Any]:
    total = len(rows)
    h_rows = [r for r in rows if r["label"] == 0]
    a_rows = [r for r in rows if r["label"] == 1]
    n_h, n_a = len(h_rows), len(a_rows)

    def _verdict(r: dict[str, Any]) -> str:
        m = r[model_key]
        return str(m.get("classification") or "Uncertain") if m.get("ok") else "ERROR"

    tp = sum(1 for r in a_rows if _verdict(r) == "AI-like")
    fn_human = sum(1 for r in a_rows if _verdict(r) == "Human-like")
    abst_a = sum(1 for r in a_rows if _verdict(r) == "Uncertain")
    err_a = sum(1 for r in a_rows if _verdict(r) == "ERROR")

    tn = sum(1 for r in h_rows if _verdict(r) == "Human-like")
    fp = sum(1 for r in h_rows if _verdict(r) == "AI-like")
    abst_h = sum(1 for r in h_rows if _verdict(r) == "Uncertain")
    err_h = sum(1 for r in h_rows if _verdict(r) == "ERROR")

    decided = tp + fp + tn + fn_human
    y_true: list[int] = []
    y_score: list[float] = []
    for r in rows:
        m = r[model_key]
        if m.get("ok") and isinstance(m.get("calibratedAiProbability"), (int, float)):
            y_true.append(int(r["label"]))
            y_score.append(float(m["calibratedAiProbability"]))

    auroc, auprc = _auroc_auprc(y_true, y_score)
    ece, brier = _ece_brier(y_true, y_score)

    return {
        "total": total,
        "humanCount": n_h,
        "aiCount": n_a,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fnExplicitHuman": fn_human,
        "abstainedHuman": abst_h,
        "abstainedAi": abst_a,
        "errorHuman": err_h,
        "errorAi": err_a,
        "aiRecall": round(tp / max(1, n_a), 4),
        "humanRecognition": round(tn / max(1, n_h), 4),
        "explicitHumanFpr": round(fp / max(1, n_h), 4),
        "humanUncertainRate": round(abst_h / max(1, n_h), 4),
        "aiUncertainRate": round(abst_a / max(1, n_a), 4),
        "classificationCoverage": round(decided / max(1, total), 4),
        "selectiveAccuracy": round((tp + tn) / max(1, decided), 4),
        "overallCorrectRate": round((tp + tn) / max(1, total), 4),
        "auroc": auroc,
        "auprc": auprc,
        "ece": ece,
        "brierScore": brier,
        "wilsonCi95": {
            "aiRecall": _wilson_ci(tp, n_a),
            "humanRecognition": _wilson_ci(tn, n_h),
            "explicitHumanFpr": _wilson_ci(fp, n_h),
            "classificationCoverage": _wilson_ci(decided, total),
        },
    }


def _length_bucket(wc: int) -> str:
    if wc < 50:
        return "<50w"
    if wc < 100:
        return "50-99w"
    if wc < 150:
        return "100-149w"
    if wc < 300:
        return "150-299w"
    if wc < 800:
        return "300-799w"
    return "800+w"


def _latency_stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "meanMs": 0.0, "medianMs": 0.0, "p95Ms": 0.0, "maxMs": 0.0}
    s = sorted(vals)
    n = len(s)
    return {
        "count": n,
        "meanMs": round(sum(s) / n, 2),
        "medianMs": round(s[n // 2], 2),
        "p95Ms": round(s[min(n - 1, int(0.95 * n))], 2),
        "maxMs": round(s[-1], 2),
    }


def main() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text("utf-8"))
    load_meta = json.loads(LOAD_META_PATH.read_text("utf-8"))
    rows = _load_jsonl(CKPT_JSONL)
    orig_rows = _load_jsonl(ORIG_CKPT_JSONL)
    mixed_src = {r["id"]: r for r in _load_jsonl(P13E_DIR / "phase13e_mixed.jsonl")}

    binary_rows = [r for r in rows if r["authorship_category"] in ("human", "raw_ai", "paraphrased_ai")]
    eligible_rows = [r for r in binary_rows if (r.get("word_count") or 0) >= 50]
    assist_rows = [r for r in rows if r["authorship_category"] == "ai_assisted_human"]
    mixed_rows = [r for r in rows if r["authorship_category"] == "mixed_authorship"]

    # 1. Classification metrics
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

    # Paired verdict changes
    paired_changes: dict[str, Counter[str]] = {"human": Counter(), "ai": Counter()}
    for r in binary_rows:
        bv = r["baseline"].get("classification") or "ERROR"
        cv = r["candidate"].get("classification") or "ERROR"
        cls_key = "human" if r["label"] == 0 else "ai"
        paired_changes[cls_key][f"{bv} -> {cv}"] += 1

    # 2. Independent safety assessment (1,200 human)
    human_rows = [r for r in binary_rows if r["label"] == 0]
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

    safety = {
        "humanTotal": len(human_rows),
        "candidateFpCount": len(cand_fps),
        "candidateFpr": round(len(cand_fps) / max(1, len(human_rows)), 4),
        "candidateWilsonCi95": _wilson_ci(len(cand_fps), len(human_rows)),
        "candidateClusterBootstrapFpr": cluster_fpr,
        "candidateClusterBootstrapHumanRecog": cluster_hrec,
        "baselineFpCount": len(base_fps),
        "candidateFpDetails": [
            {
                "id": r["id"],
                "source": (r.get("provenance") or {}).get("source"),
                "writing_style": r.get("writing_style"),
                "word_count": r.get("word_count"),
                "candidateProb": r["candidate"].get("calibratedAiProbability"),
                "baselineVerdict": r["baseline"].get("classification"),
            }
            for r in cand_fps
        ],
        "fpsBySource": dict(Counter(str((r.get("provenance") or {}).get("source")) for r in cand_fps)),
        "fpsByStyle": dict(Counter(str(r.get("writing_style")) for r in cand_fps)),
        "fpsByLengthBucket": dict(Counter(_length_bucket(int(r.get("word_count") or 0)) for r in cand_fps)),
    }

    # 3. Generator & writing-style subgroups
    ai_rows = [r for r in binary_rows if r["label"] == 1]
    gen_subgroups: dict[str, Any] = {}
    for gen in sorted({str((r.get("provenance") or {}).get("generator") or "unknown") for r in ai_rows}):
        sub = [r for r in ai_rows if str((r.get("provenance") or {}).get("generator")) == gen]
        b_tp = sum(1 for r in sub if r["baseline"].get("classification") == "AI-like")
        c_tp = sum(1 for r in sub if r["candidate"].get("classification") == "AI-like")
        c_unc = sum(1 for r in sub if r["candidate"].get("classification") == "Uncertain")
        gen_subgroups[gen] = {
            "count": len(sub),
            "baselineAiRecall": round(b_tp / max(1, len(sub)), 4),
            "candidateAiRecall": round(c_tp / max(1, len(sub)), 4),
            "candidateUncertain": c_unc,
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

    length_subgroups = {}
    for lb in ("50-99w", "100-149w", "150-299w", "300-799w", "800+w"):
        sub = [r for r in binary_rows if _length_bucket(int(r.get("word_count") or 0)) == lb]
        if sub:
            length_subgroups[lb] = {
                "baseline": _compute_binary_metrics(sub, "baseline"),
                "candidate": _compute_binary_metrics(sub, "candidate"),
            }

    style_subgroups = {}
    for st in sorted({str(r.get("writing_style") or "unknown") for r in binary_rows}):
        sub = [r for r in binary_rows if str(r.get("writing_style") or "unknown") == st]
        style_subgroups[st] = {
            "baseline": _compute_binary_metrics(sub, "baseline"),
            "candidate": _compute_binary_metrics(sub, "candidate"),
        }

    # 4. Mixed-authorship localization
    mixed_eval_input = []
    lossless_failures = 0
    invalid_offsets = 0
    het_count = 0
    doc_verdicts: Counter[str] = Counter()
    for r in mixed_rows:
        src = mixed_src[r["id"]]
        c = r["candidate"]
        if not c.get("losslessOk", True):
            lossless_failures += 1
        if c.get("heterogeneous"):
            het_count += 1
        doc_verdicts[str(c.get("classification") or "ERROR")] += 1
        passages = c.get("passages") or []
        prev_end = 0
        for p in passages:
            s_o, e_o = int(p.get("startOffset", 0)), int(p.get("endOffset", 0))
            if s_o < prev_end or e_o < s_o or e_o > len(src["text"]):
                invalid_offsets += 1
            prev_end = max(prev_end, e_o)
        norm_boundaries = [
            {
                "authorship_label": "ai" if b.get("label") == "AI-like" else "human",
                "start_char": int(b["startOffset"]),
                "end_char": int(b["endOffset"]),
            }
            for b in (src.get("passage_boundaries") or [])
        ]
        mixed_eval_input.append({
            "id": r["id"],
            "passages": passages,
            "passageBoundaries": norm_boundaries,
        })
    passage_metrics = compute_passage_metrics(mixed_eval_input) if mixed_eval_input else {}
    gt_human_chars_total = 0
    false_human_highlight_chars = 0
    for item in mixed_eval_input:
        gt_h = set()
        for b in item["passageBoundaries"]:
            if b["authorship_label"] == "human":
                gt_h.update(range(b["start_char"], b["end_char"]))
        pred_a = set()
        for p in item["passages"]:
            if p["classification"] == "AI-like":
                pred_a.update(range(int(p["startOffset"]), int(p["endOffset"])))
        gt_human_chars_total += len(gt_h)
        false_human_highlight_chars += len(gt_h & pred_a)
    if passage_metrics:
        passage_metrics["falseHumanHighlightRate"] = round(
            false_human_highlight_chars / max(1, gt_human_chars_total), 4
        )

    # 5. AI-assisted human writing diagnostics
    orig_map = {r["id"]: r for r in orig_rows}
    assist_summary: dict[str, Any] = {}
    for lvl in ("grammar_correction", "spelling_correction", "light_proofreading", "stylistic_editing", "substantial_rewriting"):
        sub = [r for r in assist_rows if r.get("edit_level") == lvl]
        c_counts = Counter(str(r["candidate"].get("classification") or "ERROR") for r in sub)
        b_counts = Counter(str(r["baseline"].get("classification") or "ERROR") for r in sub)
        orig_c_counts = Counter(
            str(orig_map[r["id"]]["candidate"].get("classification") or "ERROR")
            for r in sub
            if r["id"] in orig_map
        )
        shifts_to_ai = sum(
            1
            for r in sub
            if r["id"] in orig_map
            and orig_map[r["id"]]["candidate"].get("classification") != "AI-like"
            and r["candidate"].get("classification") == "AI-like"
        )
        assist_summary[lvl] = {
            "count": len(sub),
            "candidateVerdicts": dict(c_counts),
            "baselineVerdicts": dict(b_counts),
            "originalHumanCandidateVerdicts": dict(orig_c_counts),
            "shiftedToAiLikeFromOriginal": shifts_to_ai,
        }

    # 6. Browser performance & technical failures
    base_lat = [float(r["baseline"]["inferMs"]) for r in rows if r["baseline"].get("ok")]
    cand_lat = [float(r["candidate"]["inferMs"]) for r in rows if r["candidate"].get("ok")]
    heaps = [float(r["heapMb"]) for r in rows if isinstance(r.get("heapMb"), (int, float))]
    doc_wins = [int(r["candidate"].get("docWindowsRun") or 0) for r in rows if r["candidate"].get("ok")]
    pas_wins = [int(r["candidate"].get("passageWindowsTotal") or 0) for r in rows if r["candidate"].get("ok")]
    pas_reused = [int(r["candidate"].get("passageWindowsReused") or 0) for r in rows if r["candidate"].get("ok")]

    perf = {
        "coldLoad": load_meta,
        "baselineLatency": _latency_stats(base_lat),
        "candidateLatency": _latency_stats(cand_lat),
        "maxMainThreadHeapMb": max(heaps, default=None),
        "totalDocWindows": sum(doc_wins),
        "totalPassageWindows": sum(pas_wins),
        "totalPassageWindowsReused": sum(pas_reused),
        "windowReuseRate": round(sum(pas_reused) / max(1, sum(pas_wins)), 4),
        "baselineTechnicalFailures": sum(1 for r in rows if not r["baseline"].get("ok")),
        "candidateTechnicalFailures": sum(1 for r in rows if not r["candidate"].get("ok")),
    }

    # 7. Explicit Acceptance-Gate Matrix
    c_elig = metrics["candidate"]["eligible50wPlus"]
    gates = {
        "eligibleAiRecall": {"target": ">= 0.80", "observed": c_elig["aiRecall"], "pass": c_elig["aiRecall"] >= 0.80},
        "eligibleHumanRecognition": {"target": ">= 0.90", "observed": c_elig["humanRecognition"], "pass": c_elig["humanRecognition"] >= 0.90},
        "eligibleCoverage": {"target": ">= 0.85", "observed": c_elig["classificationCoverage"], "pass": c_elig["classificationCoverage"] >= 0.85},
        "humanFprUpper95WilsonCi": {"target": "<= 0.01", "observed": safety["candidateWilsonCi95"][1], "pass": safety["candidateWilsonCi95"][1] <= 0.01},
        "passageF1": {"target": ">= 0.80", "observed": passage_metrics.get("passageF1", 0.0), "pass": passage_metrics.get("passageF1", 0.0) >= 0.80},
        "boundaryIou": {"target": ">= 0.60", "observed": passage_metrics.get("meanBoundaryIoU", 0.0), "pass": passage_metrics.get("meanBoundaryIoU", 0.0) >= 0.60},
        "sourceReconstructionCorruption": {"target": "== 0", "observed": lossless_failures + invalid_offsets, "pass": (lossless_failures + invalid_offsets) == 0},
        "browserTechnicalFailures": {"target": "== 0", "observed": perf["candidateTechnicalFailures"] + int(load_meta.get("consoleErrorCount", 0)), "pass": (perf["candidateTechnicalFailures"] + int(load_meta.get("consoleErrorCount", 0))) == 0},
    }
    all_passed = all(g["pass"] for g in gates.values())

    report = {
        "evaluatedAt": datetime.now(timezone.utc).isoformat(),
        "protocolVersion": protocol["protocolVersion"],
        "totalRecordsEvaluated": len(rows),
        "classificationMetrics": metrics,
        "pairedVerdictChanges": {k: dict(v) for k, v in paired_changes.items()},
        "independentSafety": safety,
        "generatorSubgroups": gen_subgroups,
        "lengthSubgroups": length_subgroups,
        "styleSubgroups": style_subgroups,
        "mixedAuthorshipLocalization": {
            "count": len(mixed_rows),
            "heterogeneousCount": het_count,
            "docVerdicts": dict(doc_verdicts),
            "losslessFailures": lossless_failures,
            "invalidOrOverlappingOffsets": invalid_offsets,
            "passageMetrics": passage_metrics,
        },
        "aiAssistedHumanDiagnostics": assist_summary,
        "browserPerformance": perf,
        "acceptanceGates": gates,
        "recommendation": "GO" if all_passed else "NO-GO",
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Archive lock
    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    lock = {
        "status": "ARCHIVED_EVALUATED_HOLDOUT_PHASE13E",
        "doNotReuseForTrainingOrCalibration": True,
        "lockedAt": datetime.now(timezone.utc).isoformat(),
        "recommendation": report["recommendation"],
        "artifacts": {
            "research/datasets/phase13e_holdout/manifest.json": _sha256(P13E_DIR / "manifest.json"),
            "research/datasets/phase13e_holdout/phase13e_human.jsonl": _sha256(P13E_DIR / "phase13e_human.jsonl"),
            "research/datasets/phase13e_holdout/phase13e_ai.jsonl": _sha256(P13E_DIR / "phase13e_ai.jsonl"),
            "research/datasets/phase13e_holdout/phase13e_ai_assisted.jsonl": _sha256(P13E_DIR / "phase13e_ai_assisted.jsonl"),
            "research/datasets/phase13e_holdout/phase13e_mixed.jsonl": _sha256(P13E_DIR / "phase13e_mixed.jsonl"),
            "research/results/phase13e2/phase13e2_report.json": _sha256(REPORT_JSON),
            "research/results/phase13e2/checkpoints/paired_browser_eval.jsonl": _sha256(CKPT_JSONL),
        },
    }
    ARCHIVE_LOCK_JSON.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(json.dumps({"recommendation": report["recommendation"], "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
