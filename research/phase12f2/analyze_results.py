"""Phase 12F.2 Independent Final Validation Analysis & Report Generator."""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from research.phase12a.metrics import (
    compute_auprc,
    compute_auroc,
    compute_calibration_metrics,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parent.parent.parent
CKPT_JSONL = ROOT / "research" / "results" / "phase12f2" / "checkpoints" / "paired_wasm_eval.jsonl"
OUT_JSON = ROOT / "research" / "results" / "phase12f2" / "phase12f2_report.json"
OUT_CSV = ROOT / "research" / "results" / "phase12f2" / "phase12f2_comparison.csv"

_WORD_CHAR_RE = re.compile(r"[\w]", re.UNICODE)


def _is_word_char(ch: str) -> bool:
    return bool(ch) and ch != "_" and bool(_WORD_CHAR_RE.match(ch))


def _bucket(wc: int) -> str:
    if wc < 50:
        return "<50w"
    if wc < 100:
        return "50-99w"
    if wc < 300:
        return "100-299w"
    if wc < 800:
        return "300-799w"
    return "800+w"


def _cluster_key(row: dict[str, Any]) -> str:
    prov = row.get("provenance") or {}
    return str(prov.get("lineage_group") or prov.get("author_id") or row["id"])


def _cluster_bootstrap_ci(
    rows: list[dict[str, Any]],
    engine_key: str,
    n_boot: int = 1000,
    seed: int = 20261207,
) -> dict[str, list[float]]:
    """Cluster-bootstrap 95% CI grouped by author/lineage_group."""
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        clusters[_cluster_key(r)].append(r)
    keys = list(clusters.keys())
    rng = random.Random(seed)
    recalls, fprs, hrecs = [], [], []
    for _ in range(n_boot):
        sample_keys = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        tp = fp = tn = fn = ah = aa = 0
        for k in sample_keys:
            for r in clusters[k]:
                cat = r["authorship_category"]
                cls = r[engine_key]["classification"]
                if cat == "human":
                    if cls == "Human-like":
                        tn += 1
                    elif cls == "AI-like":
                        fp += 1
                    else:
                        ah += 1
                else:
                    if cls == "AI-like":
                        tp += 1
                    elif cls == "Human-like":
                        fn += 1
                    else:
                        aa += 1
        nh = tn + fp + ah
        na = tp + fn + aa
        if na:
            recalls.append(tp / na)
        if nh:
            fprs.append(fp / nh)
            hrecs.append(tn / nh)

    def _q(arr: list[float]) -> list[float]:
        if not arr:
            return [0.0, 0.0]
        s = sorted(arr)
        return [round(s[int(0.025 * len(s))], 4), round(s[min(len(s) - 1, int(0.975 * len(s)))], 4)]

    return {"aiRecallClusterCi95": _q(recalls), "explicitFprClusterCi95": _q(fprs), "humanRecogClusterCi95": _q(hrecs)}


def _compute_binary_suite(rows: list[dict[str, Any]], engine_key: str, *, include_cluster_ci: bool = False) -> dict[str, Any]:
    pure = [r for r in rows if r["authorship_category"] in ("human", "raw_ai", "paraphrased_ai")]
    tp = fp = tn = fn = abs_h = abs_a = err_cnt = 0
    abs_lt50 = abs_het = 0
    labels: list[int] = []
    scores: list[float] = []
    cm_h = Counter()
    cm_a = Counter()

    for r in pure:
        res = r[engine_key]
        if res.get("error"):
            err_cnt += 1
        cls = res["classification"]
        prob = res.get("calibratedAiProbability")
        y = 0 if r["authorship_category"] == "human" else 1
        if prob is not None:
            labels.append(y)
            scores.append(float(prob))

        if y == 0:
            cm_h[cls] += 1
            if cls == "Human-like":
                tn += 1
            elif cls == "AI-like":
                fp += 1
            else:
                abs_h += 1
                if r["word_count"] < 50:
                    abs_lt50 += 1
                elif res.get("heterogeneous"):
                    abs_het += 1
        else:
            cm_a[cls] += 1
            if cls == "AI-like":
                tp += 1
            elif cls == "Human-like":
                fn += 1
            else:
                abs_a += 1
                if r["word_count"] < 50:
                    abs_lt50 += 1
                elif res.get("heterogeneous"):
                    abs_het += 1

    n_h = tn + fp + abs_h
    n_a = tp + fn + abs_a
    n_tot = n_h + n_a
    classified = tp + fp + tn + fn

    prec = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    rec = round(tp / n_a, 4) if n_a else 0.0
    f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) else 0.0
    fpr = round(fp / n_h, 4) if n_h else 0.0
    hrec = round(tn / n_h, 4) if n_h else 0.0
    fnr = round(fn / n_a, 4) if n_a else 0.0
    eff_miss = round((fn + abs_a) / n_a, 4) if n_a else 0.0
    cov = round(classified / n_tot, 4) if n_tot else 0.0
    sel_acc = round((tp + tn) / classified, 4) if classified else 0.0

    auroc = compute_auroc(labels, scores) if len(set(labels)) == 2 else None
    auprc = compute_auprc(labels, scores) if len(set(labels)) == 2 else None
    brier, ece = compute_calibration_metrics(labels, scores) if labels else (None, None)

    out: dict[str, Any] = {
        "count": n_tot,
        "humanCount": n_h,
        "aiCount": n_a,
        "errorCount": err_cnt,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "abstainedHuman": abs_h,
        "abstainedAi": abs_a,
        "abstainedBelow50w": abs_lt50,
        "abstainedHeterogeneous": abs_het,
        "aiPrecision": prec,
        "aiRecall": rec,
        "aiF1": f1,
        "explicitFpr": fpr,
        "humanRecognitionRate": hrec,
        "explicitFnr": fnr,
        "effectiveAiMissRate": eff_miss,
        "abstentionRateOverall": round((abs_h + abs_a) / n_tot, 4) if n_tot else 0.0,
        "classificationCoverage": cov,
        "selectiveAccuracy": sel_acc,
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "brierScore": brier,
        "ece": ece,
        "confusionMatrix3Way": {
            "human": {"Human-like": cm_h["Human-like"], "Uncertain": cm_h["Uncertain"], "AI-like": cm_h["AI-like"]},
            "ai": {"Human-like": cm_a["Human-like"], "Uncertain": cm_a["Uncertain"], "AI-like": cm_a["AI-like"]},
        },
        "wilsonCi95": {
            "aiRecall": list(wilson_ci(tp, n_a)),
            "explicitFpr": list(wilson_ci(fp, n_h)),
            "humanRecognitionRate": list(wilson_ci(tn, n_h)),
            "classificationCoverage": list(wilson_ci(classified, n_tot)),
            "selectiveAccuracy": list(wilson_ci(tp + tn, classified)),
        },
    }
    if include_cluster_ci and pure:
        out["clusterBootstrapCi95"] = _cluster_bootstrap_ci(pure, engine_key)
    return out


def _compute_non_binary(rows: list[dict[str, Any]], engine_key: str, category: str) -> dict[str, Any]:
    sub = [r for r in rows if r["authorship_category"] == category]
    cnt = Counter(r[engine_key]["classification"] for r in sub)
    het = sum(1 for r in sub if r[engine_key].get("heterogeneous"))
    return {
        "count": len(sub),
        "Human-like": cnt["Human-like"],
        "Uncertain": cnt["Uncertain"],
        "AI-like": cnt["AI-like"],
        "heterogeneousCount": het,
        "heterogeneousRate": round(het / len(sub), 4) if sub else 0.0,
    }


def _compute_mixed_localization(rows: list[dict[str, Any]], engine_key: str) -> dict[str, Any]:
    mixed = [r for r in rows if r["authorship_category"] == "mixed_authorship"]
    tp_chars = fp_chars = fn_chars = 0
    ious: list[float] = []
    het_cnt = lossless_fail = 0
    doc_cnt = Counter()

    for r in mixed:
        res = r[engine_key]
        doc_cnt[res["classification"]] += 1
        if res.get("heterogeneous"):
            het_cnt += 1
        if engine_key == "hybrid" and not res.get("losslessOk", True):
            lossless_fail += 1

        gt_ai = [(b["startOffset"], b["endOffset"]) for b in (r.get("passage_boundaries") or []) if b["label"] == "AI"]
        gt_hu = [(b["startOffset"], b["endOffset"]) for b in (r.get("passage_boundaries") or []) if b["label"] == "Human"]
        pred_ai = [(p["startOffset"], p["endOffset"]) for p in (res.get("passages") or []) if p["classification"] == "AI-like"]

        gt_ai_set = {i for s, e in gt_ai for i in range(s, e)}
        gt_hu_set = {i for s, e in gt_hu for i in range(s, e)}
        pred_ai_set = {i for s, e in pred_ai for i in range(s, e)}

        inter = len(gt_ai_set & pred_ai_set)
        union = len(gt_ai_set | pred_ai_set)
        tp_chars += inter
        fp_chars += len(pred_ai_set & gt_hu_set)
        fn_chars += len(gt_ai_set - pred_ai_set)
        if union > 0:
            ious.append(inter / union)

    total_pred = tp_chars + fp_chars
    total_gt_ai = tp_chars + fn_chars
    total_gt_hu = sum(e - s for r in mixed for b in (r.get("passage_boundaries") or []) if b["label"] == "Human" for s, e in [(b["startOffset"], b["endOffset"])])
    prec = round(tp_chars / total_pred, 4) if total_pred else 0.0
    rec = round(tp_chars / total_gt_ai, 4) if total_gt_ai else 0.0
    f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) else 0.0

    return {
        "documentsEvaluated": len(mixed),
        "docClassificationCounts": dict(doc_cnt),
        "heterogeneousCount": het_cnt,
        "heterogeneousRate": round(het_cnt / len(mixed), 4) if mixed else 0.0,
        "passagePrecision": prec,
        "passageRecall": rec,
        "passageF1": f1,
        "meanBoundaryIoU": round(sum(ious) / len(ious), 4) if ious else 0.0,
        "falseHumanHighlightRate": round(fp_chars / total_gt_hu, 4) if total_gt_hu else 0.0,
        "missedAiPassageRate": round(fn_chars / total_gt_ai, 4) if total_gt_ai else 0.0,
        "losslessReconstructionFailures": lossless_fail,
    }


def _perf_stats(rows: list[dict[str, Any]], engine_key: str) -> dict[str, Any]:
    lats = sorted(float(r[engine_key]["inferMs"]) for r in rows)
    n = len(lats)
    doc_wins = sum(int(r[engine_key].get("docWindowsRun") or 0) for r in rows)
    errs = sum(1 for r in rows if r[engine_key].get("error"))
    out: dict[str, Any] = {
        "n": n,
        "meanMs": round(sum(lats) / n, 2) if n else 0.0,
        "p50Ms": round(lats[n // 2], 2) if n else 0.0,
        "p95Ms": round(lats[min(n - 1, int(n * 0.95))], 2) if n else 0.0,
        "docWindowsRun": doc_wins,
        "errorCount": errs,
        "errorRate": round(errs / n, 4) if n else 0.0,
    }
    if engine_key == "hybrid":
        pas_tot = sum(int(r["hybrid"].get("passageWindowsTotal") or 0) for r in rows)
        pas_reused = sum(int(r["hybrid"].get("passageWindowsReused") or 0) for r in rows)
        pas_new = sum(int(r["hybrid"].get("passageWindowsNew") or 0) for r in rows)
        skips = sum(1 for r in rows if r["hybrid"].get("selectiveSkipped"))
        heaps = [float(r["hybrid"]["heapMb"]) for r in rows if r["hybrid"].get("heapMb") is not None]
        out.update({
            "passageWindowsTotal": pas_tot,
            "passageWindowsReused": pas_reused,
            "passageWindowsNew": pas_new,
            "windowReuseRate": round(pas_reused / pas_tot, 4) if pas_tot else 0.0,
            "selectiveSkippedDocs": skips,
            "maxJsHeapMb": round(max(heaps), 2) if heaps else None,
        })
    return out


def main() -> None:
    rows = [json.loads(l) for l in CKPT_JSONL.read_text("utf-8").splitlines() if l.strip()]
    eligible_rows = [r for r in rows if r["word_count"] >= 50]

    report: dict[str, Any] = {
        "totalRecords": len(rows),
        "eligibleLengthRecords": len(eligible_rows),
        "engines": {},
        "subgroups": {},
    }

    for eng in ("prod", "hybrid"):
        all_bin = _compute_binary_suite(rows, eng, include_cluster_ci=True)
        elig_bin = _compute_binary_suite(eligible_rows, eng, include_cluster_ci=True)
        assist = _compute_non_binary(rows, eng, "ai_assisted_human")
        mixed = _compute_mixed_localization(rows, eng)
        perf = _perf_stats(rows, eng)
        report["engines"][eng] = {
            "allInputBinary": all_bin,
            "eligibleLengthBinary": elig_bin,
            "aiAssistedHuman": assist,
            "mixedAuthorshipLocalization": mixed,
            "performance": perf,
        }

        # Subgroups
        by_style = {
            st: _compute_binary_suite([r for r in rows if r["writing_style"] == st], eng)
            for st in sorted({r["writing_style"] for r in rows})
        }
        by_bucket = {
            bk: _compute_binary_suite([r for r in rows if _bucket(r["word_count"]) == bk], eng)
            for bk in ("<50w", "50-99w", "100-299w", "300-799w", "800+w")
        }
        pure_human = [r for r in rows if r["authorship_category"] == "human"]
        by_human_source = {
            src: _compute_binary_suite([r for r in pure_human if (r.get("provenance") or {}).get("source") == src], eng)
            for src in sorted({(r.get("provenance") or {}).get("source", "unknown") for r in pure_human})
        }
        # Raw vs Paraphrased AI & Qwen3 vs Llama (against all human as reference or recall-only)
        by_gen = {}
        for g in ("qwen3_4b_instruct_2507", "llama32_3b_instruct"):
            sub_ai = [r for r in rows if r["authorship_category"] in ("raw_ai", "paraphrased_ai") and (r.get("provenance") or {}).get("generator") == g]
            by_gen[g] = _compute_binary_suite(sub_ai, eng)
        raw_only = _compute_binary_suite([r for r in rows if r["authorship_category"] == "raw_ai"], eng)
        para_only = _compute_binary_suite([r for r in rows if r["authorship_category"] == "paraphrased_ai"], eng)

        report["subgroups"][eng] = {
            "byStyle": by_style,
            "byLengthBucket": by_bucket,
            "byHumanSource": by_human_source,
            "byGeneratorAi": by_gen,
            "rawAiOnly": raw_only,
            "paraphrasedAiOnly": para_only,
        }

    # Preregistered Acceptance Evaluation (on Hybrid vs Targets)
    h_elig = report["engines"]["hybrid"]["eligibleLengthBinary"]
    h_all = report["engines"]["hybrid"]["allInputBinary"]
    h_mix = report["engines"]["hybrid"]["mixedAuthorshipLocalization"]
    h_perf = report["engines"]["hybrid"]["performance"]
    p_all = report["engines"]["prod"]["allInputBinary"]
    p_mix = report["engines"]["prod"]["mixedAuthorshipLocalization"]

    fpr_upper_95 = max(h_all["wilsonCi95"]["explicitFpr"][1], h_all["clusterBootstrapCi95"]["explicitFprClusterCi95"][1])
    gates = {
        "aiRecallGe80Pct_eligibleLength": {"target": 0.80, "observed": h_elig["aiRecall"], "pass": h_elig["aiRecall"] >= 0.80},
        "humanRecogGe90Pct_eligibleLength": {"target": 0.90, "observed": h_elig["humanRecognitionRate"], "pass": h_elig["humanRecognitionRate"] >= 0.90},
        "coverageGe85Pct_eligibleLength": {"target": 0.85, "observed": h_elig["classificationCoverage"], "pass": h_elig["classificationCoverage"] >= 0.85},
        "humanFprUpper95BoundLe1Pct_allInput": {"target": 0.01, "observed": fpr_upper_95, "pass": fpr_upper_95 <= 0.01},
        "passageF1Ge80Pct": {"target": 0.80, "observed": h_mix["passageF1"], "pass": h_mix["passageF1"] >= 0.80},
        "boundaryIouGe60Pct": {"target": 0.60, "observed": h_mix["meanBoundaryIoU"], "pass": h_mix["meanBoundaryIoU"] >= 0.60},
        "zeroLosslessFailures": {"target": 0, "observed": h_mix["losslessReconstructionFailures"], "pass": h_mix["losslessReconstructionFailures"] == 0},
    }
    decisions = {
        "generalDetectionQuality": "GO" if (gates["aiRecallGe80Pct_eligibleLength"]["pass"] and gates["humanRecogGe90Pct_eligibleLength"]["pass"] and gates["coverageGe85Pct_eligibleLength"]["pass"] and gates["humanFprUpper95BoundLe1Pct_allInput"]["pass"]) else "NO-GO",
        "passageLocalizationImprovement": "PASS" if (gates["passageF1Ge80Pct"]["pass"] and gates["boundaryIouGe60Pct"]["pass"] and h_mix["passageF1"] > p_mix["passageF1"]) else "FAIL",
        "experimentalBetaEligibility": "GO" if (gates["humanFprUpper95BoundLe1Pct_allInput"]["pass"] and h_elig["aiRecall"] >= report["engines"]["prod"]["eligibleLengthBinary"]["aiRecall"] and gates["passageF1Ge80Pct"]["pass"] and gates["zeroLosslessFailures"]["pass"] and h_perf["errorCount"] == 0) else "NO-GO",
    }
    report["acceptance"] = {"gates": gates, "decisions": decisions}

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["engine", "scope", "ai_recall", "explicit_fpr", "human_recog", "coverage", "sel_acc", "auroc", "ece", "brier", "passage_f1", "boundary_iou", "mean_ms", "p95_ms"])
        for eng in ("prod", "hybrid"):
            for scope, key in (("all_input", "allInputBinary"), ("eligible_50w+", "eligibleLengthBinary")):
                b = report["engines"][eng][key]
                m = report["engines"][eng]["mixedAuthorshipLocalization"]
                pf = report["engines"][eng]["performance"]
                w.writerow([eng, scope, b["aiRecall"], b["explicitFpr"], b["humanRecognitionRate"], b["classificationCoverage"], b["selectiveAccuracy"], b["auroc"], b["ece"], b["brierScore"], m["passageF1"], m["meanBoundaryIoU"], pf["meanMs"], pf["p95Ms"]])

    print("ANALYSIS COMPLETE. DECISIONS:", json.dumps(decisions, indent=2))
    print("GATES:", json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
