"""Comprehensive Phase 12A evaluation metrics (abstention-aware, calibration, passage, grouped)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from research.phase12a.schema import PURE_BINARY_CATEGORIES


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def compute_auroc(labels: list[int], scores: list[float]) -> float | None:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    while i < len(paired):
        j = i
        while j < len(paired) and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if paired[k][1] == 1:
                rank_sum += avg_rank
        i = j
    u = rank_sum - pos * (pos + 1) / 2.0
    return round(u / (pos * neg), 4)


def compute_auprc(labels: list[int], scores: list[float]) -> float | None:
    pos = sum(labels)
    if pos == 0:
        return None
    paired = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    for _, y in paired:
        if y == 1:
            tp += 1
            ap += tp / (tp + fp)
        else:
            fp += 1
    return round(ap / pos, 4)


def compute_calibration_metrics(
    labels: list[int],
    probs: list[float],
    n_bins: int = 10,
) -> tuple[float | None, float | None]:
    if not labels:
        return None, None
    n = len(labels)
    brier = sum((p - y) ** 2 for y, p in zip(labels, probs)) / n
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i
            for i, p in enumerate(probs)
            if (p >= lo and p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idxs:
            continue
        acc = sum(labels[i] for i in idxs) / len(idxs)
        conf = sum(probs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return round(brier, 4), round(ece, 4)


def compute_risk_coverage_curve(
    labels: list[int],
    probs: list[float],
    steps: int = 5,
) -> list[dict[str, float]]:
    if not labels:
        return []
    # Sort descending by confidence distance from 0.5
    ranked = sorted(
        zip(labels, probs),
        key=lambda x: abs(x[1] - 0.5),
        reverse=True,
    )
    n = len(ranked)
    curve: list[dict[str, float]] = []
    for s in range(1, steps + 1):
        k = max(1, round(n * (s / steps)))
        sub = ranked[:k]
        correct = sum(1 for y, p in sub if (1 if p >= 0.5 else 0) == y)
        acc = correct / len(sub)
        curve.append(
            {
                "coverage": round(len(sub) / n, 4),
                "selectiveAccuracy": round(acc, 4),
                "risk": round(1.0 - acc, 4),
            }
        )
    return curve


def compute_binary_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes abstention-aware metrics on pure binary samples (human vs raw_ai/paraphrased_ai)."""
    pure = [r for r in records if r["authorship_category"] in PURE_BINARY_CATEGORIES]
    total = len(pure)
    if total == 0:
        return {"count": 0}

    humans = [r for r in pure if r["authorship_category"] == "human"]
    ais = [r for r in pure if r["authorship_category"] in {"raw_ai", "paraphrased_ai"}]

    tp = sum(1 for r in ais if r["classification"] == "AI-like")
    fn_explicit = sum(1 for r in ais if r["classification"] == "Human-like")
    abstain_ai = sum(1 for r in ais if r["classification"] == "Uncertain")

    tn = sum(1 for r in humans if r["classification"] == "Human-like")
    fp_explicit = sum(1 for r in humans if r["classification"] == "AI-like")
    abstain_human = sum(1 for r in humans if r["classification"] == "Uncertain")

    classified = tp + fn_explicit + tn + fp_explicit
    abstained = abstain_ai + abstain_human

    ai_precision = (tp / (tp + fp_explicit)) if (tp + fp_explicit) > 0 else 0.0
    ai_recall_effective = (tp / len(ais)) if ais else 0.0
    ai_recall_selective = (tp / (tp + fn_explicit)) if (tp + fn_explicit) > 0 else 0.0
    ai_f1 = (
        (2 * ai_precision * ai_recall_effective / (ai_precision + ai_recall_effective))
        if (ai_precision + ai_recall_effective) > 0
        else 0.0
    )

    human_recog = (tn / len(humans)) if humans else 0.0
    explicit_fpr = (fp_explicit / len(humans)) if humans else 0.0
    explicit_fnr = (fn_explicit / len(ais)) if ais else 0.0
    effective_ai_miss_rate = ((fn_explicit + abstain_ai) / len(ais)) if ais else 0.0
    coverage = classified / total
    selective_acc = ((tp + tn) / classified) if classified > 0 else 0.0

    scored = [r for r in pure if r.get("calibratedAiProb") is not None]
    y_true = [0 if r["authorship_category"] == "human" else 1 for r in scored]
    y_prob = [float(r["calibratedAiProb"]) for r in scored]
    brier, ece = compute_calibration_metrics(y_true, y_prob)

    return {
        "count": total,
        "humanCount": len(humans),
        "aiCount": len(ais),
        "tp": tp,
        "fp": fp_explicit,
        "tn": tn,
        "fn": fn_explicit,
        "abstainedHuman": abstain_human,
        "abstainedAi": abstain_ai,
        "aiPrecision": round(ai_precision, 4),
        "aiRecall": round(ai_recall_effective, 4),
        "aiRecallSelective": round(ai_recall_selective, 4),
        "aiF1": round(ai_f1, 4),
        "humanRecognitionRate": round(human_recog, 4),
        "explicitFpr": round(explicit_fpr, 4),
        "explicitFnr": round(explicit_fnr, 4),
        "effectiveAiMissRate": round(effective_ai_miss_rate, 4),
        "abstentionRateOverall": round(abstained / total, 4),
        "abstentionRateHuman": round(abstain_human / len(humans), 4) if humans else 0.0,
        "abstentionRateAi": round(abstain_ai / len(ais), 4) if ais else 0.0,
        "classificationCoverage": round(coverage, 4),
        "selectiveAccuracy": round(selective_acc, 4),
        "auroc": compute_auroc(y_true, y_prob),
        "auprc": compute_auprc(y_true, y_prob),
        "brierScore": brier,
        "ece": ece,
        "riskCoverageCurve": compute_risk_coverage_curve(y_true, y_prob),
        "confidenceIntervals95": {
            "explicitFpr": wilson_ci(fp_explicit, len(humans)),
            "aiRecall": wilson_ci(tp, len(ais)),
            "humanRecognitionRate": wilson_ci(tn, len(humans)),
            "classificationCoverage": wilson_ci(classified, total),
            "selectiveAccuracy": wilson_ci(tp + tn, classified),
        },
    }


def compute_non_binary_category_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluates ai_assisted_human and mixed_authorship separately from binary classification."""
    out: dict[str, Any] = {}
    for cat in ("ai_assisted_human", "mixed_authorship"):
        sub = [r for r in records if r["authorship_category"] == cat]
        n = len(sub)
        if n == 0:
            out[cat] = {"count": 0}
            continue
        probs = [float(r["calibratedAiProb"]) for r in sub if r.get("calibratedAiProb") is not None]
        out[cat] = {
            "count": n,
            "aiLikeCount": sum(1 for r in sub if r["classification"] == "AI-like"),
            "humanLikeCount": sum(1 for r in sub if r["classification"] == "Human-like"),
            "uncertainCount": sum(1 for r in sub if r["classification"] == "Uncertain"),
            "heterogeneousFlagRate": round(
                sum(1 for r in sub if r.get("heterogeneous")) / n, 4
            ),
            "abstentionRate": round(
                sum(1 for r in sub if r["classification"] == "Uncertain") / n, 4
            ),
            "meanCalibratedAiProb": round(sum(probs) / len(probs), 4) if probs else None,
        }
    return out


def compute_passage_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Computes character-level AI passage precision, recall, F1, and boundary IoU overlap."""
    with_gt = [r for r in records if r.get("passageBoundaries")]
    if not with_gt:
        return {"documentsEvaluated": 0}

    total_pred_ai_chars = 0
    total_gt_ai_chars = 0
    total_overlap_chars = 0
    iou_sum = 0.0

    for r in with_gt:
        gt_ai = [b for b in r["passageBoundaries"] if b["authorship_label"] in {"ai", "ai_assisted"}]
        pred_ai = [p for p in r.get("passages", []) if p["classification"] == "AI-like"]

        gt_chars: set[int] = set()
        for b in gt_ai:
            gt_chars.update(range(int(b["start_char"]), int(b["end_char"])))

        pred_chars: set[int] = set()
        for p in pred_ai:
            pred_chars.update(range(int(p["startOffset"]), int(p["endOffset"])))

        inter = len(gt_chars & pred_chars)
        union = len(gt_chars | pred_chars)
        total_pred_ai_chars += len(pred_chars)
        total_gt_ai_chars += len(gt_chars)
        total_overlap_chars += inter
        iou_sum += (inter / union) if union > 0 else 1.0

    prec = (total_overlap_chars / total_pred_ai_chars) if total_pred_ai_chars > 0 else 0.0
    rec = (total_overlap_chars / total_gt_ai_chars) if total_gt_ai_chars > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "documentsEvaluated": len(with_gt),
        "passagePrecision": round(prec, 4),
        "passageRecall": round(rec, 4),
        "passageF1": round(f1, 4),
        "meanBoundaryIoU": round(iou_sum / len(with_gt), 4),
    }


def compute_grouped_metrics(
    records: list[dict[str, Any]],
    group_field: str,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[str(r.get(group_field) or "unknown")].append(r)

    result: dict[str, Any] = {}
    for k in sorted(groups):
        sub = groups[k]
        binary = compute_binary_metrics(sub)
        result[k] = {
            "totalRecords": len(sub),
            "binary": binary,
            "uncertainCount": sum(1 for r in sub if r["classification"] == "Uncertain"),
        }
    return result
