"""Calibration fitting (Platt, Temperature, Isotonic, Length-aware) and threshold sweeps."""

from __future__ import annotations

import math
from typing import Any

from backend.pipeline import PLATT_COEF, PLATT_INTERCEPT, THR_AI_LIKE, THR_HUMAN_LIKE
from research.phase12a.metrics import compute_calibration_metrics, wilson_ci


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def fit_platt(margins: list[float], labels: list[int], steps: int = 400, lr: float = 0.05) -> tuple[float, float]:
    """Fits logistic regression p = sigmoid(a * margin + b) on calibration data."""
    a, b = 1.0, 0.0
    n = max(1, len(margins))
    for _ in range(steps):
        ga = 0.0
        gb = 0.0
        for m, y in zip(margins, labels):
            p = _sigmoid(a * m + b)
            diff = p - y
            ga += diff * m
            gb += diff
        # Light L2 regularization
        a -= lr * (ga / n + 1e-4 * a)
        b -= lr * (gb / n + 1e-4 * b)
    return round(a, 6), round(b, 6)


def fit_temperature(margins: list[float], labels: list[int]) -> float:
    """Finds scalar temperature T > 0 minimizing NLL of sigmoid(margin / T)."""
    best_t = 1.0
    best_nll = float("inf")
    for k in range(1, 201):
        t = 0.1 * k
        nll = 0.0
        for m, y in zip(margins, labels):
            p = min(1.0 - 1e-12, max(1e-12, _sigmoid(m / t)))
            nll -= y * math.log(p) + (1 - y) * math.log(1.0 - p)
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return round(best_t, 4)


def fit_isotonic(margins: list[float], labels: list[int]) -> list[tuple[float, float]]:
    """Fits Pool-Adjacent-Violators (PAVA) monotonic calibration mapping."""
    paired = sorted(zip(margins, labels), key=lambda x: x[0])
    blocks: list[list[float]] = []  # [sum_y, count, min_x, max_x]
    for x, y in paired:
        blocks.append([float(y), 1.0, x, x])
        while len(blocks) >= 2:
            b1, b2 = blocks[-2], blocks[-1]
            if (b1[0] / b1[1]) > (b2[0] / b2[1]):
                merged = [b1[0] + b2[0], b1[1] + b2[1], b1[2], b2[3]]
                blocks.pop()
                blocks.pop()
                blocks.append(merged)
            else:
                break
    return [(b[3], round(b[0] / b[1], 6)) for b in blocks]


def apply_isotonic(x: float, curve: list[tuple[float, float]]) -> float:
    if not curve:
        return 0.5
    for threshold_x, p in curve:
        if x <= threshold_x:
            return p
    return curve[-1][1]


def fit_length_aware_platt(
    margins: list[float],
    word_counts: list[int],
    labels: list[int],
) -> dict[str, tuple[float, float]]:
    short_m = [m for m, wc in zip(margins, word_counts) if wc < 150]
    short_y = [y for y, wc in zip(labels, word_counts) if wc < 150]
    long_m = [m for m, wc in zip(margins, word_counts) if wc >= 150]
    long_y = [y for y, wc in zip(labels, word_counts) if wc >= 150]
    return {
        "lt150": fit_platt(short_m, short_y) if len(short_m) >= 20 else fit_platt(margins, labels),
        "ge150": fit_platt(long_m, long_y) if len(long_m) >= 20 else fit_platt(margins, labels),
    }


def evaluate_calibrated_probs(
    probs: list[float],
    labels: list[int],
    word_counts: list[int],
    thr_human: float,
    thr_ai: float,
) -> dict[str, Any]:
    tp = fp = tn = fn = abs_h = abs_a = 0
    for p, y, wc in zip(probs, labels, word_counts):
        if wc < 50:
            if y == 1:
                abs_a += 1
            else:
                abs_h += 1
            continue
        if p >= thr_ai:
            if y == 1:
                tp += 1
            else:
                fp += 1
        elif p <= thr_human:
            if y == 0:
                tn += 1
            else:
                fn += 1
        else:
            if y == 1:
                abs_a += 1
            else:
                abs_h += 1

    n_h = tn + fp + abs_h
    n_a = tp + fn + abs_a
    n_tot = n_h + n_a
    classified = tp + fp + tn + fn
    brier, ece = compute_calibration_metrics(labels, probs)
    return {
        "thrHuman": thr_human,
        "thrAi": thr_ai,
        "aiRecall": round(tp / n_a, 4) if n_a else 0.0,
        "aiPrecision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "explicitFpr": round(fp / n_h, 4) if n_h else 0.0,
        "explicitFprCi95": wilson_ci(fp, n_h),
        "humanRecognitionRate": round(tn / n_h, 4) if n_h else 0.0,
        "coverage": round(classified / n_tot, 4) if n_tot else 0.0,
        "selectiveAccuracy": round((tp + tn) / classified, 4) if classified else 0.0,
        "brierScore": brier,
        "ece": ece,
        "counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "absH": abs_h, "absA": abs_a},
    }


def select_conservative_thresholds(
    cal_probs: list[float],
    cal_labels: list[int],
    cal_wcs: list[int],
    max_cal_fpr: float = 0.01,
) -> tuple[float, float]:
    """Selects (thr_human, thr_ai) on calibration data maximizing recall+coverage under FPR <= 1%."""
    best = (THR_HUMAN_LIKE, THR_AI_LIKE)
    best_score = -1.0
    for th in (0.15, 0.20, 0.25, 0.2907, 0.35, 0.40):
        for ta in (0.75, 0.80, 0.85, 0.90, 0.94, 0.96, 0.9769):
            if th >= ta:
                continue
            m = evaluate_calibrated_probs(cal_probs, cal_labels, cal_wcs, th, ta)
            if m["explicitFpr"] <= max_cal_fpr:
                score = m["aiRecall"] + 0.5 * m["humanRecognitionRate"] + 0.25 * m["coverage"]
                if score > best_score:
                    best_score = score
                    best = (th, ta)
    return best
