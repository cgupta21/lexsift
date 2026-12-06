"""Phase 03B calibration evaluation (Temperature, Platt, Isotonic) and 3-class uncertainty."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def compute_ece_and_reliability(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    diagram: list[dict[str, Any]] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(y_prob[mask]))
            frac_pos = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(mean_p - frac_pos)
            diagram.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": cnt,
                    "mean_pred": round(mean_p, 4),
                    "frac_pos": round(frac_pos, 4),
                }
            )
        else:
            diagram.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "mean_pred": None, "frac_pos": None})
    return round(float(ece), 4), diagram


def fit_temperature(logit_diff: np.ndarray, y_true: np.ndarray) -> float:
    def nll(temp: float) -> float:
        p = np.clip(expit(logit_diff / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def evaluate_three_class(
    y_true: np.ndarray, p_cal: np.ndarray, thr_human: float, thr_ai: float
) -> dict[str, Any]:
    n = len(y_true)
    pred_ai = p_cal >= thr_ai
    pred_human = p_cal <= thr_human
    uncertain = ~(pred_ai | pred_human)

    n_uncertain = int(np.sum(uncertain))
    coverage = (n - n_uncertain) / n if n else 0.0
    abstention = n_uncertain / n if n else 0.0

    human_mask = y_true == 0
    ai_mask = y_true == 1
    n_h = int(np.sum(human_mask))
    n_a = int(np.sum(ai_mask))

    fp_all = int(np.sum(pred_ai & human_mask))
    fn_all = int(np.sum(pred_human & ai_mask))
    tp_all = int(np.sum(pred_ai & ai_mask))
    tn_all = int(np.sum(pred_human & human_mask))

    decided_mask = ~uncertain
    decided_y = y_true[decided_mask]
    decided_pred_ai = pred_ai[decided_mask]
    decided_h = int(np.sum(decided_y == 0))
    decided_a = int(np.sum(decided_y == 1))

    precision_decided = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    recall_all_ai = tp_all / n_a if n_a > 0 else 0.0
    recall_decided_ai = tp_all / decided_a if decided_a > 0 else 0.0
    fpr_all_human = fp_all / n_h if n_h > 0 else 0.0
    fnr_all_ai = fn_all / n_a if n_a > 0 else 0.0
    fpr_decided = fp_all / decided_h if decided_h > 0 else 0.0
    fnr_decided = fn_all / decided_a if decided_a > 0 else 0.0

    return {
        "n": n,
        "n_human": n_h,
        "n_ai": n_a,
        "thr_human": round(thr_human, 4),
        "thr_ai": round(thr_ai, 4),
        "classification_coverage": round(coverage, 4),
        "abstention_rate": round(abstention, 4),
        "counts": {
            "tp_ai_like": tp_all,
            "fp_ai_like": fp_all,
            "tn_human_like": tn_all,
            "fn_human_like": fn_all,
            "uncertain_human": int(np.sum(uncertain & human_mask)),
            "uncertain_ai": int(np.sum(uncertain & ai_mask)),
        },
        "achieved_fpr_all_human": round(fpr_all_human, 4),
        "achieved_fpr_all_human_ci95": wilson_ci(fp_all, n_h),
        "achieved_fnr_all_ai": round(fnr_all_ai, 4),
        "achieved_fnr_all_ai_ci95": wilson_ci(fn_all, n_a),
        "recall_all_ai": round(recall_all_ai, 4),
        "recall_all_ai_ci95": wilson_ci(tp_all, n_a),
        "decided_precision": round(precision_decided, 4),
        "decided_recall": round(recall_decided_ai, 4),
        "decided_fpr": round(fpr_decided, 4),
        "decided_fnr": round(fnr_decided, 4),
    }


def main() -> None:
    ds_dir = Path("research/datasets")
    cal_rows = load_jsonl(ds_dir / "calibration_v2_predictions.jsonl")
    test_rows = load_jsonl(ds_dir / "test_v2_predictions.jsonl")

    cal_y = np.array([r["label"] for r in cal_rows], dtype=int)
    cal_p_raw = np.array([r["prob_ai"] for r in cal_rows], dtype=np.float64)
    cal_ld = np.array([r["logit_ai"] - r["logit_human"] for r in cal_rows], dtype=np.float64)
    cal_groups = np.array([r["group_key"] for r in cal_rows])

    test_y = np.array([r["label"] for r in test_rows], dtype=int)
    test_p_raw = np.array([r["prob_ai"] for r in test_rows], dtype=np.float64)
    test_ld = np.array([r["logit_ai"] - r["logit_human"] for r in test_rows], dtype=np.float64)

    # 5-fold GroupKFold CV on calibration_v2 ONLY to select calibration method
    gkf = GroupKFold(n_splits=5)
    oof: dict[str, np.ndarray] = {
        "uncalibrated": cal_p_raw.copy(),
        "temperature": np.zeros_like(cal_p_raw),
        "platt": np.zeros_like(cal_p_raw),
        "isotonic": np.zeros_like(cal_p_raw),
    }

    for tr_idx, va_idx in gkf.split(cal_ld, cal_y, groups=cal_groups):
        temp = fit_temperature(cal_ld[tr_idx], cal_y[tr_idx])
        oof["temperature"][va_idx] = expit(cal_ld[va_idx] / temp)

        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(cal_ld[tr_idx].reshape(-1, 1), cal_y[tr_idx])
        oof["platt"][va_idx] = lr.predict_proba(cal_ld[va_idx].reshape(-1, 1))[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(cal_p_raw[tr_idx], cal_y[tr_idx])
        oof["isotonic"][va_idx] = iso.predict(cal_p_raw[va_idx])

    cv_summary: dict[str, Any] = {}
    for method, probs in oof.items():
        brier = round(float(brier_score_loss(cal_y, probs)), 4)
        ece, _ = compute_ece_and_reliability(cal_y, probs)
        cv_summary[method] = {"cal_oof_brier": brier, "cal_oof_ece": ece}

    best_method = min(cv_summary.keys(), key=lambda m: (cv_summary[m]["cal_oof_brier"], cv_summary[m]["cal_oof_ece"]))

    # Fit all calibrators on full calibration_v2 and evaluate on test_v2
    temp_full = fit_temperature(cal_ld, cal_y)
    lr_full = LogisticRegression(C=1.0, solver="lbfgs").fit(cal_ld.reshape(-1, 1), cal_y)
    iso_full = IsotonicRegression(out_of_bounds="clip").fit(cal_p_raw, cal_y)

    cal_map = {
        "uncalibrated": (cal_p_raw, test_p_raw),
        "temperature": (expit(cal_ld / temp_full), expit(test_ld / temp_full)),
        "platt": (
            lr_full.predict_proba(cal_ld.reshape(-1, 1))[:, 1],
            lr_full.predict_proba(test_ld.reshape(-1, 1))[:, 1],
        ),
        "isotonic": (iso_full.predict(cal_p_raw), iso_full.predict(test_p_raw)),
    }

    test_cal_metrics: dict[str, Any] = {}
    for method, (_, tp) in cal_map.items():
        brier = round(float(brier_score_loss(test_y, tp)), 4)
        ece, rel = compute_ece_and_reliability(test_y, tp)
        test_cal_metrics[method] = {
            "test_brier": brier,
            "test_ece": ece,
            "test_auroc": round(float(roc_auc_score(test_y, tp)), 4),
            "reliability_diagram": rel,
        }

    # Select thresholds on calibration_v2 ONLY using best_method
    cal_best_p, test_best_p = cal_map[best_method]
    cal_h_probs = cal_best_p[cal_y == 0]
    cal_a_probs = cal_best_p[cal_y == 1]

    # Target <= 1% FPR on calibration human samples (conformal quantile)
    n_cal_h = len(cal_h_probs)
    q_high = min(1.0, math.ceil((n_cal_h + 1) * 0.99) / n_cal_h)
    thr_ai = float(np.quantile(cal_h_probs, q_high))
    # Target <= 5% FNR on calibration AI samples for Human-like threshold
    thr_human = float(np.quantile(cal_a_probs, 0.05))
    if thr_human >= thr_ai:
        thr_human = max(0.05, thr_ai - 0.15)

    three_class_all = evaluate_three_class(test_y, test_best_p, thr_human, thr_ai)

    # Also evaluate >= 50 words subset (evidence-based minimum length)
    mask_50w = np.array([r["word_count"] >= 50 for r in test_rows])
    three_class_50w = evaluate_three_class(
        test_y[mask_50w], test_best_p[mask_50w], thr_human, thr_ai
    )

    out = {
        "selected_method_from_cal_cv": best_method,
        "cal_cv_summary": cv_summary,
        "fitted_params": {
            "temperature": round(temp_full, 4),
            "platt_coef": round(float(lr_full.coef_[0][0]), 4),
            "platt_intercept": round(float(lr_full.intercept_[0]), 4),
            "thr_ai_target_1pct_fpr_cal": round(thr_ai, 4),
            "thr_human_target_5pct_fnr_cal": round(thr_human, 4),
        },
        "test_calibration_metrics": test_cal_metrics,
        "three_class_test_all": three_class_all,
        "three_class_test_ge50words": three_class_50w,
    }

    out_path = Path("research/results/calibration_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
