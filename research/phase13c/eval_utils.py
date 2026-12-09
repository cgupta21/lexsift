"""Shared Phase 13C evaluation, calibration, and subgroup diagnostics."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import torch

from backend.pipeline import build_token_windows, compute_deduplicated_token_weights
from research.phase12a.metrics import compute_auprc, compute_auroc, compute_calibration_metrics, wilson_ci
from research.phase12d.calibration import _sigmoid, fit_platt
from research.phase12d.preprocessing import clean_text_lex013


@torch.no_grad()
def predict_windowed_margins(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
) -> list[float]:
    """Computes deduplicated 510/64 windowed logits margins matching LEX-013 preprocessing."""
    model.eval()
    window_seqs: list[list[int]] = []
    doc_slices: list[tuple[int, int, list[float]]] = []

    for r in rows:
        cleaned = clean_text_lex013(r["text"].strip())
        ids = tokenizer.encode(cleaned, add_special_tokens=False)
        wins, _ = build_token_windows(ids, window_content_tokens=510, overlap_tokens=64, max_windows=120)
        if not wins:
            wins = [{"windowIndex": 0, "tokenStart": 0, "tokenEnd": len(ids), "tokenIds": ids[:510]}]
        weights = compute_deduplicated_token_weights(wins)
        start_idx = len(window_seqs)
        for w in wins:
            window_seqs.append([0] + list(w["tokenIds"])[:510] + [2])
        doc_slices.append((start_idx, len(window_seqs), weights))

    win_margins: list[float] = []
    for i in range(0, len(window_seqs), batch_size):
        chunk = window_seqs[i : i + batch_size]
        max_len = max(len(x) for x in chunk)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for j, seq in enumerate(chunk):
            inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[j, : len(seq)] = 1
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(input_ids=inp, attention_mask=mask).logits
        diffs = (logits[:, 1] - logits[:, 0]).detach().float().cpu().tolist()
        win_margins.extend(diffs)

    doc_margins: list[float] = []
    for s_idx, e_idx, wts in doc_slices:
        w_sum = sum(wts) or 1.0
        m = sum(win_margins[s_idx + k] * wts[k] for k in range(e_idx - s_idx)) / w_sum
        doc_margins.append(float(m))
    return doc_margins


def fit_and_select_thresholds(
    cal_margins: list[float],
    cal_labels: list[int],
    cal_wcs: list[int],
    max_cal_fpr: float = 0.005,
) -> tuple[float, float, float, float]:
    """Fits Platt (a, b) on cal.jsonl and picks (thr_human, thr_ai) respecting max_cal_fpr."""
    a, b = fit_platt(cal_margins, cal_labels)
    probs = [_sigmoid(a * m + b) for m in cal_margins]

    # Eligible >= 50w human probs determine thr_ai
    h_probs = sorted(p for p, y, wc in zip(probs, cal_labels, cal_wcs) if y == 0 and wc >= 50)
    max_fp = int(math.floor(max_cal_fpr * len(h_probs)))
    if h_probs:
        thr_ai = h_probs[-1] + 1e-4 if max_fp == 0 else h_probs[-(max_fp + 1)] + 1e-4
        thr_ai = round(min(0.999, max(0.60, thr_ai)), 4)
    else:
        thr_ai = 0.9769

    a_probs = sorted(p for p, y, wc in zip(probs, cal_labels, cal_wcs) if y == 1 and wc >= 50)
    max_fn = max(0, int(math.floor(0.01 * len(a_probs))))
    if a_probs:
        thr_h = round(max(0.05, min(thr_ai - 0.10, a_probs[max_fn] - 1e-4)), 4)
    else:
        thr_h = 0.2907

    return a, b, thr_h, thr_ai


def score_subset(
    rows: list[dict[str, Any]],
    margins: list[float],
    platt_a: float,
    platt_b: float,
    thr_h: float,
    thr_ai: float,
) -> dict[str, Any]:
    tp = fp = tn = fn = abs_h = abs_a = 0
    labels: list[int] = []
    probs: list[float] = []

    for r, m in zip(rows, margins):
        y = int(r["label"])
        wc = int(r["word_count"])
        p = _sigmoid(platt_a * m + platt_b)
        labels.append(y)
        probs.append(p)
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
        elif p <= thr_h:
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

    prec = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    rec = round(tp / n_a, 4) if n_a else 0.0
    fpr = round(fp / n_h, 4) if n_h else 0.0
    hrec = round(tn / n_h, 4) if n_h else 0.0
    cov = round(classified / n_tot, 4) if n_tot else 0.0
    sel_acc = round((tp + tn) / classified, 4) if classified else 0.0
    auroc = compute_auroc(labels, probs) if len(set(labels)) == 2 else None
    auprc = compute_auprc(labels, probs) if len(set(labels)) == 2 else None
    brier, ece = compute_calibration_metrics(labels, probs) if labels else (None, None)

    return {
        "count": n_tot,
        "humanCount": n_h,
        "aiCount": n_a,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "abstainedHuman": abs_h,
        "abstainedAi": abs_a,
        "aiPrecision": prec,
        "aiRecall": rec,
        "explicitFpr": fpr,
        "humanRecognitionRate": hrec,
        "classificationCoverage": cov,
        "selectiveAccuracy": sel_acc,
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "brierScore": brier,
        "ece": ece,
        "wilsonCi95": {
            "aiRecall": list(wilson_ci(tp, n_a)),
            "explicitFpr": list(wilson_ci(fp, n_h)),
            "humanRecognitionRate": list(wilson_ci(tn, n_h)),
        },
    }


def evaluate_all_slices(
    dev_rows: list[dict[str, Any]],
    dev_margins: list[float],
    platt_a: float,
    platt_b: float,
    thr_h: float,
    thr_ai: float,
) -> dict[str, Any]:
    overall = score_subset(dev_rows, dev_margins, platt_a, platt_b, thr_h, thr_ai)
    elig_idx = [i for i, r in enumerate(dev_rows) if r["word_count"] >= 50]
    eligible = score_subset(
        [dev_rows[i] for i in elig_idx],
        [dev_margins[i] for i in elig_idx],
        platt_a,
        platt_b,
        thr_h,
        thr_ai,
    )

    def _slice(pred) -> dict[str, Any]:
        idxs = [i for i, r in enumerate(dev_rows) if pred(r)]
        return score_subset([dev_rows[i] for i in idxs], [dev_margins[i] for i in idxs], platt_a, platt_b, thr_h, thr_ai)

    subgroups = {
        "qwen3_4b_instruct_2507": _slice(lambda r: r["label"] == 1 and (r.get("provenance") or {}).get("generator") == "qwen3_4b_instruct_2507"),
        "llama32_3b_instruct": _slice(lambda r: r["label"] == 1 and (r.get("provenance") or {}).get("generator") == "llama32_3b_instruct"),
        "paraphrased_ai": _slice(lambda r: r["authorship_category"] == "paraphrased_ai"),
        "50-99w": _slice(lambda r: 50 <= r["word_count"] < 100),
        "100-149w": _slice(lambda r: 100 <= r["word_count"] < 150),
        "informal": _slice(lambda r: r["writing_style"] == "informal"),
        "conversational": _slice(lambda r: r["writing_style"] == "conversational"),
        "creative": _slice(lambda r: r["writing_style"] == "creative"),
        "personal": _slice(lambda r: r["writing_style"] == "personal"),
        "technical": _slice(lambda r: r["writing_style"] == "technical"),
        "professional": _slice(lambda r: r["writing_style"] == "professional"),
        "academic": _slice(lambda r: r["writing_style"] == "academic"),
    }
    return {"overall": overall, "eligible50wPlus": eligible, "subgroups": subgroups}
