import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 4)


def extract_linguistic_features(text: str) -> list[float]:
    words = re.findall(r"[A-Za-z']+", text.lower())
    n_w = max(1, len(words))
    # 1. Type-Token Ratio (TTR)
    ttr = len(set(words)) / n_w
    # 2. Hapax legomena ratio
    counts: dict[str, int] = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    hapax = sum(1 for c in counts.values() if c == 1) / n_w
    # 3. Trigram repetition rate
    if n_w >= 3:
        trigrams = [tuple(words[i : i + 3]) for i in range(n_w - 2)]
        trig_rep = 1.0 - (len(set(trigrams)) / len(trigrams))
    else:
        trig_rep = 0.0
    # 4. Sentence length coefficient of variation
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    if len(sents) >= 2:
        slens = np.array([len(s.split()) for s in sents], dtype=float)
        mean_sl = float(np.mean(slens))
        cv_sl = float(np.std(slens) / mean_sl) if mean_sl > 0 else 0.0
    else:
        cv_sl = 0.0
    # 5. Log word count
    log_wc = math.log1p(n_w)
    return [ttr, hapax, trig_rep, cv_sl, log_wc]


def is_dialogue_like(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    speaker = sum(1 for ln in lines if re.match(r"^(?:#?\w[\w .-]{0,24}#?:)\s+\S", ln))
    if speaker / len(lines) >= 0.45:
        return True
    if len(lines) >= 5:
        short = sum(1 for ln in lines if len(ln.split()) <= 4)
        if short / len(lines) >= 0.7:
            return True
    return False


def eval_metrics(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    thr_ai: float,
    thr_h: float,
    abstain_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    y = np.array([r["label"] for r in rows], dtype=int)
    if abstain_mask is None:
        abstain_mask = np.zeros(len(rows), dtype=bool)

    active_h = (y == 0) & (~abstain_mask)
    active_a = (y == 1) & (~abstain_mask)
    all_h = y == 0
    all_a = y == 1

    fp = int(np.sum((probs >= thr_ai) & active_h))
    hn = int(np.sum((probs <= thr_h) & active_h))
    tp = int(np.sum((probs >= thr_ai) & active_a))
    covered = int(np.sum(((probs >= thr_ai) | (probs <= thr_h)) & (~abstain_mask)))

    # Overall denominators (humans_n, ais_n) so abstaining doesn't artificially inflate recall/specificity
    n_h = int(np.sum(all_h))
    n_a = int(np.sum(all_a))
    n = len(rows)

    auroc = round(float(roc_auc_score(y, probs)), 4) if len(np.unique(y)) == 2 else None
    brier = round(float(brier_score_loss(y, probs)), 4)
    ece = compute_ece(y, probs)
    prec = round(tp / max(1, tp + fp), 4)

    return {
        "n": n,
        "fpr": round(fp / max(1, n_h), 4),
        "ai_recall": round(tp / max(1, n_a), 4),
        "precision": prec,
        "human_specificity": round(hn / max(1, n_h), 4),
        "coverage": round(covered / max(1, n), 4),
        "auroc": auroc,
        "brier": brier,
        "ece": ece,
    }


def select_thresholds_1pct(y_cal: np.ndarray, p_cal: np.ndarray, abstain_cal: np.ndarray) -> tuple[float, float]:
    h_probs = np.sort(p_cal[(y_cal == 0) & (~abstain_cal)])
    if len(h_probs) == 0:
        return (0.9769, 0.2907)
    # Strict <= 1% FPR on calibration humans
    max_fp = max(0, int(math.floor(0.01 * len(h_probs))))
    if max_fp == 0:
        thr_ai = float(h_probs[-1]) + 1e-4
    else:
        thr_ai = float(h_probs[-(max_fp + 1)]) + 1e-4
    thr_ai = min(0.9995, max(0.5, thr_ai))

    # Select thr_h targeting <= 2% AI-as-Human FNR on calibration AI
    a_probs = np.sort(p_cal[(y_cal == 1) & (~abstain_cal)])
    if len(a_probs) == 0:
        thr_h = 0.2907
    else:
        max_fn = max(0, int(math.floor(0.02 * len(a_probs))))
        thr_h = float(a_probs[max_fn]) - 1e-4
        thr_h = max(0.01, min(thr_ai - 0.05, thr_h))
    return (round(thr_ai, 4), round(thr_h, 4))


def main() -> None:
    pred_lookup: dict[str, list[float]] = {}
    for p in ["calibration_v2_predictions.jsonl", "test_v2_predictions.jsonl"]:
        for r in load_jsonl(DATASETS_DIR / p):
            if "logit_human" in r and "logit_ai" in r:
                pred_lookup[r["text_hash"]] = [float(r["logit_human"]), float(r["logit_ai"])]

    train_rows = [r for r in load_jsonl(DATASETS_DIR / "phase07_dev_train.jsonl") if r["text_hash"] in pred_lookup]
    cal_rows = [r for r in load_jsonl(DATASETS_DIR / "phase07_dev_cal.jsonl") if r["text_hash"] in pred_lookup]
    eval_rows = [r for r in load_jsonl(DATASETS_DIR / "phase07_dev_eval.jsonl") if r["text_hash"] in pred_lookup]

    for r in train_rows + cal_rows + eval_rows:
        lh, la = pred_lookup[r["text_hash"]]
        r["margin"] = float(la - lh)
        r["word_count"] = len(r["text"].split())
        r["ling"] = extract_linguistic_features(r["text"])
        r["abstain_guard"] = (r["word_count"] < 50) or is_dialogue_like(r["text"])

    y_tr = np.array([r["label"] for r in train_rows], dtype=int)
    y_ca = np.array([r["label"] for r in cal_rows], dtype=int)
    y_ev = np.array([r["label"] for r in eval_rows], dtype=int)

    m_tr = np.array([r["margin"] for r in train_rows])
    m_ca = np.array([r["margin"] for r in cal_rows])
    m_ev = np.array([r["margin"] for r in eval_rows])

    abs_ca = np.array([r["abstain_guard"] for r in cal_rows], dtype=bool)
    abs_ev = np.array([r["abstain_guard"] for r in eval_rows], dtype=bool)

    experiments: dict[str, Any] = {}

    # 0. Baseline (Phase 03B Platt + existing thresholds)
    p_ev_base = np.array([sigmoid(0.5552 * m - 0.8457) for m in m_ev])
    experiments["baseline_phase03b"] = {
        "thr_ai": 0.9769,
        "thr_h": 0.2907,
        "dev_eval": eval_metrics(eval_rows, p_ev_base, 0.9769, 0.2907),
    }

    # Exp A: Refitted Platt on dev_cal + Dialogue/Short-text guard + 1% FPR threshold
    platt_a = LogisticRegression()
    platt_a.fit(m_ca.reshape(-1, 1), y_ca)
    p_ca_a = platt_a.predict_proba(m_ca.reshape(-1, 1))[:, 1]
    p_ev_a = platt_a.predict_proba(m_ev.reshape(-1, 1))[:, 1]
    thr_ai_a, thr_h_a = select_thresholds_1pct(y_ca, p_ca_a, abs_ca)
    experiments["exp_a_platt_and_dialogue_guard"] = {
        "coef": round(float(platt_a.coef_[0][0]), 4),
        "intercept": round(float(platt_a.intercept_[0]), 4),
        "thr_ai": thr_ai_a,
        "thr_h": thr_h_a,
        "dev_eval_no_guard": eval_metrics(eval_rows, p_ev_a, thr_ai_a, thr_h_a),
        "dev_eval_with_guard": eval_metrics(eval_rows, p_ev_a, thr_ai_a, thr_h_a, abs_ev),
    }

    # Exp B: Length-aware calibration (margin + log_wc + margin*log_wc)
    def len_feats(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[r["margin"], math.log1p(r["word_count"]), r["margin"] * math.log1p(r["word_count"])] for r in rows])

    lr_len = LogisticRegression()
    lr_len.fit(len_feats(cal_rows), y_ca)
    p_ca_b = lr_len.predict_proba(len_feats(cal_rows))[:, 1]
    p_ev_b = lr_len.predict_proba(len_feats(eval_rows))[:, 1]
    thr_ai_b, thr_h_b = select_thresholds_1pct(y_ca, p_ca_b, abs_ca)
    experiments["exp_b_length_aware_platt"] = {
        "thr_ai": thr_ai_b,
        "thr_h": thr_h_b,
        "dev_eval_with_guard": eval_metrics(eval_rows, p_ev_b, thr_ai_b, thr_h_b, abs_ev),
    }

    # Exp D: Lightweight Linguistic Features + RoBERTa Margin
    def ling_feats(rows: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[r["margin"]] + r["ling"] for r in rows])

    lr_ling = LogisticRegression(max_iter=500)
    lr_ling.fit(ling_feats(train_rows), y_tr)
    p_ca_d = lr_ling.predict_proba(ling_feats(cal_rows))[:, 1]
    p_ev_d = lr_ling.predict_proba(ling_feats(eval_rows))[:, 1]
    thr_ai_d, thr_h_d = select_thresholds_1pct(y_ca, p_ca_d, abs_ca)
    experiments["exp_d_roberta_plus_linguistic"] = {
        "thr_ai": thr_ai_d,
        "thr_h": thr_h_d,
        "dev_eval_with_guard": eval_metrics(eval_rows, p_ev_d, thr_ai_d, thr_h_d, abs_ev),
    }

    # Exp E: Lightweight Secondary Classifier (TF-IDF + LogisticRegression) blended with RoBERTa
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
    x_tr_tf = vec.fit_transform([r["text"] for r in train_rows])
    x_ca_tf = vec.transform([r["text"] for r in cal_rows])
    x_ev_tf = vec.transform([r["text"] for r in eval_rows])
    clf_tf = LogisticRegression(max_iter=500, C=1.0)
    clf_tf.fit(x_tr_tf, y_tr)
    tf_ca = clf_tf.decision_function(x_ca_tf)
    tf_ev = clf_tf.decision_function(x_ev_tf)

    blend = LogisticRegression()
    blend.fit(np.column_stack([m_ca, tf_ca]), y_ca)
    p_ca_e = blend.predict_proba(np.column_stack([m_ca, tf_ca]))[:, 1]
    p_ev_e = blend.predict_proba(np.column_stack([m_ev, tf_ev]))[:, 1]
    thr_ai_e, thr_h_e = select_thresholds_1pct(y_ca, p_ca_e, abs_ca)
    experiments["exp_e_roberta_plus_tfidf"] = {
        "blend_weights": [round(float(blend.coef_[0][0]), 4), round(float(blend.coef_[0][1]), 4)],
        "thr_ai": thr_ai_e,
        "thr_h": thr_h_e,
        "dev_eval_with_guard": eval_metrics(eval_rows, p_ev_e, thr_ai_e, thr_h_e, abs_ev),
    }

    out = RESULTS_DIR / "phase07_experiments.json"
    out.write_text(json.dumps(experiments, indent=2), encoding="utf-8")
    for k, v in experiments.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
