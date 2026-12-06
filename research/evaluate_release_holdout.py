import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import brier_score_loss, roc_auc_score
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
BUNDLE_DIR = ROOT / "hf_dist_bundle"
HOLDOUT_PATH = ROOT / "datasets" / "release_holdout.jsonl"
OUT_PATH = ROOT / "results" / "phase09_release_holdout_eval.json"

# Frozen Phase 03B / 06 / 07B Production Configuration
EXPECTED_SHA256 = "b2302357b2e704b66ac5133032169d55b39cf88d068c3244388dab29b22dc051"
PLATT_COEF = 0.5552
PLATT_INTERCEPT = -0.8457
THR_AI = 0.9769
THR_HUMAN = 0.2907
WINDOW_CONTENT_TOKENS = 510
WINDOW_OVERLAP_TOKENS = 64
MIN_CONFIDENT_WINDOW_TOKENS = 64
MAX_WINDOWS = 120


def clean_markdown(md_text: str) -> str:
    out = re.sub(r"```[\s\S]*?```", "", md_text)
    out = re.sub(r"`[^`]*`", "", out)
    out = re.sub(r"!\[.*?\]\(.*?\)", "", out)
    out = re.sub(r"\[([^\]]+)\]\(.*?\)", r"\1", out)
    out = re.sub(r"(\*\*|__)(.*?)\1", r"\2", out)
    out = re.sub(r"(\*|_)(.*?)\1", r"\2", out)
    out = re.sub(r"#+ ", "", out)
    out = re.sub(r"^>.*$", "", out, flags=re.MULTILINE)
    out = re.sub(r"^(\s*[-*+]|\d+\.)\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*[-*_]{3,}\s*$", "", out, flags=re.MULTILINE)
    out = re.sub(r"\|.*?\|", "", out)
    out = re.sub(r"<.*?>", "", out)
    return out


def clean_text(text: str) -> str:
    t = clean_markdown(text)
    t = t.replace("\n", " ").replace("\t", " ").replace("^M", " ").replace("\r", " ")
    t = t.replace(" ,", ",")
    return re.sub(r" +", " ", t).strip()


def is_dialogue_or_short_fragment(raw_text: str) -> bool:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    speaker = sum(1 for ln in lines if re.match(r"^(?:#?[A-Za-z0-9_ .-]{1,24}#?:)\s+\S", ln))
    if speaker / len(lines) >= 0.5:
        return True
    if len(lines) >= 5:
        short = sum(1 for ln in lines if len(ln.split()) <= 4)
        if short / len(lines) >= 0.7:
            return True
    return False


def is_unsupported_non_latin(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    latin = sum(1 for ch in letters if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("\u00C0" <= ch <= "\u024F"))
    return (latin / len(letters)) < 0.85


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 4)


def segment_tokens(ids: list[int]) -> list[tuple[int, int, list[int]]]:
    n = len(ids)
    if n == 0:
        return []
    if n <= WINDOW_CONTENT_TOKENS:
        return [(0, n, ids)]
    stride = WINDOW_CONTENT_TOKENS - WINDOW_OVERLAP_TOKENS
    wins = []
    start = 0
    while start < n and len(wins) < MAX_WINDOWS:
        end = min(n, start + WINDOW_CONTENT_TOKENS)
        wins.append((start, end, ids[start:end]))
        if end >= n:
            break
        start += stride
    return wins


def dedup_weights(wins: list[tuple[int, int, list[int]]]) -> list[float]:
    if not wins:
        return []
    max_end = max(e for _, e, _ in wins)
    cover = [0] * max_end
    for s, e, _ in wins:
        for i in range(s, e):
            cover[i] += 1
    return [sum(1.0 / cover[i] for i in range(s, e)) for s, e, _ in wins]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    humans = [r for r in records if r["label"] == 0]
    ais = [r for r in records if r["label"] == 1]

    fp = sum(1 for r in humans if r["pred"] == "AI-like")
    hn = sum(1 for r in humans if r["pred"] == "Human-like")
    tp = sum(1 for r in ais if r["pred"] == "AI-like")
    fn_h = sum(1 for r in ais if r["pred"] == "Human-like")
    abstained = sum(1 for r in records if r["pred"] == "Uncertain")
    covered = n - abstained

    y = np.array([r["label"] for r in records], dtype=int)
    p = np.array([r["prob"] for r in records], dtype=float)

    return {
        "n": n,
        "humans_n": len(humans),
        "ais_n": len(ais),
        "fpr": round(fp / len(humans), 4) if humans else None,
        "fpr_ci95": wilson_ci(fp, len(humans)) if humans else None,
        "human_specificity": round(hn / len(humans), 4) if humans else None,
        "ai_recall": round(tp / len(ais), 4) if ais else None,
        "ai_recall_ci95": wilson_ci(tp, len(ais)) if ais else None,
        "ai_fn_as_human": round(fn_h / len(ais), 4) if ais else None,
        "precision": round(tp / max(1, tp + fp), 4) if (tp + fp) > 0 else None,
        "coverage": round(covered / n, 4) if n else None,
        "abstained_n": abstained,
        "auroc": round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) == 2 else None,
        "brier": round(float(brier_score_loss(y, p)), 4) if n else None,
        "ece": compute_ece(y, p) if n else None,
    }


def main() -> None:
    model_path = BUNDLE_DIR / "model_int8.onnx"
    actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert actual_sha == EXPECTED_SHA256, f"SHA mismatch: {actual_sha}"

    tokenizer = AutoTokenizer.from_pretrained(str(BUNDLE_DIR))
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    bos_id = tokenizer.bos_token_id or 0
    eos_id = tokenizer.eos_token_id or 2

    rows = [json.loads(l) for l in HOLDOUT_PATH.open("r", encoding="utf-8") if l.strip()]
    t0 = time.perf_counter()

    records: list[dict[str, Any]] = []
    guard_counts = Counter()

    for r in rows:
        raw_text = r["text"]
        cleaned = clean_text(raw_text.strip())
        if not cleaned:
            guard_counts["empty_after_clean"] += 1
            records.append({
                "label": int(r["label"]),
                "slice_tag": r.get("slice_tag", "unknown"),
                "domain": f"{r.get('dataset','?')}:{r.get('domain','?')}",
                "word_count": 0,
                "prob": 0.5,
                "pred": "Uncertain",
            })
            continue

        wc = len(cleaned.split())
        insuff_len = wc < 50
        non_latin = is_unsupported_non_latin(cleaned)
        dialogue = is_dialogue_or_short_fragment(raw_text)

        ids = tokenizer.encode(cleaned, add_special_tokens=False)
        wins = segment_tokens(ids)
        weights = dedup_weights(wins)

        w_margins = []
        w_probs = []
        w_eff = []
        for (s, e, wids), wt in zip(wins, weights):
            full_ids = [bos_id] + wids + [eos_id]
            arr = np.array([full_ids], dtype=np.int64)
            mask = np.ones_like(arr, dtype=np.int64)
            logits = session.run(None, {"input_ids": arr, "attention_mask": mask})[0][0]
            margin = float(logits[1] - logits[0])
            p_w = sigmoid(PLATT_COEF * margin + PLATT_INTERCEPT)
            short_w = len(wins) > 1 and (e - s) < MIN_CONFIDENT_WINDOW_TOKENS
            w_margins.append(margin)
            w_probs.append((p_w, short_w))
            w_eff.append(wt * (0.25 if short_w else 1.0))

        tot_w = sum(w_eff) or 1.0
        avg_margin = sum(m * wt for m, wt in zip(w_margins, w_eff)) / tot_w
        doc_prob = sigmoid(PLATT_COEF * avg_margin + PLATT_INTERCEPT)

        elig_probs = [p for p, sw in w_probs if not sw]
        has_ai_w = any(p >= THR_AI for p in elig_probs)
        has_h_w = any(p <= THR_HUMAN for p in elig_probs)
        spread = (max(elig_probs) - min(elig_probs)) if elig_probs else 0.0
        heterogeneous = len(wins) > 1 and ((has_ai_w and has_h_w) or spread >= 0.55)

        if insuff_len:
            guard_counts["insufficient_length_<50w"] += 1
        if non_latin:
            guard_counts["non_latin"] += 1
        if dialogue:
            guard_counts["dialogue_guard"] += 1
        if heterogeneous:
            guard_counts["heterogeneous_windows"] += 1

        pred = "Uncertain"
        if not insuff_len and not non_latin and not heterogeneous:
            if doc_prob >= THR_AI:
                pred = "AI-like"
            elif doc_prob <= THR_HUMAN:
                pred = "Human-like"

        records.append({
            "label": int(r["label"]),
            "slice_tag": r.get("slice_tag", "unknown"),
            "domain": f"{r.get('dataset','?')}:{r.get('domain','?')}",
            "word_count": wc,
            "prob": doc_prob,
            "pred": pred,
        })

    elapsed = round(time.perf_counter() - t0, 2)
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_len: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        by_slice[rec["slice_tag"]].append(rec)
        by_domain[rec["domain"]].append(rec)
        wc = rec["word_count"]
        if wc < 100:
            by_len["short_<100w"].append(rec)
        elif wc < 300:
            by_len["medium_100_299w"].append(rec)
        else:
            by_len["long_>=300w"].append(rec)

    report = {
        "model_sha256": actual_sha,
        "holdout_n": len(rows),
        "elapsed_s": elapsed,
        "guard_counts": dict(guard_counts),
        "overall": summarize(records),
        "by_slice": {k: summarize(v) for k, v in sorted(by_slice.items())},
        "by_length": {k: summarize(v) for k, v in sorted(by_len.items())},
        "by_domain": {k: summarize(v) for k, v in sorted(by_domain.items())},
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("HOLDOUT_OVERALL:", json.dumps(report["overall"]))
    print("HOLDOUT_GUARDS:", json.dumps(report["guard_counts"]))
    print("HOLDOUT_SLICES:", json.dumps(report["by_slice"]))
    print("HOLDOUT_LEN:", json.dumps(report["by_length"]))


if __name__ == "__main__":
    main()
