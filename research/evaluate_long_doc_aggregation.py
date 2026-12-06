import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "hf_dist_bundle"
CAL_PATH = ROOT / "datasets" / "calibration_v2.jsonl"
TEST_PATH = ROOT / "datasets" / "test_v2.jsonl"
OUT_PATH = ROOT / "results" / "phase06_aggregation_eval.json"

# Existing Phase 03B Platt parameters (from src/inference/modelManifest.ts)
PLATT_COEF = 0.5552
PLATT_INTERCEPT = -0.8457
WIN_THR_AI = 0.9769
WIN_THR_HUMAN = 0.2907


def platt_prob(logit_h: float, logit_a: float) -> float:
    margin = logit_a - logit_h
    z = PLATT_COEF * margin + PLATT_INTERCEPT
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def segment_tokens(token_ids: list[int], window_content: int, overlap: int) -> list[tuple[int, int, list[int]]]:
    """Returns list of (start_idx, end_idx, content_ids) over raw non-special token_ids."""
    n = len(token_ids)
    if n == 0:
        return []
    if n <= window_content:
        return [(0, n, token_ids)]
    stride = max(1, window_content - overlap)
    windows: list[tuple[int, int, list[int]]] = []
    start = 0
    while start < n:
        end = min(n, start + window_content)
        windows.append((start, end, token_ids[start:end]))
        if end >= n:
            break
        start += stride
    return windows


def deduplicated_weights(windows: list[tuple[int, int, list[int]]]) -> list[float]:
    """
    Assign each token position 1/cover_count weight across overlapping windows,
    then sum per window so total weight == unique covered tokens (no double counting).
    """
    if not windows:
        return []
    max_end = max(end for _, end, _ in windows)
    cover = [0] * max_end
    for start, end, _ in windows:
        for idx in range(start, end):
            cover[idx] += 1
    weights: list[float] = []
    for start, end, _ in windows:
        w = sum(1.0 / cover[idx] for idx in range(start, end))
        weights.append(w)
    return weights


def infer_windows(
    session: ort.InferenceSession,
    windows: list[tuple[int, int, list[int]]],
    bos_id: int,
    eos_id: int,
) -> list[dict[str, float]]:
    results = []
    for start, end, ids in windows:
        full_ids = [bos_id] + ids + [eos_id]
        arr = np.array([full_ids], dtype=np.int64)
        mask = np.ones_like(arr, dtype=np.int64)
        logits = session.run(None, {"input_ids": arr, "attention_mask": mask})[0][0]
        lh, la = float(logits[0]), float(logits[1])
        p = platt_prob(lh, la)
        results.append({
            "start": float(start),
            "end": float(end),
            "tokens": float(len(ids)),
            "logit_h": lh,
            "logit_a": la,
            "margin": la - lh,
            "prob": p,
        })
    return results


def build_long_eval_suite(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    humans = [r for r in rows if r["label"] in (0, "human")]
    ais = [r for r in rows if r["label"] in (1, "ai")]
    rng.shuffle(humans)
    rng.shuffle(ais)

    docs: list[dict[str, Any]] = []
    # 1. Native >512 token docs
    for r in rows:
        lbl = "human" if r["label"] in (0, "human") else "ai"
        docs.append({"text": r["text"], "label": lbl, "kind": "native"})

    # 2. Concatenated multi-passage human docs (4 passages)
    for i in range(0, min(len(humans) - 4, 80), 4):
        chunk = "\n\n".join(humans[i + j]["text"] for j in range(4))
        docs.append({"text": chunk, "label": "human", "kind": "concat_human_4"})

    # 3. Concatenated multi-passage AI docs (4 passages)
    for i in range(0, min(len(ais) - 4, 80), 4):
        chunk = "\n\n".join(ais[i + j]["text"] for j in range(4))
        docs.append({"text": chunk, "label": "ai", "kind": "concat_ai_4"})

    # 4. Mixed docs (AI at start, middle, end)
    for i in range(min(15, len(humans) // 3, len(ais))):
        h1 = humans[i * 3]["text"]
        h2 = humans[i * 3 + 1]["text"]
        h3 = humans[i * 3 + 2]["text"]
        a1 = ais[i]["text"]
        docs.append({"text": f"{a1}\n\n{h1}\n\n{h2}\n\n{h3}", "label": "mixed", "kind": "mixed_start"})
        docs.append({"text": f"{h1}\n\n{a1}\n\n{h2}\n\n{h3}", "label": "mixed", "kind": "mixed_middle"})
        docs.append({"text": f"{h1}\n\n{h2}\n\n{h3}\n\n{a1}", "label": "mixed", "kind": "mixed_end"})

    return docs


def aggregate_doc(
    win_res: list[dict[str, float]],
    weights: list[float],
    method: str,
) -> float:
    if not win_res:
        return 0.5
    if method == "naive_prob_mean":
        return sum(w["prob"] for w in win_res) / len(win_res)
    if method == "cov_prob_mean":
        tot = sum(weights) or 1.0
        return sum(w["prob"] * wt for w, wt in zip(win_res, weights)) / tot
    if method == "cov_logit_platt":
        tot = sum(weights) or 1.0
        avg_margin = sum(w["margin"] * wt for w, wt in zip(win_res, weights)) / tot
        return sigmoid(PLATT_COEF * avg_margin + PLATT_INTERCEPT)
    if method == "max_prob":
        return max(w["prob"] for w in win_res)
    raise ValueError(method)


def evaluate_config(
    session: ort.InferenceSession,
    tokenizer: Any,
    docs: list[dict[str, Any]],
    window_content: int,
    overlap: int,
) -> dict[str, Any]:
    bos_id = tokenizer.bos_token_id or 0
    eos_id = tokenizer.eos_token_id or 2
    t0 = time.perf_counter()

    records = []
    for d in docs:
        ids = tokenizer.encode(d["text"], add_special_tokens=False)
        if d["kind"] == "native" and len(ids) <= 510:
            continue
        windows = segment_tokens(ids, window_content, overlap)
        weights = deduplicated_weights(windows)
        win_res = infer_windows(session, windows, bos_id, eos_id)
        records.append({
            "label": d["label"],
            "kind": d["kind"],
            "n_tokens": len(ids),
            "n_windows": len(windows),
            "win_probs": [w["prob"] for w in win_res],
            "naive_prob_mean": aggregate_doc(win_res, weights, "naive_prob_mean"),
            "cov_prob_mean": aggregate_doc(win_res, weights, "cov_prob_mean"),
            "cov_logit_platt": aggregate_doc(win_res, weights, "cov_logit_platt"),
            "max_prob": aggregate_doc(win_res, weights, "max_prob"),
        })

    elapsed = time.perf_counter() - t0
    methods = ["naive_prob_mean", "cov_prob_mean", "cov_logit_platt", "max_prob"]
    summary: dict[str, Any] = {
        "window_content": window_content,
        "overlap": overlap,
        "doc_count": len(records),
        "elapsed_s": round(elapsed, 2),
        "methods": {},
    }

    humans = [r for r in records if r["label"] == "human"]
    ais = [r for r in records if r["label"] == "ai"]
    mixed = [r for r in records if r["label"] == "mixed"]

    for m in methods:
        # Evaluate with single-window thresholds first
        fp_win_thr = sum(1 for r in humans if r[m] >= WIN_THR_AI)
        tp_win_thr = sum(1 for r in ais if r[m] >= WIN_THR_AI)
        hn_win_thr = sum(1 for r in humans if r[m] <= WIN_THR_HUMAN)
        # Find 1% FPR threshold on human docs
        h_scores = sorted(r[m] for r in humans)
        idx_99 = min(len(h_scores) - 1, max(0, int(math.ceil(0.99 * len(h_scores))) - 1))
        thr_1pct = h_scores[idx_99] if h_scores else WIN_THR_AI
        fp_1pct = sum(1 for r in humans if r[m] > thr_1pct)
        tp_1pct = sum(1 for r in ais if r[m] >= max(thr_1pct, WIN_THR_AI))

        # Mixed detection: any window >= WIN_THR_AI and any window <= WIN_THR_HUMAN
        mixed_detected = sum(
            1
            for r in mixed
            if any(p >= WIN_THR_AI for p in r["win_probs"])
            and any(p <= WIN_THR_HUMAN for p in r["win_probs"])
        )

        # Window-count FPR check (1-2 windows vs 3+ windows)
        h_few = [r for r in humans if r["n_windows"] <= 2]
        h_many = [r for r in humans if r["n_windows"] >= 3]
        fpr_few = (sum(1 for r in h_few if r[m] >= WIN_THR_AI) / len(h_few)) if h_few else 0.0
        fpr_many = (sum(1 for r in h_many if r[m] >= WIN_THR_AI) / len(h_many)) if h_many else 0.0

        summary["methods"][m] = {
            "humans_n": len(humans),
            "ais_n": len(ais),
            "mixed_n": len(mixed),
            "fpr_at_win_thr": round(fp_win_thr / max(1, len(humans)), 4),
            "recall_at_win_thr": round(tp_win_thr / max(1, len(ais)), 4),
            "human_specificity_at_win_thr": round(hn_win_thr / max(1, len(humans)), 4),
            "thr_1pct_cal": round(thr_1pct, 4),
            "fpr_at_1pct_cal": round(fp_1pct / max(1, len(humans)), 4),
            "recall_at_max_thr": round(tp_1pct / max(1, len(ais)), 4),
            "fpr_few_windows": round(fpr_few, 4),
            "fpr_many_windows": round(fpr_many, 4),
            "mixed_heterogeneity_recall": round(mixed_detected / max(1, len(mixed)), 4),
        }

    return summary


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    session = ort.InferenceSession(str(MODEL_DIR / "model_int8.onnx"), providers=["CPUExecutionProvider"])

    cal_rows = load_jsonl(CAL_PATH)
    test_rows = load_jsonl(TEST_PATH)

    cal_docs = build_long_eval_suite(cal_rows, seed=42)
    test_docs = build_long_eval_suite(test_rows, seed=99)

    configs = [
        (510, 0),
        (510, 64),
        (510, 128),
        (384, 64),
    ]

    report: dict[str, Any] = {"calibration": [], "test": []}
    for wc, ov in configs:
        res_cal = evaluate_config(session, tokenizer, cal_docs, wc, ov)
        report["calibration"].append(res_cal)
        print(f"CAL ({wc}, ov={ov}):", json.dumps(res_cal["methods"]["cov_logit_platt"]), flush=True)

    # Run best config (510, 64) + baseline (510, 0) on test_v2 long suite
    for wc, ov in [(510, 0), (510, 64)]:
        res_test = evaluate_config(session, tokenizer, test_docs, wc, ov)
        report["test"].append(res_test)
        print(f"TEST ({wc}, ov={ov}):", json.dumps(res_test["methods"]), flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
