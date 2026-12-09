"""Phase 13E.3 Conservative Threshold & Passage Highlighting Safety Research.

Strict separation:
- Fits/selects candidate thresholds ONLY using cal.jsonl (never dev_eval, safety_dev, or locked holdouts).
- Evaluates document safety & recall on dev_eval.jsonl (n=569) + safety_dev (n=800) = 1,369 dev records (883 human, 486 AI).
- Evaluates passage highlighting safety on 54 strictly isolated mixed controls + 600 pure-human docs.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import onnxruntime as ort
from tokenizers import Tokenizer

from backend.pipeline import MAX_DOCUMENT_WINDOWS, MIN_CONFIDENT_WINDOW_TOKENS, RobertaOnnxEngine, _sigmoid, build_token_windows, compute_deduplicated_token_weights
from research.phase12a.metrics import compute_passage_metrics
from research.phase12d.preprocessing import clean_text_lex013, validate_and_assess_input_lex013
from research.phase12e.hybrid import _build_adaptive_passage_windows_lex013, _infer_window_logits
from research.phase12e.source_mapping import map_window_to_source_offsets_lex007, resolve_passage_spans_lex007

ROOT = Path(__file__).resolve().parent.parent.parent
P13B_DIR = ROOT / "research" / "datasets" / "phase13b"
SDEV_DIR = ROOT / "research" / "datasets" / "phase13e3_safety_dev"
T2_DIR = ROOT / "research" / "onnx_exports" / "phase13d_t2_seed2"
PROD_DIR = ROOT / "research" / "hf_dist_bundle"
OUT_JSON = ROOT / "research" / "results" / "phase13e3" / "safety_recovery_eval.json"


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


def _load_engine(model_dir: Path) -> RobertaOnnxEngine:
    eng = RobertaOnnxEngine()
    eng.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    eng.session = ort.InferenceSession(str(model_dir / "model_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    return eng


def _compute_doc_features(eng: RobertaOnnxEngine, text: str, coef: float, intercept: float) -> dict[str, Any]:
    sf = validate_and_assess_input_lex013(text)
    assert eng.tokenizer is not None
    full_ids = list(eng.tokenizer.encode(sf.cleaned_text, add_special_tokens=False).ids)
    wins, _ = build_token_windows(full_ids, window_content_tokens=510, overlap_tokens=64, max_windows=MAX_DOCUMENT_WINDOWS)
    if not wins:
        wins = [{"windowIndex": 0, "tokenStart": 0, "tokenEnd": len(full_ids), "tokenIds": full_ids[:510]}]
    logits = [_infer_window_logits(eng, w["tokenIds"]) for w in wins]
    win_probs = [_sigmoid(coef * (lg[1] - lg[0]) + intercept) for lg in logits]
    wts = compute_deduplicated_token_weights(wins)
    w_sum = sum(wts) or 1.0
    agg_h = sum(lg[0] * wt for lg, wt in zip(logits, wts)) / w_sum
    agg_a = sum(lg[1] * wt for lg, wt in zip(logits, wts)) / w_sum
    prob = _sigmoid(coef * (agg_a - agg_h) + intercept)
    cov_tokens = len({t for w in wins for t in range(w["tokenStart"], w["tokenEnd"])})
    cov_ratio = (cov_tokens / len(full_ids)) if full_ids else 0.0
    eligible = (not sf.insufficient_length) and (not sf.unsupported_language) and (cov_ratio >= 0.75) and (sf.word_count >= 50)
    return {
        "prob": prob,
        "minWinProb": min(win_probs) if win_probs else prob,
        "eligible": eligible,
    }


def _eval_thresholds(
    records: list[dict[str, Any]],
    feats: list[dict[str, Any]],
    *,
    thr_h: float,
    thr_ai: float,
    require_min_win: float | None = None,
) -> dict[str, Any]:
    h_tot = a_tot = tp = fp = tn = fn = abst_h = abst_a = 0
    for r, f in zip(records, feats):
        lbl = int(r["label"])
        if not f["eligible"]:
            verdict = "Uncertain"
        elif f["prob"] >= thr_ai and (require_min_win is None or f["minWinProb"] >= require_min_win):
            verdict = "AI-like"
        elif f["prob"] <= thr_h:
            verdict = "Human-like"
        else:
            verdict = "Uncertain"

        if lbl == 0:
            h_tot += 1
            if verdict == "AI-like":
                fp += 1
            elif verdict == "Human-like":
                tn += 1
            else:
                abst_h += 1
        else:
            a_tot += 1
            if verdict == "AI-like":
                tp += 1
            elif verdict == "Human-like":
                fn += 1
            else:
                abst_a += 1

    tot = h_tot + a_tot
    decided = tp + fp + tn + fn
    return {
        "total": tot,
        "humanCount": h_tot,
        "aiCount": a_tot,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "aiRecall": round(tp / max(1, a_tot), 4),
        "humanRecognition": round(tn / max(1, h_tot), 4),
        "explicitFpr": round(fp / max(1, h_tot), 4),
        "fprWilsonCi95": _wilson_ci(fp, h_tot),
        "coverage": round(decided / max(1, tot), 4),
        "selectiveAccuracy": round((tp + tn) / max(1, decided), 4),
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    cal_int8 = json.loads((T2_DIR / "calibration_int8.json").read_text("utf-8"))
    coef, intercept = float(cal_int8["plattCoef"]), float(cal_int8["plattIntercept"])

    cal_rows = _load_jsonl(P13B_DIR / "cal.jsonl")
    dev_eval_rows = _load_jsonl(P13B_DIR / "dev_eval.jsonl")
    sdev_human = _load_jsonl(SDEV_DIR / "safety_dev_human.jsonl")
    sdev_ai = _load_jsonl(SDEV_DIR / "safety_dev_ai.jsonl")
    sdev_rows = sdev_human + sdev_ai
    combined_dev = dev_eval_rows + sdev_rows

    eng_t2 = _load_engine(T2_DIR)
    eng_prod = _load_engine(PROD_DIR)

    print("Computing T2_seed2 features on cal, dev_eval, safety_dev...", flush=True)
    cal_feats = [_compute_doc_features(eng_t2, r["text"], coef, intercept) for r in cal_rows]
    dev_feats = [_compute_doc_features(eng_t2, r["text"], coef, intercept) for r in dev_eval_rows]
    sdev_feats = [_compute_doc_features(eng_t2, r["text"], coef, intercept) for r in sdev_rows]
    comb_feats = dev_feats + sdev_feats

    print("Computing production baseline features on combined dev...", flush=True)
    prod_feats = [_compute_doc_features(eng_prod, r["text"], 0.5552, -0.8457) for r in combined_dev]

    configs = [
        ("original_T2_seed2_int8", 0.6022, 0.9117, None),
        ("C1_thrH50_thrAi95", 0.5000, 0.9500, None),
        ("C2_thrH50_thrAi97", 0.5000, 0.9700, None),
        ("C3_thrH50_thrAi9769", 0.5000, 0.9769, None),
        ("C4_thrH40_thrAi9850", 0.4000, 0.9850, None),
        ("C5_thrH50_thrAi9769_winMin50", 0.5000, 0.9769, 0.5000),
        ("C6_thrH50_thrAi9700_winMin50", 0.5000, 0.9700, 0.5000),
    ]

    doc_results: dict[str, Any] = {
        "deployedFakespotInt8_combinedDev": _eval_thresholds(combined_dev, prod_feats, thr_h=0.2907, thr_ai=0.9769),
        "candidates": {},
    }
    for name, th, ta, mw in configs:
        doc_results["candidates"][name] = {
            "thrHuman": th,
            "thrAi": ta,
            "requireMinWindow": mw,
            "calFit": _eval_thresholds(cal_rows, cal_feats, thr_h=th, thr_ai=ta, require_min_win=mw),
            "devEval": _eval_thresholds(dev_eval_rows, dev_feats, thr_h=th, thr_ai=ta, require_min_win=mw),
            "safetyDev": _eval_thresholds(sdev_rows, sdev_feats, thr_h=th, thr_ai=ta, require_min_win=mw),
            "combinedDev": _eval_thresholds(combined_dev, comb_feats, thr_h=th, thr_ai=ta, require_min_win=mw),
        }

    # Passage highlighting safety on 40 sdev_mixed + 14 strictly unexposed phase13b mixed + 200 sdev_human
    sdev_mixed = _load_jsonl(SDEV_DIR / "safety_dev_mixed.jsonl")
    # Load the 14 strictly unexposed phase13b mixed controls
    train_cal_keys = set()
    for r in _load_jsonl(P13B_DIR / "train.jsonl") + cal_rows:
        p = r.get("provenance") or {}
        for k in ("lineage_group", "source_doc_id", "author_id", "prompt_family"):
            if p.get(k):
                train_cal_keys.add(f"{k}:{p[k]}")
    p13b_unexposed_mixed = []
    for c in _load_jsonl(P13B_DIR / "controls.jsonl"):
        if c.get("authorship_category") != "mixed_authorship":
            continue
        p = c.get("provenance") or {}
        keys = {f"{k}:{p[k]}" for k in ("lineage_group", "source_doc_id", "author_id", "prompt_family") if p.get(k)}
        if not (keys & train_cal_keys):
            p13b_unexposed_mixed.append({
                "id": c["id"],
                "text": c["text"],
                "passageBoundaries": c.get("passage_boundaries") or [],
            })

    all_mixed_dev = sdev_mixed + p13b_unexposed_mixed
    print(f"Running adaptive-256 passage inference on {len(all_mixed_dev)} mixed + 200 pure-human docs...", flush=True)

    mixed_cache: list[dict[str, Any]] = []
    for m in all_mixed_dev:
        pas_wins, pas_tot = _build_adaptive_passage_windows_lex013(eng_t2, m["text"], window_tokens=256)
        min_from = 0
        win_items = []
        for pw in pas_wins:
            lg = _infer_window_logits(eng_t2, pw["tokenIds"])
            p_prob = _sigmoid(coef * (lg[1] - lg[0]) + intercept)
            dec = eng_t2.tokenizer.decode(pw["tokenIds"], skip_special_tokens=True)
            s_off, e_off = map_window_to_source_offsets_lex007(dec, m["text"], min_from, pw["tokenStart"], pw["tokenEnd"], max(1, pas_tot))
            min_from = max(min_from, e_off)
            win_items.append({
                "windowIndex": pw["windowIndex"],
                "startOffset": s_off,
                "endOffset": e_off,
                "tokenCount": len(pw["tokenIds"]),
                "prob": p_prob,
            })
        mixed_cache.append({"id": m["id"], "text": m["text"], "passageBoundaries": m["passageBoundaries"], "wins": win_items})

    pure_h_sample = sdev_human[:200]
    pure_h_cache: list[list[dict[str, Any]]] = []
    for h_doc in pure_h_sample:
        pas_wins, pas_tot = _build_adaptive_passage_windows_lex013(eng_t2, h_doc["text"], window_tokens=256)
        win_items = []
        for pw in pas_wins:
            lg = _infer_window_logits(eng_t2, pw["tokenIds"])
            p_prob = _sigmoid(coef * (lg[1] - lg[0]) + intercept)
            win_items.append({"tokenCount": len(pw["tokenIds"]), "prob": p_prob})
        pure_h_cache.append(win_items)

    passage_sweep = []
    for p_th, p_ta in [
        (0.6022, 0.9117),
        (0.5000, 0.9500),
        (0.5000, 0.9700),
        (0.5000, 0.9769),
        (0.5000, 0.9850),
        (0.5000, 0.9900),
    ]:
        eval_in = []
        gt_h_chars = false_h_chars = het_cnt = lossless_fail = 0
        for item in mixed_cache:
            passages = []
            for w in item["wins"]:
                if w["tokenCount"] < MIN_CONFIDENT_WINDOW_TOKENS:
                    cls = "Uncertain"
                elif w["prob"] >= p_ta:
                    cls = "AI-like"
                elif w["prob"] <= p_th:
                    cls = "Human-like"
                else:
                    cls = "Uncertain"
                passages.append({
                    "windowIndex": w["windowIndex"],
                    "startOffset": w["startOffset"],
                    "endOffset": w["endOffset"],
                    "classification": cls,
                    "calibratedAiProb": round(w["prob"], 4),
                })
            spans = resolve_passage_spans_lex007(item["text"], passages)
            if spans and "".join(sp["text"] for sp in spans) != item["text"]:
                lossless_fail += 1
            if any(p["classification"] == "AI-like" for p in passages) and any(p["classification"] == "Human-like" for p in passages):
                het_cnt += 1
            gt_h = set()
            for b in item["passageBoundaries"]:
                if b.get("authorship_label") == "human":
                    gt_h.update(range(int(b["start_char"]), int(b["end_char"])))
            pred_a = set()
            for p in passages:
                if p["classification"] == "AI-like":
                    pred_a.update(range(int(p["startOffset"]), int(p["endOffset"])))
            gt_h_chars += len(gt_h)
            false_h_chars += len(gt_h & pred_a)
            eval_in.append({"id": item["id"], "passages": passages, "passageBoundaries": item["passageBoundaries"]})

        pm = compute_passage_metrics(eval_in)
        pure_h_flagged = sum(
            1
            for wins in pure_h_cache
            if any(w["tokenCount"] >= MIN_CONFIDENT_WINDOW_TOKENS and w["prob"] >= p_ta for w in wins)
        )
        passage_sweep.append({
            "thrPassageHuman": p_th,
            "thrPassageAi": p_ta,
            **pm,
            "falseHumanHighlightRate": round(false_h_chars / max(1, gt_h_chars), 4),
            "falseHumanHighlightChars": false_h_chars,
            "totalHumanCharsInMixed": gt_h_chars,
            "heterogeneousRate": round(het_cnt / max(1, len(mixed_cache)), 4),
            "pureHumanDocsHighlighted": pure_h_flagged,
            "pureHumanDocHighlightRate": round(pure_h_flagged / max(1, len(pure_h_cache)), 4),
            "losslessFailures": lossless_fail,
        })

    out = {
        "documentThresholdResearch": doc_results,
        "passageHighlightingSafety": {
            "mixedControlsCount": len(all_mixed_dev),
            "pureHumanDocsTested": len(pure_h_cache),
            "sweep": passage_sweep,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("SAFETY RECOVERY EVAL COMPLETE")
    for k, v in doc_results["candidates"].items():
        cd = v["combinedDev"]
        print(f"  {k}: rec={cd['aiRecall']} hrec={cd['humanRecognition']} fpr={cd['explicitFpr']} ({cd['fp']}/{cd['humanCount']}) ci={cd['fprWilsonCi95']} cov={cd['coverage']}")
    print("PASSAGE SWEEP:")
    for ps in passage_sweep:
        print(f"  thrAi={ps['thrPassageAi']}: F1={ps['passageF1']} IoU={ps['meanBoundaryIoU']} falseH={ps['falseHumanHighlightRate']} pureH_hl={ps['pureHumanDocHighlightRate']}")


if __name__ == "__main__":
    main()
