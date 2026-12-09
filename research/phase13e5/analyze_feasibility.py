"""Phase 13E.5 Bounded Feasibility Analysis:
1. Targeted dialogue safety & format-aware abstention
2. Document-only vs Hybrid architecture comparison
3. Passage architecture diagnosis on isolated mixed controls
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import onnxruntime as ort
from tokenizers import Tokenizer

from backend.pipeline import MAX_DOCUMENT_WINDOWS, MIN_CONFIDENT_WINDOW_TOKENS, RobertaOnnxEngine, _sigmoid, build_token_windows, compute_deduplicated_token_weights
from research.phase12a.metrics import compute_passage_metrics
from research.phase12d.preprocessing import validate_and_assess_input_lex013
from research.phase12e.hybrid import _build_adaptive_passage_windows_lex013, _infer_window_logits
from research.phase12e.source_mapping import map_window_to_source_offsets_lex007

ROOT = Path(__file__).resolve().parent.parent.parent
P13B_DIR = ROOT / "research" / "datasets" / "phase13b"
SDEV_DIR = ROOT / "research" / "datasets" / "phase13e3_safety_dev"
DLG_PATH = ROOT / "research" / "datasets" / "phase13e5_dialogue_dev" / "dialogue_dev.jsonl"
T2_DIR = ROOT / "research" / "onnx_exports" / "phase13d_t2_seed2"
PROD_DIR = ROOT / "research" / "hf_dist_bundle"
OUT_JSON = ROOT / "research" / "results" / "phase13e5" / "feasibility_analysis.json"

SPEAKER_LABEL_RE = re.compile(r"(?:^|\n|\s)(?:Person\d+|Speaker\s*[A-Z0-9]+|Interviewer|Interviewee)\s*:", re.I)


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


def _has_scripted_turns(text: str) -> bool:
    return len(SPEAKER_LABEL_RE.findall(text)) >= 3


def _run_doc_only(eng: RobertaOnnxEngine, text: str, coef: float, intercept: float, thr_h: float, thr_ai: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    sf = validate_and_assess_input_lex013(text)
    assert eng.tokenizer is not None
    full_ids = list(eng.tokenizer.encode(sf.cleaned_text, add_special_tokens=False).ids)
    wins, _ = build_token_windows(full_ids, window_content_tokens=510, overlap_tokens=64, max_windows=MAX_DOCUMENT_WINDOWS)
    if not wins:
        wins = [{"windowIndex": 0, "tokenStart": 0, "tokenEnd": len(full_ids), "tokenIds": full_ids[:510]}]
    logits = [_infer_window_logits(eng, w["tokenIds"]) for w in wins]
    wts = compute_deduplicated_token_weights(wins)
    w_sum = sum(wts) or 1.0
    agg_h = sum(lg[0] * wt for lg, wt in zip(logits, wts)) / w_sum
    agg_a = sum(lg[1] * wt for lg, wt in zip(logits, wts)) / w_sum
    prob = _sigmoid(coef * (agg_a - agg_h) + intercept)
    cov_tokens = len({t for w in wins for t in range(w["tokenStart"], w["tokenEnd"])})
    cov_ratio = (cov_tokens / len(full_ids)) if full_ids else 0.0
    eligible = (not sf.insufficient_length) and (not sf.unsupported_language) and (cov_ratio >= 0.75) and (sf.word_count >= 50)
    if not eligible:
        verdict = "Uncertain"
    elif prob >= thr_ai:
        verdict = "AI-like"
    elif prob <= thr_h:
        verdict = "Human-like"
    else:
        verdict = "Uncertain"
    return {
        "prob": prob,
        "verdict": verdict,
        "eligible": eligible,
        "windows": len(wins),
        "ms": (time.perf_counter() - t0) * 1000.0,
    }


def _run_hybrid(eng: RobertaOnnxEngine, text: str, coef: float, intercept: float, doc_th: float, doc_ta: float, pas_th: float, pas_ta: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    doc = _run_doc_only(eng, text, coef, intercept, doc_th, doc_ta)
    sf = validate_and_assess_input_lex013(text)
    assert eng.tokenizer is not None
    full_ids = list(eng.tokenizer.encode(sf.cleaned_text, add_special_tokens=False).ids)
    wins, _ = build_token_windows(full_ids, window_content_tokens=510, overlap_tokens=64, max_windows=MAX_DOCUMENT_WINDOWS)
    cache = {tuple(w["tokenIds"]): None for w in wins}
    pas_wins, _ = _build_adaptive_passage_windows_lex013(eng, text, window_tokens=256)
    ai_p = hu_p = 0
    for pw in pas_wins:
        k = tuple(pw["tokenIds"])
        if k in cache:
            # In real hybrid, cached logits from doc window are reused; here we only count if <510
            lg = _infer_window_logits(eng, pw["tokenIds"])
        else:
            lg = _infer_window_logits(eng, pw["tokenIds"])
        p_prob = _sigmoid(coef * (lg[1] - lg[0]) + intercept)
        if len(pw["tokenIds"]) >= MIN_CONFIDENT_WINDOW_TOKENS:
            if p_prob >= pas_ta:
                ai_p += 1
            elif p_prob <= pas_th:
                hu_p += 1
    het = ai_p > 0 and hu_p > 0
    verdict = "Uncertain" if het else doc["verdict"]
    return {
        "verdict": verdict,
        "docOnlyVerdict": doc["verdict"],
        "heterogeneous": het,
        "prob": doc["prob"],
        "ms": (time.perf_counter() - t0) * 1000.0,
    }


def _summarize_preds(records: list[dict[str, Any]], verdicts: list[str]) -> dict[str, Any]:
    h_tot = a_tot = tp = fp = tn = fn = abst_h = abst_a = 0
    for r, v in zip(records, verdicts):
        if int(r["label"]) == 0:
            h_tot += 1
            if v == "AI-like":
                fp += 1
            elif v == "Human-like":
                tn += 1
            else:
                abst_h += 1
        else:
            a_tot += 1
            if v == "AI-like":
                tp += 1
            elif v == "Human-like":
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
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    cal_int8 = json.loads((T2_DIR / "calibration_int8.json").read_text("utf-8"))
    coef, intercept = float(cal_int8["plattCoef"]), float(cal_int8["plattIntercept"])

    dev_eval = _load_jsonl(P13B_DIR / "dev_eval.jsonl")
    sdev_h = _load_jsonl(SDEV_DIR / "safety_dev_human.jsonl")
    sdev_a = _load_jsonl(SDEV_DIR / "safety_dev_ai.jsonl")
    dlg_dev = _load_jsonl(DLG_PATH)
    all_records = dev_eval + sdev_h + sdev_a + dlg_dev

    eng_t2 = _load_engine(T2_DIR)
    eng_prod = _load_engine(PROD_DIR)

    # 1. Run Doc-Only & Hybrid on all_records
    print(f"Running doc-only + hybrid comparisons on {len(all_records)} dev records...", flush=True)
    prod_res = [_run_doc_only(eng_prod, r["text"], 0.5552, -0.8457, 0.2907, 0.9769) for r in all_records]
    t2_doc_res = [_run_doc_only(eng_t2, r["text"], coef, intercept, 0.5000, 0.9700) for r in all_records]
    t2_hyb_res = [_run_hybrid(eng_t2, r["text"], coef, intercept, 0.5000, 0.9700, 0.5000, 0.9500) for r in all_records]

    # 2. Dialogue subgroup breakdown & speaker-label stripping ablation
    dlg_indices = [i for i, r in enumerate(all_records) if _has_scripted_turns(r["text"])]
    nat_conv_indices = [i for i, r in enumerate(all_records) if i not in dlg_indices and r.get("writing_style") == "conversational"]
    prose_indices = [i for i, r in enumerate(all_records) if i not in dlg_indices and r.get("writing_style") != "conversational"]

    # Stripping speaker labels ablation on scripted dialogues
    strip_shifts = []
    for i in dlg_indices:
        r = all_records[i]
        stripped = SPEAKER_LABEL_RE.sub(" ", r["text"])
        stripped_res = _run_doc_only(eng_t2, stripped, coef, intercept, 0.5000, 0.9700)
        strip_shifts.append({
            "id": r["id"],
            "label": r["label"],
            "origVerdict": t2_doc_res[i]["verdict"],
            "origProb": round(t2_doc_res[i]["prob"], 4),
            "strippedVerdict": stripped_res["verdict"],
            "strippedProb": round(stripped_res["prob"], 4),
        })

    # Conservative dialogue policy: abstain ('Uncertain') on scripted speaker-turn dialogues
    t2_doc_dlg_abstain = [
        "Uncertain" if i in dlg_indices else t2_doc_res[i]["verdict"]
        for i in range(len(all_records))
    ]
    t2_doc_dlg_strict995 = [
        ("AI-like" if t2_doc_res[i]["prob"] >= 0.995 else ("Human-like" if t2_doc_res[i]["prob"] <= 0.40 else "Uncertain"))
        if i in dlg_indices
        else t2_doc_res[i]["verdict"]
        for i in range(len(all_records))
    ]

    het_changed_verdicts = sum(1 for x in t2_hyb_res if x["verdict"] != x["docOnlyVerdict"])

    # 3. Passage architecture diagnosis on 54 isolated mixed dev controls
    sdev_mixed = _load_jsonl(SDEV_DIR / "safety_dev_mixed.jsonl")
    train_cal_keys = set()
    for r in _load_jsonl(P13B_DIR / "train.jsonl") + _load_jsonl(P13B_DIR / "cal.jsonl"):
        p = r.get("provenance") or {}
        for k in ("lineage_group", "source_doc_id", "author_id", "prompt_family"):
            if p.get(k):
                train_cal_keys.add(f"{k}:{p[k]}")
    p13b_unexposed = []
    for c in _load_jsonl(P13B_DIR / "controls.jsonl"):
        if c.get("authorship_category") == "mixed_authorship":
            p = c.get("provenance") or {}
            if not ({f"{k}:{p[k]}" for k in ("lineage_group", "source_doc_id", "author_id", "prompt_family") if p.get(k)} & train_cal_keys):
                p13b_unexposed.append({"id": c["id"], "text": c["text"], "passageBoundaries": c.get("passage_boundaries") or []})
    mixed_dev = sdev_mixed + p13b_unexposed

    boundary_crossing_wins = total_pas_wins = short_pas_wins = 0
    para_eval_in = []
    adap_eval_in = []
    for m in mixed_dev:
        pas_wins, pas_tot = _build_adaptive_passage_windows_lex013(eng_t2, m["text"], window_tokens=256)
        min_from = 0
        adap_passages = []
        for pw in pas_wins:
            total_pas_wins += 1
            if len(pw["tokenIds"]) < MIN_CONFIDENT_WINDOW_TOKENS:
                short_pas_wins += 1
            lg = _infer_window_logits(eng_t2, pw["tokenIds"])
            prob = _sigmoid(coef * (lg[1] - lg[0]) + intercept)
            dec = eng_t2.tokenizer.decode(pw["tokenIds"], skip_special_tokens=True)
            s_o, e_o = map_window_to_source_offsets_lex007(dec, m["text"], min_from, pw["tokenStart"], pw["tokenEnd"], max(1, pas_tot))
            min_from = max(min_from, e_o)
            # Check if window spans both human and ai boundaries
            w_set = set(range(s_o, e_o))
            touches_h = any((w_set & set(range(int(b["start_char"]), int(b["end_char"])))) for b in m["passageBoundaries"] if b["authorship_label"] == "human")
            touches_a = any((w_set & set(range(int(b["start_char"]), int(b["end_char"])))) for b in m["passageBoundaries"] if b["authorship_label"] == "ai")
            if touches_h and touches_a:
                boundary_crossing_wins += 1
            cls = "Uncertain" if len(pw["tokenIds"]) < MIN_CONFIDENT_WINDOW_TOKENS else ("AI-like" if prob >= 0.95 else ("Human-like" if prob <= 0.50 else "Uncertain"))
            adap_passages.append({"startOffset": s_o, "endOffset": e_o, "classification": cls})
        adap_eval_in.append({"id": m["id"], "passages": adap_passages, "passageBoundaries": m["passageBoundaries"]})

        # Paragraph-level isolation diagnostic (pure paragraph splits without 256-token merging)
        para_passages = []
        pos = 0
        for para in m["text"].split("\n\n"):
            st = m["text"].find(para, pos)
            en = st + len(para)
            pos = en
            ids = list(eng_t2.tokenizer.encode(para, add_special_tokens=False).ids)[:510]
            if not ids:
                continue
            lg = _infer_window_logits(eng_t2, ids)
            prob = _sigmoid(coef * (lg[1] - lg[0]) + intercept)
            cls = "Uncertain" if len(ids) < MIN_CONFIDENT_WINDOW_TOKENS else ("AI-like" if prob >= 0.95 else ("Human-like" if prob <= 0.50 else "Uncertain"))
            para_passages.append({"startOffset": st, "endOffset": en, "classification": cls})
        para_eval_in.append({"id": m["id"], "passages": para_passages, "passageBoundaries": m["passageBoundaries"]})

    out = {
        "dialogueSafety": {
            "scriptedDialogue": {
                "count": len(dlg_indices),
                "beta5": _summarize_preds([all_records[i] for i in dlg_indices], [prod_res[i]["verdict"] for i in dlg_indices]),
                "t2Doc": _summarize_preds([all_records[i] for i in dlg_indices], [t2_doc_res[i]["verdict"] for i in dlg_indices]),
                "t2Strict995": _summarize_preds([all_records[i] for i in dlg_indices], [t2_doc_dlg_strict995[i] for i in dlg_indices]),
                "speakerStrippingAblation": {
                    "humanFpOrig": sum(1 for s in strip_shifts if s["label"] == 0 and s["origVerdict"] == "AI-like"),
                    "humanFpStripped": sum(1 for s in strip_shifts if s["label"] == 0 and s["strippedVerdict"] == "AI-like"),
                    "humanRecOrig": sum(1 for s in strip_shifts if s["label"] == 0 and s["origVerdict"] == "Human-like"),
                    "humanRecStripped": sum(1 for s in strip_shifts if s["label"] == 0 and s["strippedVerdict"] == "Human-like"),
                    "aiRecOrig": sum(1 for s in strip_shifts if s["label"] == 1 and s["origVerdict"] == "AI-like"),
                    "aiRecStripped": sum(1 for s in strip_shifts if s["label"] == 1 and s["strippedVerdict"] == "AI-like"),
                },
            },
            "naturalConversations": {
                "count": len(nat_conv_indices),
                "beta5": _summarize_preds([all_records[i] for i in nat_conv_indices], [prod_res[i]["verdict"] for i in nat_conv_indices]),
                "t2Doc": _summarize_preds([all_records[i] for i in nat_conv_indices], [t2_doc_res[i]["verdict"] for i in nat_conv_indices]),
            },
            "ordinaryProse": {
                "count": len(prose_indices),
                "beta5": _summarize_preds([all_records[i] for i in prose_indices], [prod_res[i]["verdict"] for i in prose_indices]),
                "t2Doc": _summarize_preds([all_records[i] for i in prose_indices], [t2_doc_res[i]["verdict"] for i in prose_indices]),
            },
        },
        "architectureComparisonAllDev": {
            "totalRecords": len(all_records),
            "beta5_prod": {**_summarize_preds(all_records, [x["verdict"] for x in prod_res]), "meanCpuMs": round(sum(x["ms"] for x in prod_res) / len(prod_res), 2)},
            "t2_hybrid_safety": {**_summarize_preds(all_records, [x["verdict"] for x in t2_hyb_res]), "meanCpuMs": round(sum(x["ms"] for x in t2_hyb_res) / len(t2_hyb_res), 2), "verdictsChangedByHeterogeneity": het_changed_verdicts},
            "t2_doc_only": {**_summarize_preds(all_records, [x["verdict"] for x in t2_doc_res]), "meanCpuMs": round(sum(x["ms"] for x in t2_doc_res) / len(t2_doc_res), 2)},
            "t2_doc_only_dialogue_abstain": _summarize_preds(all_records, t2_doc_dlg_abstain),
            "t2_doc_only_dialogue_strict995": _summarize_preds(all_records, t2_doc_dlg_strict995),
        },
        "passageDiagnosis": {
            "mixedControlsCount": len(mixed_dev),
            "totalAdaptiveWindows": total_pas_wins,
            "boundaryCrossingWindows": boundary_crossing_wins,
            "boundaryCrossingRate": round(boundary_crossing_wins / max(1, total_pas_wins), 4),
            "shortWindowsBelowMinConfident": short_pas_wins,
            "adaptive256Metrics": compute_passage_metrics(adap_eval_in),
            "pureParagraphSplitMetrics": compute_passage_metrics(para_eval_in),
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
