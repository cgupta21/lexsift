"""Evaluates T2_seed2 INT8 in the isolated hybrid pipeline on dev_eval and separated controls."""

from __future__ import annotations

import json
import re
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
EXPORT_DIR = ROOT / "research" / "onnx_exports" / "phase13d_t2_seed2"
OUT_JSON = ROOT / "research" / "results" / "phase13d" / "hybrid_controls_eval.json"


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _group_key(r: dict[str, Any]) -> str:
    prov = r.get("provenance") or {}
    return str(prov.get("lineage_group") or prov.get("source_doc_id") or prov.get("author_id") or prov.get("prompt_family") or r["id"])


def _run_hybrid_t2(engine: RobertaOnnxEngine, raw_text: str, cal: dict[str, Any]) -> dict[str, Any]:
    coef = float(cal["plattCoef"])
    intercept = float(cal["plattIntercept"])
    thr_h = float(cal["thrHumanLike"])
    thr_ai = float(cal["thrAiLike"])

    safeguards = validate_and_assess_input_lex013(raw_text)
    cleaned = safeguards.cleaned_text
    assert engine.tokenizer is not None
    full_ids = list(engine.tokenizer.encode(cleaned, add_special_tokens=False).ids)
    total_tokens = len(full_ids)

    doc_wins, _ = build_token_windows(full_ids, window_content_tokens=510, overlap_tokens=64, max_windows=MAX_DOCUMENT_WINDOWS)
    if not doc_wins:
        doc_wins = [{"windowIndex": 0, "tokenStart": 0, "tokenEnd": total_tokens, "tokenIds": full_ids[:510]}]

    cache: dict[tuple[int, ...], tuple[float, float]] = {}
    doc_logits: list[tuple[float, float]] = []
    for w in doc_wins:
        k = tuple(w["tokenIds"])
        if k not in cache:
            cache[k] = _infer_window_logits(engine, w["tokenIds"])
        doc_logits.append(cache[k])

    wts = compute_deduplicated_token_weights(doc_wins)
    w_sum = sum(wts) or 1.0
    agg_h = sum(lg[0] * wt for lg, wt in zip(doc_logits, wts)) / w_sum
    agg_a = sum(lg[1] * wt for lg, wt in zip(doc_logits, wts)) / w_sum
    doc_prob = _sigmoid(coef * (agg_a - agg_h) + intercept)

    cov_tokens = len({t for w in doc_wins for t in range(w["tokenStart"], w["tokenEnd"])})
    cov_ratio = (cov_tokens / total_tokens) if total_tokens else 0.0
    if safeguards.insufficient_length or safeguards.unsupported_language or cov_ratio < 0.75:
        doc_class = "Uncertain"
    elif doc_prob >= thr_ai:
        doc_class = "AI-like"
    elif doc_prob <= thr_h:
        doc_class = "Human-like"
    else:
        doc_class = "Uncertain"

    passages: list[dict[str, Any]] = []
    reused = new = 0
    if not safeguards.insufficient_length:
        pas_wins, pas_tot = _build_adaptive_passage_windows_lex013(engine, raw_text, window_tokens=256)
        min_from = 0
        for pw in pas_wins:
            k = tuple(pw["tokenIds"])
            if k in cache:
                lg = cache[k]
                reused += 1
            else:
                lg = _infer_window_logits(engine, pw["tokenIds"])
                cache[k] = lg
                new += 1
            p_prob = _sigmoid(coef * (lg[1] - lg[0]) + intercept)
            tok_len = len(pw["tokenIds"])
            if tok_len < MIN_CONFIDENT_WINDOW_TOKENS:
                p_cls = "Uncertain"
            elif p_prob >= thr_ai:
                p_cls = "AI-like"
            elif p_prob <= thr_h:
                p_cls = "Human-like"
            else:
                p_cls = "Uncertain"
            dec = engine.tokenizer.decode(pw["tokenIds"], skip_special_tokens=True)
            s_off, e_off = map_window_to_source_offsets_lex007(dec, raw_text, min_from, pw["tokenStart"], pw["tokenEnd"], max(1, pas_tot))
            min_from = max(min_from, e_off)
            passages.append({
                "windowIndex": pw["windowIndex"],
                "startOffset": s_off,
                "endOffset": e_off,
                "calibratedAiProb": round(p_prob, 4),
                "classification": p_cls,
            })

    ai_p = sum(1 for p in passages if p["classification"] == "AI-like")
    hu_p = sum(1 for p in passages if p["classification"] == "Human-like")
    het = ai_p > 0 and hu_p > 0
    if het:
        doc_class = "Uncertain"
    spans = resolve_passage_spans_lex007(raw_text, passages)
    lossless_ok = (not spans) or ("".join(sp["text"] for sp in spans) == raw_text)
    return {
        "classification": doc_class,
        "calibratedAiProb": round(doc_prob, 4),
        "heterogeneous": het,
        "passages": passages,
        "reused": reused,
        "new": new,
        "losslessOk": lossless_ok,
    }


def main() -> None:
    cal_cfg = json.loads((EXPORT_DIR / "calibration_int8.json").read_text("utf-8"))
    train_groups = {_group_key(r) for r in _load(P13B_DIR / "train.jsonl")}
    ctrl_rows = _load(P13B_DIR / "controls.jsonl")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    engine = RobertaOnnxEngine()
    engine.session = ort.InferenceSession(str(EXPORT_DIR / "model_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    engine.tokenizer = Tokenizer.from_file(str(EXPORT_DIR / "tokenizer.json"))
    engine.tokenizer.no_truncation()

    evaluated_unexposed: list[dict[str, Any]] = []
    evaluated_exposed: list[dict[str, Any]] = []
    for r in ctrl_rows:
        res = _run_hybrid_t2(engine, r["text"], cal_cfg)
        row = {
            "id": r["id"],
            "authorship_category": r["authorship_category"],
            "classification": res["classification"],
            "heterogeneous": res["heterogeneous"],
            "passages": res["passages"],
            "passageBoundaries": r.get("passage_boundaries") or [],
            "losslessOk": res["losslessOk"],
        }
        if _group_key(r) in train_groups:
            evaluated_exposed.append(row)
        else:
            evaluated_unexposed.append(row)

    def _summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        assist = [x for x in subset if x["authorship_category"] == "ai_assisted_human"]
        mixed = [x for x in subset if x["authorship_category"] == "mixed_authorship"]
        pm = compute_passage_metrics(mixed) if mixed else {}
        return {
            "total": len(subset),
            "aiAssistedHuman": {"count": len(assist), "counts": dict(Counter(x["classification"] for x in assist))},
            "mixedAuthorship": {
                "count": len(mixed),
                "docCounts": dict(Counter(x["classification"] for x in mixed)),
                "heterogeneousCount": sum(1 for x in mixed if x["heterogeneous"]),
                "passageMetrics": pm,
            },
            "losslessFailures": sum(1 for x in subset if not x["losslessOk"]),
        }

    out = {
        "unexposedControls": _summarize(evaluated_unexposed),
        "trainExposedControlsDiagnostic": _summarize(evaluated_exposed),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("HYBRID CONTROLS COMPLETE:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
