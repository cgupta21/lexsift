"""Phase 13E.6A Bounded Calibration-Only Investigation & Dialogue Safeguard Bypass Check.

Fits/checks thrHumanLike ONLY on cal.jsonl (n=526), keeping thrAiLike=0.9700 and
scripted-dialogue thrAi=0.9950 fixed. Evaluates generalized turn-based speaker
safeguard against renamed speaker labels and ordinary prose.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import onnxruntime as ort
from tokenizers import Tokenizer

from backend.pipeline import MAX_DOCUMENT_WINDOWS, RobertaOnnxEngine, _sigmoid, build_token_windows, compute_deduplicated_token_weights
from research.phase12d.preprocessing import validate_and_assess_input_lex013
from research.phase12e.hybrid import _infer_window_logits

ROOT = Path(__file__).resolve().parent.parent.parent
P13B_DIR = ROOT / "research" / "datasets" / "phase13b"
SDEV_DIR = ROOT / "research" / "datasets" / "phase13e3_safety_dev"
DLG_PATH = ROOT / "research" / "datasets" / "phase13e5_dialogue_dev" / "dialogue_dev.jsonl"
T2_DIR = ROOT / "research" / "onnx_exports" / "phase13d_t2_seed2"
OUT_JSON = ROOT / "research" / "results" / "phase13e6a" / "cal_and_dialogue_check.json"

# Generalized turn-based speaker-label detector (catches Person1:, Speaker A:, Alice:, Q:, Host:, etc.)
LINE_SPEAKER_RE = re.compile(r"^\s*[A-Z][A-Za-z0-9_.\- ]{0,20}:\s+\S", re.M)
INLINE_SPEAKER_RE = re.compile(r"(?:^|\s)(?:Person\d+|Speaker\s*[A-Z0-9]+|Interviewer|Interviewee|[QA])\s*:", re.I)


def _has_scripted_dialogue(text: str) -> bool:
    line_turns = len(LINE_SPEAKER_RE.findall(text))
    inline_turns = len(INLINE_SPEAKER_RE.findall(text))
    return line_turns >= 3 or inline_turns >= 3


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


def _load_engine() -> RobertaOnnxEngine:
    eng = RobertaOnnxEngine()
    eng.tokenizer = Tokenizer.from_file(str(T2_DIR / "tokenizer.json"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    eng.session = ort.InferenceSession(str(T2_DIR / "model_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    return eng


def _infer_prob(eng: RobertaOnnxEngine, text: str, coef: float, intercept: float) -> tuple[float, bool]:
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
    return prob, eligible


def _eval_probs(rows: list[dict[str, Any]], probs: list[tuple[float, bool]], dlg_flags: list[bool], thr_h: float, thr_ai: float = 0.9700, dlg_thr_ai: float = 0.9950) -> dict[str, Any]:
    h_tot = a_tot = tp = fp = tn = fn = abst_h = abst_a = 0
    for r, (prob, elig), is_dlg in zip(rows, probs, dlg_flags):
        eff_ai = dlg_thr_ai if is_dlg else thr_ai
        if not elig:
            v = "Uncertain"
        elif prob >= eff_ai:
            v = "AI-like"
        elif prob <= thr_h:
            v = "Human-like"
        else:
            v = "Uncertain"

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
        "thrHuman": thr_h,
        "thrAi": thr_ai,
        "dlgThrAi": dlg_thr_ai,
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

    cal_rows = _load_jsonl(P13B_DIR / "cal.jsonl")
    dev_rows = _load_jsonl(P13B_DIR / "dev_eval.jsonl") + _load_jsonl(SDEV_DIR / "safety_dev_human.jsonl") + _load_jsonl(SDEV_DIR / "safety_dev_ai.jsonl") + _load_jsonl(DLG_PATH)

    eng = _load_engine()
    cal_probs = [_infer_prob(eng, r["text"], coef, intercept) for r in cal_rows]
    dev_probs = [_infer_prob(eng, r["text"], coef, intercept) for r in dev_rows]
    cal_dlg = [_has_scripted_dialogue(r["text"]) for r in cal_rows]
    dev_dlg = [_has_scripted_dialogue(r["text"]) for r in dev_rows]

    cal_sweep = [_eval_probs(cal_rows, cal_probs, cal_dlg, th) for th in (0.5000, 0.5500, 0.6022)]
    dev_comp = [_eval_probs(dev_rows, dev_probs, dev_dlg, th) for th in (0.5000, 0.5500, 0.6022)]

    # Dialogue subgroup & bypass resistance test
    dlg_indices = [i for i, d in enumerate(dev_dlg) if d]
    non_dlg_prose_triggered = sum(1 for i, r in enumerate(dev_rows) if dev_dlg[i] and not str(r.get("id", "")).startswith("p13e5_dlg_") and (r.get("provenance") or {}).get("source") != "legacy:mage_test:dialogsum")
    dlg_subset = [dev_rows[i] for i in dlg_indices]
    dlg_probs_sub = [dev_probs[i] for i in dlg_indices]
    dlg_flags_sub = [True] * len(dlg_subset)
    dlg_metrics_at_6022 = _eval_probs(dlg_subset, dlg_probs_sub, dlg_flags_sub, 0.6022)

    # Bypass test: rename Person1:/Person2: -> Alice:/Bob: and Host:/Guest: on 10 scripted dialogues
    sample_dlgs = [r for r in _load_jsonl(DLG_PATH) if r["label"] == 0][:10]
    bypass_check = {
        "origDetected": sum(1 for r in sample_dlgs if _has_scripted_dialogue(r["text"])),
        "renamedAliceBobDetected": sum(1 for r in sample_dlgs if _has_scripted_dialogue(r["text"].replace("Person1:", "Alice:").replace("Person2:", "Bob:"))),
        "renamedQADetected": sum(1 for r in sample_dlgs if _has_scripted_dialogue(r["text"].replace("Person1:", "Q:").replace("Person2:", "A:"))),
    }

    out = {
        "calOnlySweep": cal_sweep,
        "devComparison": dev_comp,
        "dialogueSubgroupAtThrH6022": dlg_metrics_at_6022,
        "generalizedDetectorProseTriggers": non_dlg_prose_triggered,
        "bypassResistanceTest": bypass_check,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
