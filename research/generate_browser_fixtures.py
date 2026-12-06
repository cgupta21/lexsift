"""Validate INT8 Platt calibration on test_v2 and generate Python-to-browser parity fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.special import expit
from sklearn.metrics import brier_score_loss, roc_auc_score
from transformers import AutoTokenizer

from calibrate_detector import compute_ece_and_reliability, evaluate_three_class, load_jsonl
from detector_engine import MAX_MODEL_TOKENS, MODEL_ID, MODEL_REVISION, clean_text

# Full-precision Platt parameters from Phase 03B calibration_v2
PLATT_COEF = 0.5552
PLATT_INTERCEPT = -0.8457
THR_AI_LIKE = 0.9769
THR_HUMAN_LIKE = 0.2907


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def run_int8_dataset(
    sess: ort.InferenceSession, tokenizer: Any, rows: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs_raw, probs_cal = [], []
    y_true = []
    for r in rows:
        prepared = clean_text(r["text"])
        enc = tokenizer(prepared, return_tensors="np", truncation=True, max_length=MAX_MODEL_TOKENS)
        logits = sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0]
        soft = softmax_np(logits)
        ld = float(logits[0, 1] - logits[0, 0])
        p_cal = float(expit(PLATT_COEF * ld + PLATT_INTERCEPT))
        probs_raw.append(float(soft[0, 1]))
        probs_cal.append(p_cal)
        y_true.append(int(r["label"]))
    return np.array(y_true), np.array(probs_raw), np.array(probs_cal)


def build_parity_fixtures(sess: ort.InferenceSession, tokenizer: Any) -> list[dict[str, Any]]:
    samples = [
        {
            "id": "empty_ws",
            "category": "validation_error",
            "text": "   \n\t  ",
            "expected_error": "EMPTY_INPUT",
        },
        {
            "id": "markup_only",
            "category": "validation_error",
            "text": "```python\nprint('hello')\n```\n\n> quoted line",
            "expected_error": "EMPTY_AFTER_CLEANING",
        },
        {
            "id": "short_human_lt50",
            "category": "short_lt50",
            "text": "I walked to the corner bakery this morning and bought two sourdough loaves before heading home.",
        },
        {
            "id": "markdown_cleaning",
            "category": "markdown_clean",
            "text": "# Project Update\n\nHere is a **bold** summary with a [reference link](https://example.com) and `inline_code` inside a normal paragraph about software testing and local browser verification.",
        },
        {
            "id": "unicode_smart_quotes",
            "category": "unicode",
            "text": "“Local-first software,” she remarked—pausing briefly—gives users full control over their own documents & privacy without sending text to external servers.",
        },
        {
            "id": "medium_human_50_149",
            "category": "medium_50_149",
            "text": (
                "When we rebuilt the greenhouse roof last autumn, we noticed that the old cedar rafters had absorbed "
                "decades of condensation along the north wall. Instead of replacing the entire frame at once, my neighbor "
                "helped me splice seasoned fir boards beside the softest beams and seal the joints with linseed oil. "
                "It took three rainy weekends, a borrowed miter saw, and plenty of patience, yet the glass panels finally "
                "sit level without rattling whenever coastal gusts sweep across the garden."
            ),
        },
        {
            "id": "long_ai_style_ge150",
            "category": "long_ge150",
            "text": (
                "In recent years, the rapid proliferation of large language models has transformed how organizations "
                "generate, synthesize, and distribute written information across digital platforms. Furthermore, these "
                "advanced architectures demonstrate remarkable fluency in producing coherent, contextually appropriate "
                "prose across a wide variety of domains, ranging from technical documentation to creative narratives. "
                "However, this unprecedented capability also introduces significant challenges regarding content "
                "authenticity, provenance verification, and information integrity. Consequently, researchers and "
                "practitioners have increasingly focused on developing robust, transparent, and privacy-preserving "
                "detection methodologies that operate reliably under real-world conditions. Moreover, by emphasizing "
                "calibrated uncertainty estimates rather than brittle binary assertions, modern analytical frameworks "
                "empower reviewers to interpret probabilistic signals responsibly while acknowledging inherent "
                "limitations such as domain shift, text length sensitivity, and human-in-the-loop editing."
            ),
        },
        {
            "id": "truncated_gt512_tokens",
            "category": "truncated",
            "text": " ".join(
                [
                    "Precision document inspection requires careful attention to tokenization limits and coverage."
                    for _ in range(60)
                ]
            ),
        },
    ]

    fixtures: list[dict[str, Any]] = []
    for item in samples:
        if "expected_error" in item:
            fixtures.append(item)
            continue

        cleaned = clean_text(item["text"])
        word_count = len(cleaned.split())
        full_enc = tokenizer(cleaned, add_special_tokens=True, truncation=False, return_attention_mask=False)
        total_tokens = len(full_enc["input_ids"])
        enc = tokenizer(cleaned, return_tensors="np", truncation=True, max_length=MAX_MODEL_TOKENS)
        input_ids = enc["input_ids"][0].tolist()
        attention_mask = enc["attention_mask"][0].tolist()
        analyzed_tokens = len(input_ids)
        truncated = total_tokens > MAX_MODEL_TOKENS
        token_coverage = round(analyzed_tokens / total_tokens, 4)

        logits = sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0]
        soft = softmax_np(logits)
        lh = float(logits[0, 0])
        la = float(logits[0, 1])
        ph = float(soft[0, 0])
        pa = float(soft[0, 1])
        p_cal = float(expit(PLATT_COEF * (la - lh) + PLATT_INTERCEPT))
        classification = (
            "AI-like"
            if p_cal >= THR_AI_LIKE
            else ("Human-like" if p_cal <= THR_HUMAN_LIKE else "Uncertain")
        )

        fixtures.append(
            {
                "id": item["id"],
                "category": item["category"],
                "text": item["text"],
                "cleaned_text": cleaned,
                "word_count": word_count,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "total_tokens": total_tokens,
                "analyzed_tokens": analyzed_tokens,
                "truncated": truncated,
                "token_coverage": token_coverage,
                "raw_logits": [round(lh, 6), round(la, 6)],
                "prob_human": round(ph, 6),
                "prob_ai": round(pa, 6),
                "calibrated_prob_ai": round(p_cal, 6),
                "classification": classification,
            }
        )
    return fixtures


def main() -> None:
    prod_dir = Path("research/onnx_exports/fakespot-roberta-prod")
    int8_path = prod_dir / "model_int8.onnx"
    tokenizer = AutoTokenizer.from_pretrained(prod_dir)
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    test_rows = load_jsonl(Path("research/datasets/test_v2_predictions.jsonl"))
    y_true, probs_raw, probs_cal = run_int8_dataset(sess, tokenizer, test_rows)

    brier_cal = round(float(brier_score_loss(y_true, probs_cal)), 4)
    ece_cal, rel_cal = compute_ece_and_reliability(y_true, probs_cal)
    auroc_cal = round(float(roc_auc_score(y_true, probs_cal)), 4)
    three_class_all = evaluate_three_class(y_true, probs_cal, THR_HUMAN_LIKE, THR_AI_LIKE)

    mask_50w = np.array([r["word_count"] >= 50 for r in test_rows])
    three_class_50w = evaluate_three_class(
        y_true[mask_50w], probs_cal[mask_50w], THR_HUMAN_LIKE, THR_AI_LIKE
    )

    int8_cal_report = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "platt_coef": PLATT_COEF,
        "platt_intercept": PLATT_INTERCEPT,
        "thr_ai_like": THR_AI_LIKE,
        "thr_human_like": THR_HUMAN_LIKE,
        "test_n": len(test_rows),
        "int8_platt_brier": brier_cal,
        "int8_platt_ece": ece_cal,
        "int8_platt_auroc": auroc_cal,
        "int8_three_class_all": three_class_all,
        "int8_three_class_ge50words": three_class_50w,
        "reliability_diagram": rel_cal,
    }

    res_path = Path("research/results/int8_calibration_validation.json")
    res_path.write_text(json.dumps(int8_cal_report, indent=2), encoding="utf-8")

    fixtures = build_parity_fixtures(sess, tokenizer)
    fix_dir = Path("research/fixtures")
    fix_dir.mkdir(parents=True, exist_ok=True)
    fix_path = fix_dir / "browser_parity_fixtures.json"
    fix_path.write_text(json.dumps(fixtures, indent=2, ensure_ascii=False), encoding="utf-8")

    print("INT8 Platt validation:", json.dumps({
        "brier": brier_cal,
        "ece": ece_cal,
        "auroc": auroc_cal,
        "all_fpr": three_class_all["achieved_fpr_all_human"],
        "all_recall": three_class_all["recall_all_ai"],
        "all_coverage": three_class_all["classification_coverage"],
        "ge50_fpr": three_class_50w["achieved_fpr_all_human"],
        "ge50_recall": three_class_50w["recall_all_ai"],
    }, indent=2))
    print(f"Wrote {len(fixtures)} parity fixtures to {fix_path}")


if __name__ == "__main__":
    main()
