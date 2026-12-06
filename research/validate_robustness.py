"""Phase 03B dataset integrity, group-aware splitting, MAGE diagnosis, and robustness evaluation."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, roc_auc_score

from detector_engine import MODEL_ID, MODEL_REVISION, DetectorValidationError, RobertaDetectionEngine

SEED = 42


def norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def shingle_5gram(text: str) -> set[str]:
    words = text.lower().split()
    if len(words) < 5:
        return {" ".join(words)}
    return {" ".join(words[i : i + 5]) for i in range(min(len(words) - 4, 40))}


def collect_grouped_samples() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # 1. RAID (shuffled to cover domains, models, and attacks)
    raid_ds = load_dataset("liamdugan/raid", split="train", streaming=True).shuffle(
        seed=SEED, buffer_size=20000
    )
    raid_counts: Counter[str] = Counter()
    for i, row in enumerate(raid_ds):
        if i >= 60000 or (raid_counts["human"] >= 360 and raid_counts["ai"] >= 360 and raid_counts["perturbed"] >= 120):
            break
        text = str(row.get("generation") or "").strip()
        if len(text) < 30:
            continue
        model = str(row.get("model") or "")
        attack = str(row.get("attack") or "none")
        domain = str(row.get("domain") or "unknown")
        group_key = f"raid:{row.get('source_id') or row.get('adv_source_id') or row.get('id')}"

        if model == "human" and attack == "none" and raid_counts["human"] < 360:
            raid_counts["human"] += 1
            records.append(
                {
                    "text": text,
                    "text_hash": norm_hash(text),
                    "group_key": group_key,
                    "label": 0,
                    "dataset": "raid",
                    "domain": domain,
                    "generator": "human",
                    "slice_tag": "human",
                }
            )
        elif model != "human" and attack == "none" and raid_counts["ai"] < 360:
            raid_counts["ai"] += 1
            records.append(
                {
                    "text": text,
                    "text_hash": norm_hash(text),
                    "group_key": group_key,
                    "label": 1,
                    "dataset": "raid",
                    "domain": domain,
                    "generator": model,
                    "slice_tag": "ai_clean",
                }
            )
        elif model != "human" and attack in {"synonym", "perplexity_misspelling", "whitespace", "insert_paragraphs"} and raid_counts["perturbed"] < 120:
            raid_counts["perturbed"] += 1
            records.append(
                {
                    "text": text,
                    "text_hash": norm_hash(text),
                    "group_key": group_key,
                    "label": 1,
                    "dataset": "raid",
                    "domain": domain,
                    "generator": model,
                    "slice_tag": "machine_perturbed_ai",
                }
            )

    # 2. RAID Paraphrase Test
    para_ds = load_dataset("gregH/raid_paraphrase_test", split="train", streaming=True).shuffle(
        seed=SEED, buffer_size=5000
    )
    para_count = 0
    for row in para_ds:
        if para_count >= 200:
            break
        text = str(row.get("generation") or "").strip()
        model = str(row.get("model") or "")
        if len(text) < 30 or model == "human":
            continue
        para_count += 1
        records.append(
            {
                "text": text,
                "text_hash": norm_hash(text),
                "group_key": f"raid:{row.get('source_id') or row.get('adv_source_id') or row.get('id')}",
                "label": 1,
                "dataset": "raid_paraphrase",
                "domain": str(row.get("domain") or "unknown"),
                "generator": model,
                "slice_tag": "paraphrased_ai",
            }
        )

    # 3. MAGE (shuffled test split across all domains)
    mage_ds = load_dataset("yaful/MAGE", split="test", streaming=True).shuffle(
        seed=SEED, buffer_size=15000
    )
    mage_h, mage_a = 0, 0
    for row in mage_ds:
        if mage_h >= 250 and mage_a >= 250:
            break
        text = str(row.get("text") or "").strip()
        if len(text) < 30:
            continue
        raw_label = int(row.get("label"))
        label = 0 if raw_label == 1 else 1  # 1=human in MAGE
        src = str(row.get("src") or "unknown")
        domain = src.split("_")[0]
        if label == 0 and mage_h < 250:
            mage_h += 1
        elif label == 1 and mage_a < 250:
            mage_a += 1
        else:
            continue
        records.append(
            {
                "text": text,
                "text_hash": norm_hash(text),
                "group_key": f"mage:{norm_hash(text)[:16]}",
                "label": label,
                "dataset": "mage_test",
                "domain": domain,
                "generator": src,
                "slice_tag": "mage_human" if label == 0 else "mage_ai",
            }
        )

    # 4. HC3 (grouped by question so human & ChatGPT answers never split across cal/test)
    hc3_path = hf_hub_download("Hello-SimpleAI/HC3", "all.jsonl", repo_type="dataset")
    hc3_q = 0
    with open(hc3_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if hc3_q >= 180:
                break
            row = json.loads(line)
            q_hash = norm_hash(str(row.get("question") or ""))[:16]
            source = str(row.get("source") or "hc3")
            h_list = row.get("human_answers") or []
            a_list = row.get("chatgpt_answers") or []
            if not h_list or not a_list:
                continue
            ht = str(h_list[0]).strip()
            at = str(a_list[0]).strip()
            if len(ht) < 30 or len(at) < 30:
                continue
            hc3_q += 1
            records.append(
                {
                    "text": ht,
                    "text_hash": norm_hash(ht),
                    "group_key": f"hc3:{q_hash}",
                    "label": 0,
                    "dataset": "hc3",
                    "domain": source,
                    "generator": "human",
                    "slice_tag": "human",
                }
            )
            records.append(
                {
                    "text": at,
                    "text_hash": norm_hash(at),
                    "group_key": f"hc3:{q_hash}",
                    "label": 1,
                    "dataset": "hc3",
                    "domain": source,
                    "generator": "chatgpt",
                    "slice_tag": "ai_clean",
                }
            )

    # 5. JFLEG (Non-native English ESL human)
    jfleg_ds = load_dataset("jhu-clsp/jfleg", split="test", streaming=True)
    jfleg_n = 0
    for row in jfleg_ds:
        if jfleg_n >= 160:
            break
        text = str(row.get("sentence") or "").strip()
        if len(text) < 20:
            continue
        jfleg_n += 1
        records.append(
            {
                "text": text,
                "text_hash": norm_hash(text),
                "group_key": f"jfleg:{norm_hash(text)[:16]}",
                "label": 0,
                "dataset": "jfleg",
                "domain": "esl_writing",
                "generator": "human_esl",
                "slice_tag": "non_native_english",
            }
        )

    # 6. ONE-Lab/MixSet (genuinely human-edited / mixed AI text)
    mix_ds = load_dataset("ONE-Lab/MixSet", split="train", streaming=True).shuffle(
        seed=SEED, buffer_size=2000
    )
    mix_n = 0
    for row in mix_ds:
        if mix_n >= 160:
            break
        revised = str(row.get("revised") or "").strip()
        if len(revised) < 30:
            continue
        cat = str(row.get("mixset_category") or "")
        # In MixSet, binary == 'MGT' indicates machine-generated / human-revised AI text
        if str(row.get("binary") or "").upper() != "MGT":
            continue
        mix_n += 1
        records.append(
            {
                "text": revised,
                "text_hash": norm_hash(revised),
                "group_key": f"mixset:{row.get('id') or mix_n}",
                "label": 1,
                "dataset": "mixset",
                "domain": str(row.get("category") or "mixed"),
                "generator": f"{row.get('model')}:{cat}",
                "slice_tag": "human_edited_ai",
            }
        )

    return records


def group_split(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    # Exact dedup
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    exact_dups = 0
    for r in records:
        if r["text_hash"] in seen:
            exact_dups += 1
            continue
        seen.add(r["text_hash"])
        unique.append(r)

    # Group globally by group_key so related variants (e.g. raid + raid_paraphrase) never split
    global_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in unique:
        global_groups[r["group_key"]].append(r)

    # Stratify global group_keys by their primary dataset
    by_dataset_gkeys: dict[str, list[str]] = defaultdict(list)
    for gkey, items in global_groups.items():
        primary_ds = sorted({it["dataset"] for it in items})[0]
        by_dataset_gkeys[primary_ds].append(gkey)

    rng = random.Random(SEED)
    cal, test, holdout = [], [], []
    for ds_name in sorted(by_dataset_gkeys.keys()):
        gkeys = by_dataset_gkeys[ds_name]
        rng.shuffle(gkeys)
        n = len(gkeys)
        n_cal = max(1, int(0.20 * n))
        n_test = max(1, int(0.60 * n))
        for k in gkeys[:n_cal]:
            cal.extend(global_groups[k])
        for k in gkeys[n_cal : n_cal + n_test]:
            test.extend(global_groups[k])
        for k in gkeys[n_cal + n_test :]:
            holdout.extend(global_groups[k])

    cal_g = {r["group_key"] for r in cal}
    test_g = {r["group_key"] for r in test}
    hold_g = {r["group_key"] for r in holdout}

    # Check near-duplicate 5-gram Jaccard >= 0.85 between cal and test
    cal_shingles = [(r["text_hash"], shingle_5gram(r["text"])) for r in cal]
    near_dups = 0
    for tr in test[:300]:
        ts = shingle_5gram(tr["text"])
        if len(ts) < 5:
            continue
        for _, cs in cal_shingles:
            if len(cs) < 5:
                continue
            inter = len(ts & cs)
            if inter / (len(ts) + len(cs) - inter) >= 0.85:
                near_dups += 1
                break

    audit = {
        "raw_collected": len(records),
        "exact_duplicates_removed": exact_dups,
        "unique_total": len(unique),
        "calibration_n": len(cal),
        "test_n": len(test),
        "release_holdout_n": len(holdout),
        "group_overlap_cal_test": len(cal_g & test_g),
        "group_overlap_cal_holdout": len(cal_g & hold_g),
        "group_overlap_test_holdout": len(test_g & hold_g),
        "near_dup_5gram_cal_test_checked300": near_dups,
    }
    return cal, test, holdout, audit


def main() -> None:
    raw = collect_grouped_samples()
    cal, test, holdout, audit = group_split(raw)

    ds_dir = Path("research/datasets")
    ds_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [
        ("calibration_v2.jsonl", cal),
        ("test_v2.jsonl", test),
        ("release_holdout.jsonl", holdout),
    ]:
        with open(ds_dir / fname, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    engine = RobertaDetectionEngine(model_id=MODEL_ID, revision=MODEL_REVISION, apply_cleaning=True)

    # Evaluate test_v2 only (keep release_holdout untouched!)
    preds = []
    skipped_test_invalid = 0
    for r in test:
        try:
            p = engine.predict(r["text"])
        except DetectorValidationError:
            skipped_test_invalid += 1
            continue
        preds.append(
            {
                **r,
                "prob_ai": p.prob_ai,
                "logit_human": p.raw_logits[0],
                "logit_ai": p.raw_logits[1],
                "total_tokens": p.total_tokens,
                "truncated": p.truncated,
                "word_count": p.word_count,
            }
        )

    # Save test_v2 predictions for calibrate_detector.py
    with open(ds_dir / "test_v2_predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Also compute calibration_v2 predictions for calibrate_detector.py
    cal_preds = []
    skipped_cal_invalid = 0
    for r in cal:
        try:
            p = engine.predict(r["text"])
        except DetectorValidationError:
            skipped_cal_invalid += 1
            continue
        cal_preds.append(
            {
                **r,
                "prob_ai": p.prob_ai,
                "logit_human": p.raw_logits[0],
                "logit_ai": p.raw_logits[1],
                "total_tokens": p.total_tokens,
                "truncated": p.truncated,
                "word_count": p.word_count,
            }
        )
    audit["skipped_empty_after_cleaning_cal"] = skipped_cal_invalid
    audit["skipped_empty_after_cleaning_test"] = skipped_test_invalid
    with open(ds_dir / "calibration_v2_predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in cal_preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    # 1. MAGE domain breakdown
    mage_rows = [p for p in preds if p["dataset"] == "mage_test"]
    mage_by_domain: dict[str, Any] = {}
    for dom in sorted({r["domain"] for r in mage_rows}):
        sub = [r for r in mage_rows if r["domain"] == dom]
        y = np.array([r["label"] for r in sub])
        pr = np.array([r["prob_ai"] for r in sub])
        yp = (pr >= 0.5).astype(int)
        h_mask = y == 0
        a_mask = y == 1
        mage_by_domain[dom] = {
            "n": len(sub),
            "n_human": int(np.sum(h_mask)),
            "n_ai": int(np.sum(a_mask)),
            "acc": round(float(accuracy_score(y, yp)), 4),
            "fpr": round(float(np.mean(yp[h_mask] == 1)), 4) if np.any(h_mask) else None,
            "fnr": round(float(np.mean(yp[a_mask] == 0)), 4) if np.any(a_mask) else None,
            "auroc": round(float(roc_auc_score(y, pr)), 4) if len(np.unique(y)) == 2 else None,
        }

    # 2. Short-text reliability by word count bucket
    buckets = [
        ("<25", 0, 25),
        ("25-49", 25, 50),
        ("50-99", 50, 100),
        ("100-149", 100, 150),
        ("150-299", 150, 300),
        (">=300", 300, 10**9),
    ]
    length_buckets: dict[str, Any] = {}
    for name, lo, hi in buckets:
        sub = [p for p in preds if lo <= p["word_count"] < hi]
        if not sub:
            continue
        y = np.array([r["label"] for r in sub])
        pr = np.array([r["prob_ai"] for r in sub])
        yp = (pr >= 0.5).astype(int)
        h_mask = y == 0
        a_mask = y == 1
        length_buckets[name] = {
            "n": len(sub),
            "n_human": int(np.sum(h_mask)),
            "n_ai": int(np.sum(a_mask)),
            "acc": round(float(accuracy_score(y, yp)), 4),
            "fpr": round(float(np.mean(yp[h_mask] == 1)), 4) if np.any(h_mask) else None,
            "fnr": round(float(np.mean(yp[a_mask] == 0)), 4) if np.any(a_mask) else None,
            "auroc": round(float(roc_auc_score(y, pr)), 4) if len(np.unique(y)) == 2 else None,
        }

    # 3. Special robustness slices
    slices: dict[str, Any] = {}
    for tag in ["paraphrased_ai", "human_edited_ai", "machine_perturbed_ai", "non_native_english"]:
        sub = [p for p in preds if p["slice_tag"] == tag]
        if not sub:
            continue
        pr = np.array([r["prob_ai"] for r in sub])
        yp = (pr >= 0.5).astype(int)
        if sub[0]["label"] == 1:
            slices[tag] = {"n": len(sub), "recall_at_0.5": round(float(np.mean(yp == 1)), 4), "mean_prob_ai": round(float(np.mean(pr)), 4)}
        else:
            slices[tag] = {"n": len(sub), "fpr_at_0.5": round(float(np.mean(yp == 1)), 4), "mean_prob_ai": round(float(np.mean(pr)), 4)}

    trunc_rate = round(float(np.mean([p["truncated"] for p in preds])), 4)

    out = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "dataset_audit": audit,
        "truncation_rate_test_v2": trunc_rate,
        "mage_by_domain": mage_by_domain,
        "length_buckets": length_buckets,
        "robustness_slices": slices,
    }
    out_path = Path("research/results/robustness_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
