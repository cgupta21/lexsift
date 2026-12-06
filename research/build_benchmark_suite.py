"""Build a deduplicated, stratified calibration/test benchmark suite from RAID, MAGE, HC3, and JFLEG."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download

SEED = 42
MIN_CHARS = 30
MAX_SCAN_RAID = 100000
MAX_SCAN_MAGE = 15000


def normalize_hash(text: str) -> str:
    norm = " ".join(text.lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(text.split())


def make_record(
    *,
    text: str,
    label: int,
    dataset: str,
    domain: str,
    generator: str,
    attack: str,
    slice_tags: list[str],
) -> dict[str, Any]:
    wc = word_count(text)
    length_bucket = "short" if wc < 150 else "long"
    return {
        "id": normalize_hash(text)[:16],
        "text_hash": normalize_hash(text),
        "text": text,
        "label": label,  # 0 = human, 1 = ai
        "dataset": dataset,
        "domain": domain,
        "generator": generator,
        "attack": attack,
        "word_count": wc,
        "length_bucket": length_bucket,
        "slice_tags": sorted(set(slice_tags + [length_bucket])),
    }


def collect_raid() -> list[dict[str, Any]]:
    ds = load_dataset("liamdugan/raid", split="train", streaming=True).shuffle(
        seed=SEED, buffer_size=20000
    )
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    targets = {
        "raid_human": 360,
        "raid_ai_clean": 360,
        "raid_ai_paraphrase": 160,
        "raid_ai_perturbed": 160,
    }
    unseen_generators = {"gpt4", "mistral", "cohere", "llama-chat", "mpt", "mistral-chat"}
    perturbed_attacks = {"synonym", "perplexity_misspelling", "whitespace", "insert_paragraphs"}

    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > MAX_SCAN_RAID:
            break
        if all(len(buckets[k]) >= v for k, v in targets.items()):
            break

        text = (row.get("generation") or "").strip()
        if len(text) < MIN_CHARS:
            continue

        model = str(row.get("model") or "")
        attack = str(row.get("attack") or "none")
        domain = str(row.get("domain") or "unknown")

        tags: list[str] = []
        if domain in {"abstracts", "news", "wiki"}:
            tags.append("academic_professional")

        if model == "human" and attack == "none":
            bucket = "raid_human"
            label = 0
            tags.append("human")
        elif model != "human" and attack == "none":
            bucket = "raid_ai_clean"
            label = 1
            tags.append("ai_clean")
            if model in unseen_generators:
                tags.append("unseen_generator")
        elif model != "human" and attack == "paraphrase":
            bucket = "raid_ai_paraphrase"
            label = 1
            tags.append("paraphrased")
            if model in unseen_generators:
                tags.append("unseen_generator")
        elif model != "human" and attack in perturbed_attacks:
            bucket = "raid_ai_perturbed"
            label = 1
            tags.append("human_edited_like")
            if model in unseen_generators:
                tags.append("unseen_generator")
        else:
            continue

        if len(buckets[bucket]) < targets[bucket]:
            buckets[bucket].append(
                make_record(
                    text=text,
                    label=label,
                    dataset="raid",
                    domain=domain,
                    generator=model,
                    attack=attack,
                    slice_tags=tags,
                )
            )

    records: list[dict[str, Any]] = []
    for items in buckets.values():
        records.extend(items)
    return records


def collect_mage() -> list[dict[str, Any]]:
    ds = load_dataset("yaful/MAGE", split="test", streaming=True)
    human_records: list[dict[str, Any]] = []
    ai_records: list[dict[str, Any]] = []

    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > MAX_SCAN_MAGE:
            break
        if len(human_records) >= 300 and len(ai_records) >= 300:
            break

        text = (row.get("text") or "").strip()
        if len(text) < MIN_CHARS:
            continue

        # In yaful/MAGE: 1 = human, 0 = machine-generated
        raw_label = int(row.get("label"))
        label = 0 if raw_label == 1 else 1
        src = str(row.get("src") or "unknown")
        domain = src.split("_")[0]

        tags: list[str] = ["human" if label == 0 else "ai_clean"]
        if any(k in src for k in ("sci", "arxiv", "xsum")):
            tags.append("academic_professional")
        if label == 1 and any(g in src for g in ("gpt4", "claude", "llama", "alpaca", "vicuna")):
            tags.append("unseen_generator")

        rec = make_record(
            text=text,
            label=label,
            dataset="mage_test",
            domain=domain,
            generator=src if label == 1 else "human",
            attack="none",
            slice_tags=tags,
        )
        if label == 0 and len(human_records) < 300:
            human_records.append(rec)
        elif label == 1 and len(ai_records) < 300:
            ai_records.append(rec)

    return human_records + ai_records


def collect_hc3() -> list[dict[str, Any]]:
    path = hf_hub_download("Hello-SimpleAI/HC3", "all.jsonl", repo_type="dataset")
    human_records: list[dict[str, Any]] = []
    ai_records: list[dict[str, Any]] = []

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if len(human_records) >= 200 and len(ai_records) >= 200:
                break
            row = json.loads(line)
            source = str(row.get("source") or "hc3")
            tags_base = ["academic_professional"] if source in {"reddit_eli5", "wiki_csai", "medicine", "open_qa"} else []

            for ans in row.get("human_answers") or []:
                text = str(ans).strip()
                if len(text) >= MIN_CHARS and len(human_records) < 200:
                    human_records.append(
                        make_record(
                            text=text,
                            label=0,
                            dataset="hc3",
                            domain=source,
                            generator="human",
                            attack="none",
                            slice_tags=["human", *tags_base],
                        )
                    )
                    break

            for ans in row.get("chatgpt_answers") or []:
                text = str(ans).strip()
                if len(text) >= MIN_CHARS and len(ai_records) < 200:
                    ai_records.append(
                        make_record(
                            text=text,
                            label=1,
                            dataset="hc3",
                            domain=source,
                            generator="chatgpt",
                            attack="none",
                            slice_tags=["ai_clean", *tags_base],
                        )
                    )
                    break

    return human_records + ai_records


def collect_jfleg() -> list[dict[str, Any]]:
    ds = load_dataset("jhu-clsp/jfleg", split="test", streaming=True)
    records: list[dict[str, Any]] = []
    for row in ds:
        if len(records) >= 160:
            break
        text = str(row.get("sentence") or "").strip()
        if len(text) < 20:
            continue
        records.append(
            make_record(
                text=text,
                label=0,
                dataset="jfleg",
                domain="esl_writing",
                generator="human_esl",
                attack="none",
                slice_tags=["human", "non_native_english"],
            )
        )
    return records


def main() -> None:
    rng = random.Random(SEED)
    raw = collect_raid() + collect_mage() + collect_hc3() + collect_jfleg()

    # Global deduplication across all datasets
    seen_hashes: set[str] = set()
    deduped: list[dict[str, Any]] = []
    duplicates_removed = 0
    for rec in raw:
        h = rec["text_hash"]
        if h in seen_hashes:
            duplicates_removed += 1
            continue
        seen_hashes.add(h)
        deduped.append(rec)

    # Stratified 25% calibration / 75% test split by (dataset, label)
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in deduped:
        grouped[(rec["dataset"], rec["label"])].append(rec)

    calibration: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        items = grouped[key]
        rng.shuffle(items)
        split_idx = max(1, int(len(items) * 0.25))
        calibration.extend(items[:split_idx])
        test.extend(items[split_idx:])

    cal_hashes = {r["text_hash"] for r in calibration}
    test_hashes = {r["text_hash"] for r in test}
    overlap = len(cal_hashes & test_hashes)
    assert overlap == 0, f"Calibration/test overlap detected: {overlap}"

    out_ds = Path("research/datasets")
    out_ds.mkdir(parents=True, exist_ok=True)
    with open(out_ds / "calibration.jsonl", "w", encoding="utf-8") as fh:
        for rec in calibration:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out_ds / "test.jsonl", "w", encoding="utf-8") as fh:
        for rec in test:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    slice_counts = Counter()
    for rec in test:
        for tag in rec["slice_tags"]:
            slice_counts[tag] += 1

    audit = {
        "seed": SEED,
        "raw_collected": len(raw),
        "duplicates_removed": duplicates_removed,
        "total_deduplicated": len(deduped),
        "calibration_count": len(calibration),
        "test_count": len(test),
        "calibration_test_overlap": overlap,
        "by_dataset_test": dict(Counter(r["dataset"] for r in test)),
        "by_label_test": dict(Counter(r["label"] for r in test)),
        "by_slice_test": dict(slice_counts),
    }

    out_res = Path("research/results")
    out_res.mkdir(parents=True, exist_ok=True)
    with open(out_res / "dataset_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
