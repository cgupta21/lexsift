"""Build the versioned Phase 12B benchmark corpus from verified legacy datasets and controlled derivatives."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from research.phase12a.schema import (
    SCHEMA_VERSION,
    BenchmarkRecord,
    compute_text_hash,
    jaccard_5gram,
    ngrams_5,
    summarize_dataset_inventory,
    validate_record,
    validate_split_isolation,
)

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
SEED = 2026

LEGACY_FILES = [
    "phase07_dev_train.jsonl",
    "phase07_dev_cal.jsonl",
    "phase07_dev_eval.jsonl",
    "calibration.jsonl",
    "calibration_v2.jsonl",
    "test.jsonl",
    "test_v2.jsonl",
]

DOMAIN_TO_STYLE = {
    "abstracts": "academic",
    "pubmed": "technical",
    "reddit_eli5": "conversational",
    "eli5": "conversational",
    "dialogsum": "conversational",
    "tldr": "informal",
    "esl_writing": "personal",
    "email_content": "personal",
    "blog": "informal",
    "books": "creative",
    "imdb": "opinion",
    "cmv": "opinion",
    "xsum": "professional",
    "cnn": "professional",
    "news": "professional",
}

DATASET_LICENSES = {
    "raid": "MIT (liamdugan/raid)",
    "raid_paraphrase": "MIT (gregH/raid_paraphrase_test)",
    "mage_test": "Apache-2.0 (yaful/MAGE)",
    "hc3": "CC-BY-SA-4.0 (Hello-SimpleAI/HC3)",
    "jfleg": "CC-BY-SA-4.0 (jhu-clsp/jfleg)",
    "mixset": "MIT (ONE-Lab/MixSet)",
}


def _map_category(row: dict[str, Any]) -> str:
    label = int(row.get("label", 0))
    ds = str(row.get("dataset", ""))
    slice_tag = str(row.get("slice_tag") or row.get("attack") or "")
    if label == 0:
        return "human"
    if ds == "raid_paraphrase" or slice_tag == "paraphrased_ai":
        return "paraphrased_ai"
    if ds == "mixset" or slice_tag == "human_edited_ai":
        return "ai_assisted_human"
    return "raw_ai"


def _map_style(domain: str) -> str:
    return DOMAIN_TO_STYLE.get(domain.lower(), "other")


def main() -> None:
    exposure_map: dict[str, list[str]] = defaultdict(list)
    unique_by_hash: dict[str, dict[str, Any]] = {}
    quarantine: list[dict[str, Any]] = []
    total_raw_rows = 0

    for fname in LEGACY_FILES:
        fpath = DATASETS_DIR / fname
        for line in fpath.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            total_raw_rows += 1
            r = json.loads(s)
            text = str(r.get("text") or "")
            if not text.strip():
                quarantine.append({"file": fname, "reason": "empty_text", "row": r})
                continue
            h = str(r.get("text_hash") or compute_text_hash(text))
            exposure_map[h].append(fname)
            if h not in unique_by_hash:
                r["text_hash"] = h
                unique_by_hash[h] = r

    # Deterministic group-preserving split with near-duplicate connected-component merging
    raw_items = list(unique_by_hash.values())
    parent = list(range(len(raw_items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_gk: dict[str, int] = {}
    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)
    grams_list: list[set[tuple[str, ...]]] = []
    for idx, r in enumerate(raw_items):
        gk = str(r.get("group_key") or r["text_hash"][:16])
        if gk in by_gk:
            union(by_gk[gk], idx)
        else:
            by_gk[gk] = idx
        g = ngrams_5(r["text"])
        grams_list.append(g)
        for ng in g:
            inverted[ng].append(idx)

    seen_pairs: set[tuple[int, int]] = set()
    for postings in inverted.values():
        if 1 < len(postings) <= 50:
            for ai in range(len(postings)):
                for bi in range(ai + 1, len(postings)):
                    ia, ib = postings[ai], postings[bi]
                    pair = (ia, ib) if ia < ib else (ib, ia)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    if jaccard_5gram(grams_list[ia], grams_list[ib]) >= 0.70:
                        union(ia, ib)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(raw_items):
        comp_id = f"c{find(idx)}"
        groups[comp_id].append(r)

    rng = random.Random(SEED)
    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)

    split_for_group: dict[str, str] = {}
    for gk in group_keys:
        items = groups[gk]
        exposed_train_or_cal = any(
            any(f.startswith(("phase07_dev_train", "calibration", "phase07_dev_cal")) for f in exposure_map[it["text_hash"]])
            for it in items
        )
        if exposed_train_or_cal:
            split_for_group[gk] = "development"
        else:
            split_for_group[gk] = "validation" if rng.random() < 0.40 else "development"

    raw_records: list[dict[str, Any]] = []
    for gk, items in groups.items():
        split = split_for_group[gk]
        for idx, it in enumerate(items):
            h = it["text_hash"]
            ds = str(it.get("dataset") or "unknown")
            dom = str(it.get("domain") or "unknown")
            cat = _map_category(it)
            gen = str(it.get("generator") or ("human" if cat == "human" else "unknown"))
            raw_records.append(
                {
                    "id": f"leg_{h[:12]}_{idx}",
                    "text": it["text"],
                    "text_hash": h,
                    "authorship_category": cat,
                    "writing_style": _map_style(dom),
                    "split": split,
                    "is_exploratory": False,
                    "provenance": {
                        "source": f"legacy:{ds}:{dom}",
                        "license": DATASET_LICENSES.get(ds, "unverified"),
                        "author_id": f"grp_{gk}" if cat == "human" else None,
                        "source_doc_id": f"doc_{gk}",
                        "prompt_family": f"pf_{gk}" if cat != "human" else None,
                        "paraphrase_lineage": f"para_{gk}" if cat == "paraphrased_ai" else None,
                        "generator": None if cat == "human" else gen,
                        "revision": "legacy-reused",
                        "prior_exposure": ",".join(sorted(set(exposure_map[h]))),
                    },
                    "passage_boundaries": [],
                }
            )

    # Construct 200 controlled mixed_authorship records (120 development, 80 validation)
    # strictly from same-split human + raw_ai pairs so no source/prompt crosses splits.
    mixed_targets = {"development": 120, "validation": 80}
    for sp, target_n in mixed_targets.items():
        sp_humans = [r for r in raw_records if r["split"] == sp and r["authorship_category"] == "human" and len(r["text"].split()) >= 60]
        sp_ais = [r for r in raw_records if r["split"] == sp and r["authorship_category"] == "raw_ai" and len(r["text"].split()) >= 60]
        count = min(target_n, len(sp_humans), len(sp_ais))
        for i in range(count):
            h_rec = sp_humans[i]
            a_rec = sp_ais[i]
            h_txt = h_rec["text"].strip()
            a_txt = a_rec["text"].strip()
            if i % 2 == 0:
                combined = f"{h_txt}\n\n{a_txt}"
                b_h = {"start_char": 0, "end_char": len(h_txt), "authorship_label": "human"}
                b_a = {"start_char": len(h_txt) + 2, "end_char": len(combined), "authorship_label": "ai"}
                boundaries = [b_h, b_a]
            else:
                combined = f"{a_txt}\n\n{h_txt}"
                b_a = {"start_char": 0, "end_char": len(a_txt), "authorship_label": "ai"}
                b_h = {"start_char": len(a_txt) + 2, "end_char": len(combined), "authorship_label": "human"}
                boundaries = [b_a, b_h]

            raw_records.append(
                {
                    "id": f"mix_{sp[:3]}_{i:03d}",
                    "text": combined,
                    "authorship_category": "mixed_authorship",
                    "writing_style": h_rec["writing_style"],
                    "split": sp,
                    "is_exploratory": False,
                    "provenance": {
                        "source": f"controlled_mix:{h_rec['id']}+{a_rec['id']}",
                        "license": f"{h_rec['provenance']['license']} + {a_rec['provenance']['license']}",
                        "author_id": h_rec["provenance"]["author_id"],
                        "source_doc_id": h_rec["provenance"]["source_doc_id"],
                        "prompt_family": a_rec["provenance"]["prompt_family"],
                        "paraphrase_lineage": None,
                        "generator": a_rec["provenance"]["generator"],
                        "revision": "controlled-paragraph-splice-v1",
                        "prior_exposure": f"{h_rec['provenance']['prior_exposure']}|{a_rec['provenance']['prior_exposure']}",
                    },
                    "passage_boundaries": boundaries,
                }
            )

    validated: list[BenchmarkRecord] = []
    for r in raw_records:
        validated.append(validate_record(r))

    # Check exact, group-level, and 5-gram near-duplicate isolation across splits
    isolation_errors = validate_split_isolation(validated, near_dup_threshold=0.70)
    assert not isolation_errors, f"Split isolation failed: {isolation_errors}"

    corpus_path = DATASETS_DIR / "phase12b_corpus.jsonl"
    corpus_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_records) + "\n",
        encoding="utf-8",
    )
    quarantine_path = DATASETS_DIR / "phase12b_quarantine.jsonl"
    quarantine_path.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in quarantine) + ("\n" if quarantine else ""),
        encoding="utf-8",
    )

    corpus_sha = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
    inventory = summarize_dataset_inventory(validated)
    manifest = {
        "datasetVersion": "phase12b-v1.0.0",
        "schemaVersion": SCHEMA_VERSION,
        "corpusFile": str(corpus_path.relative_to(ROOT)),
        "corpusSha256": corpus_sha,
        "legacyRawRows": total_raw_rows,
        "legacyUniqueHashes": len(unique_by_hash),
        "legacyExactDuplicatesRemoved": total_raw_rows - len(unique_by_hash),
        "quarantinedCount": len(quarantine),
        "splitIsolationErrors": isolation_errors,
        "inventory": inventory,
        "shortagesVsTargets": {
            "final_holdout_independent_human": {"actual": 0, "target": 400, "reason": "All 2,680 legacy records have prior Phase 07/calibration/test exposure; new independent holdout requires external collection."},
            "paraphrased_ai": inventory["byCategory"]["paraphrased_ai"],
            "ai_assisted_human": inventory["byCategory"]["ai_assisted_human"],
        },
        "styleDistribution": dict(Counter(r.writing_style for r in validated)),
    }
    manifest_path = DATASETS_DIR / "phase12b_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
