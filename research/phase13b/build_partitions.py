"""Builds leakage-free 70/15/15 Phase 13B train/cal/dev_eval partitions and freezes manifests."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
P12F_DIR = DATASETS_DIR / "phase12f_holdout"
OUT_DIR = DATASETS_DIR / "phase13b"
AUDIT_JSON = ROOT / "research" / "results" / "phase13b" / "audit_summary.json"


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).strip().lower().encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _bucket(wc: int) -> str:
    if wc < 50:
        return "<50w"
    if wc < 100:
        return "50-99w"
    if wc < 150:
        return "100-149w"
    if wc < 300:
        return "150-299w"
    if wc < 800:
        return "300-799w"
    return "800+w"


def _group_key(rec: dict[str, Any]) -> str:
    prov = rec.get("provenance") or {}
    return str(
        prov.get("lineage_group")
        or prov.get("source_doc_id")
        or prov.get("author_id")
        or prov.get("prompt_family")
        or rec["id"]
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # Load holdout exclusion hashes (Phase 12F + release_holdout.jsonl)
    holdout_hashes: set[str] = set()
    for p in list(P12F_DIR.glob("*.jsonl")) + [DATASETS_DIR / "release_holdout.jsonl"]:
        if not p.exists():
            continue
        for line in p.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("text_hash"):
                holdout_hashes.add(str(obj["text_hash"]))
            if obj.get("text"):
                holdout_hashes.add(_norm_hash(str(obj["text"])))

    # 1. Load eligible legacy records from phase12b_corpus.jsonl
    legacy_rows = [
        json.loads(l)
        for l in (DATASETS_DIR / "phase12b_corpus.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    ]
    new_human = [json.loads(l) for l in (OUT_DIR / "human_new.jsonl").read_text("utf-8").splitlines() if l.strip()]
    new_ai = [json.loads(l) for l in (OUT_DIR / "ai_new.jsonl").read_text("utf-8").splitlines() if l.strip()]

    binary_records: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    dup_skipped = 0
    holdout_excluded = 0

    def _add_record(rec: dict[str, Any], source_tag: str) -> None:
        nonlocal dup_skipped, holdout_excluded
        txt = str(rec["text"])
        h = rec.get("text_hash") or _norm_hash(txt)
        if h in holdout_hashes:
            holdout_excluded += 1
            return
        if h in seen_hashes:
            dup_skipped += 1
            return
        seen_hashes.add(h)
        cat = rec["authorship_category"]
        wc = rec.get("word_count") or len(txt.split())
        norm = {
            "id": rec["id"],
            "text": txt,
            "text_hash": h,
            "label": 0 if cat == "human" else 1 if cat in ("raw_ai", "paraphrased_ai") else None,
            "authorship_category": cat,
            "writing_style": rec.get("writing_style") or "other",
            "word_count": wc,
            "length_bucket": _bucket(int(wc)),
            "corpus_source": source_tag,
            "provenance": rec.get("provenance") or {},
            "passage_boundaries": rec.get("passage_boundaries"),
        }
        if cat in ("human", "raw_ai", "paraphrased_ai"):
            binary_records.append(norm)
        else:
            controls.append(norm)

    for r in legacy_rows:
        _add_record(r, "legacy_phase12b")
    for r in new_human:
        _add_record(r, "phase13b_human_new")
    for r in new_ai:
        _add_record(r, "phase13b_ai_new")

    # Grouped 70% train / 15% cal / 15% dev_eval split
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in binary_records:
        groups[_group_key(r)].append(r)

    group_items = list(groups.items())
    rng = random.Random(20261207)
    rng.shuffle(group_items)

    total_bin = len(binary_records)
    t_target = int(round(0.70 * total_bin))
    c_target = int(round(0.15 * total_bin))

    train_rows, cal_rows, dev_rows = [], [], []
    for _gk, grecs in group_items:
        if len(train_rows) < t_target:
            train_rows.extend(grecs)
        elif len(cal_rows) < c_target:
            cal_rows.extend(grecs)
        else:
            dev_rows.extend(grecs)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        return _sha256_file(path)

    train_sha = _write_jsonl(OUT_DIR / "train.jsonl", train_rows)
    cal_sha = _write_jsonl(OUT_DIR / "cal.jsonl", cal_rows)
    dev_sha = _write_jsonl(OUT_DIR / "dev_eval.jsonl", dev_rows)
    ctrl_sha = _write_jsonl(OUT_DIR / "controls.jsonl", controls)

    # Verify zero group overlap across splits
    g_train = {_group_key(r) for r in train_rows}
    g_cal = {_group_key(r) for r in cal_rows}
    g_dev = {_group_key(r) for r in dev_rows}
    cross_overlap = len((g_train & g_cal) | (g_train & g_dev) | (g_cal & g_dev))

    def _dist(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "byCategory": dict(Counter(r["authorship_category"] for r in rows)),
            "byStyle": dict(Counter(r["writing_style"] for r in rows)),
            "byLengthBucket": dict(Counter(r["length_bucket"] for r in rows)),
            "byGenerator": dict(Counter((r["provenance"] or {}).get("generator", "human") for r in rows if r["label"] == 1)),
        }

    manifest = {
        "manifestVersion": "phase13b-train-v1.0.0",
        "frozenAt": datetime.now(timezone.utc).isoformat(),
        "totalBinaryRecords": total_bin,
        "totalControlRecords": len(controls),
        "holdoutOverlapExcluded": holdout_excluded,
        "exactDuplicatesRemoved": dup_skipped,
        "crossSplitGroupLeakage": cross_overlap,
        "splits": {
            "train": {"sha256": train_sha, **_dist(train_rows)},
            "cal": {"sha256": cal_sha, **_dist(cal_rows)},
            "dev_eval": {"sha256": dev_sha, **_dist(dev_rows)},
            "controls": {"sha256": ctrl_sha, **_dist(controls)},
        },
        "combinedBinary": _dist(binary_records),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    AUDIT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("PHASE 13B PARTITIONS FROZEN:", json.dumps({
        "totalBinary": total_bin,
        "train": len(train_rows),
        "cal": len(cal_rows),
        "dev_eval": len(dev_rows),
        "controls": len(controls),
        "crossLeakage": cross_overlap,
        "holdoutExcluded": holdout_excluded,
    }, indent=2))


if __name__ == "__main__":
    main()
