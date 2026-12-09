"""Lineage-isolated calibration and candidate-selection partitions for Phase 12D."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from research.phase12a.schema import BenchmarkRecord, validate_record

ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS_PATH = ROOT / "research" / "datasets" / "phase12b_corpus.jsonl"
SEED = 2026


def build_phase12d_splits(
    max_cal_binary: int = 240,
    max_sel_binary: int = 320,
    max_sel_mixed: int = 80,
) -> dict[str, Any]:
    """Builds lineage-isolated cal_split and sel_split from non-holdout records."""
    all_recs: list[BenchmarkRecord] = []
    for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rec = validate_record(json.loads(s))
            if rec.split != "final_holdout":
                all_recs.append(rec)

    # Separate records exposed in phase07_dev_train (never used for candidate selection!)
    # Use phase12b 'validation' + non-train-exposed 'development' records for cal/sel,
    # keeping source_doc_id / prompt_family groups strictly isolated between cal and sel.
    eligible_groups: dict[str, list[BenchmarkRecord]] = defaultdict(list)
    train_exposed_count = 0
    for r in all_recs:
        pe = r.prior_exposure or ""
        if "phase07_dev_train" in pe:
            train_exposed_count += 1
            continue
        gk = r.source_doc_id or r.prompt_family or r.paraphrase_lineage or r.id
        eligible_groups[gk].append(r)

    rng = random.Random(SEED)
    gkeys = sorted(eligible_groups.keys())
    rng.shuffle(gkeys)

    cal_pool: list[BenchmarkRecord] = []
    sel_pool: list[BenchmarkRecord] = []
    for gk in gkeys:
        items = eligible_groups[gk]
        # Keep phase12b 'validation' records in sel_pool and others split 50/50 by group
        if any(it.split == "validation" for it in items):
            sel_pool.extend(items)
        elif rng.random() < 0.55:
            cal_pool.extend(items)
        else:
            sel_pool.extend(items)

    def _stratify_binary(pool: list[BenchmarkRecord], limit: int) -> list[BenchmarkRecord]:
        by_b: dict[tuple[str, str], list[BenchmarkRecord]] = defaultdict(list)
        for r in pool:
            if r.authorship_category in {"human", "raw_ai", "paraphrased_ai"}:
                by_b[(r.authorship_category, r.length_bucket)].append(r)
        per_b = max(4, limit // max(1, len(by_b)))
        out: list[BenchmarkRecord] = []
        for k in sorted(by_b):
            arr = by_b[k][:]
            rng.shuffle(arr)
            out.extend(arr[:per_b])
        return out[:limit]

    cal_split = _stratify_binary(cal_pool, max_cal_binary)
    sel_binary = _stratify_binary(sel_pool, max_sel_binary)
    sel_mixed = [r for r in sel_pool if r.authorship_category == "mixed_authorship"][:max_sel_mixed]
    sel_assisted = [r for r in sel_pool if r.authorship_category == "ai_assisted_human"][:40]
    sel_split = sel_binary + sel_mixed + sel_assisted

    return {
        "trainExposedExcluded": train_exposed_count,
        "calPoolTotal": len(cal_pool),
        "selPoolTotal": len(sel_pool),
        "calSplit": cal_split,
        "selSplit": sel_split,
    }
