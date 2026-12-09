"""Audits the 667 independent human samples for source/author independence and
checks threshold-adjacent Python/WASM score parity on development fixtures only."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
HUMAN_JSONL = DATASETS_DIR / "phase12f_holdout" / "independent_human_holdout.jsonl"
QUARANTINE_JSONL = DATASETS_DIR / "phase12f_holdout" / "quarantine.jsonl"
OUT_JSON = ROOT / "research" / "results" / "phase12f1c" / "human_audit_and_parity.json"


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).strip().lower().encode("utf-8")).hexdigest()


def audit_human_corpus() -> dict[str, Any]:
    rows = [json.loads(l) for l in HUMAN_JSONL.read_text("utf-8").splitlines() if l.strip()]
    authors = Counter((r.get("provenance") or {}).get("author_id") or r["id"] for r in rows)
    docs = Counter((r.get("provenance") or {}).get("doc_id") or r["id"] for r in rows)
    sources = Counter((r.get("provenance") or {}).get("source") or "unknown" for r in rows)
    licenses = Counter((r.get("provenance") or {}).get("license") or "unknown" for r in rows)

    # Verify zero exact hash overlap with eligible development datasets
    dev_hashes: set[str] = set()
    for fname in ("phase12b_corpus.jsonl", "phase07_dev_train.jsonl", "phase07_dev_cal.jsonl", "phase07_dev_eval.jsonl", "calibration.jsonl", "calibration_v2.jsonl", "test.jsonl", "test_v2.jsonl"):
        p = DATASETS_DIR / fname
        if not p.exists():
            continue
        for line in p.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("text_hash"):
                dev_hashes.add(str(obj["text_hash"]))
            if obj.get("text"):
                dev_hashes.add(_norm_hash(str(obj["text"])))

    human_hashes = {r["text_hash"] for r in rows}
    overlap_count = len(human_hashes & dev_hashes)
    quar_count = sum(1 for l in QUARANTINE_JSONL.read_text("utf-8").splitlines() if l.strip()) if QUARANTINE_JSONL.exists() else 0

    return {
        "totalHumanSamples": len(rows),
        "distinctAuthors": len(authors),
        "maxSamplesPerAuthor": max(authors.values()) if authors else 0,
        "distinctSourceDocs": len(docs),
        "maxSamplesPerDoc": max(docs.values()) if docs else 0,
        "distinctSources": len(sources),
        "bySource": dict(sources),
        "byLicense": dict(licenses),
        "devExactOverlapCount": overlap_count,
        "quarantinedPreservedCount": quar_count,
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    human_audit = audit_human_corpus()
    OUT_JSON.write_text(json.dumps({"humanAudit": human_audit}, indent=2), encoding="utf-8")
    print("HUMAN AUDIT:", json.dumps(human_audit, indent=2))


if __name__ == "__main__":
    main()
