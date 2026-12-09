"""Freezes the Phase 12F.1C independent holdout corpus (667 human + 677 AI/derivative).

Never runs LEXSIFT inference on any holdout sample.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
HOLDOUT_DIR = ROOT / "research" / "datasets" / "phase12f_holdout"
HUMAN_JSONL = HOLDOUT_DIR / "independent_human_holdout.jsonl"
AI_JSONL = HOLDOUT_DIR / "independent_ai_holdout.jsonl"
QUAR_JSONL = HOLDOUT_DIR / "quarantine.jsonl"
MANIFEST_JSON = HOLDOUT_DIR / "manifest.json"
PROTOCOL_JSON = ROOT / "research" / "phase12f1" / "validation_protocol.json"
REJECTED_JSONL = ROOT / "research" / "results" / "phase12f1c" / "rejected_samples.jsonl"
LOCAL_GEN_DIR = ROOT / "research" / "local_gen"
OUT_SUMMARY = ROOT / "research" / "results" / "phase12f1c" / "freeze_summary.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _dir_size_gb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 ** 3), 3)


def _bucket(wc: int) -> str:
    if wc < 50:
        return "<50w"
    if wc < 100:
        return "50-99w"
    if wc < 300:
        return "100-299w"
    if wc < 800:
        return "300-799w"
    return "800+w"


def main() -> None:
    human_rows = [json.loads(l) for l in HUMAN_JSONL.read_text("utf-8").splitlines() if l.strip()]
    ai_rows = [json.loads(l) for l in AI_JSONL.read_text("utf-8").splitlines() if l.strip()]
    quar_rows = [json.loads(l) for l in QUAR_JSONL.read_text("utf-8").splitlines() if l.strip()] if QUAR_JSONL.exists() else []
    rej_rows = [json.loads(l) for l in REJECTED_JSONL.read_text("utf-8").splitlines() if l.strip()] if REJECTED_JSONL.exists() else []

    all_rows = human_rows + ai_rows
    by_cat = Counter(r["authorship_category"] for r in all_rows)
    by_style = Counter(r["writing_style"] for r in all_rows)
    by_bucket = Counter(_bucket(int(r["word_count"])) for r in all_rows)
    ai_by_gen = Counter(r["provenance"]["generator"] for r in ai_rows)
    ai_by_style = Counter(r["writing_style"] for r in ai_rows)
    ai_by_bucket = Counter(_bucket(int(r["word_count"])) for r in ai_rows)
    rej_reasons = Counter(r["reason"] for r in rej_rows)

    # Check exact duplicate hashes across human + ai
    all_hashes = [r["text_hash"] for r in all_rows]
    internal_dups = len(all_hashes) - len(set(all_hashes))

    human_sha = _sha256(HUMAN_JSONL)
    ai_sha = _sha256(AI_JSONL)
    quar_sha = _sha256(QUAR_JSONL) if QUAR_JSONL.exists() else ""

    manifest = {
        "manifestVersion": "phase12f-holdout-v1.0.0",
        "frozenAt": datetime.now(timezone.utc).isoformat(),
        "evaluatedDuringPhase12F1C": False,
        "totalHoldoutCount": len(all_rows),
        "eligibleHumanCount": len(human_rows),
        "eligibleHumanSha256": human_sha,
        "eligibleAiAndDerivativeCount": len(ai_rows),
        "eligibleAiAndDerivativeSha256": ai_sha,
        "quarantinedCount": len(quar_rows),
        "quarantineSha256": quar_sha,
        "internalExactDuplicateCount": internal_dups,
        "byCategory": dict(by_cat),
        "byStyle": dict(by_style),
        "byLengthBucket": dict(by_bucket),
        "aiByGenerator": dict(ai_by_gen),
        "aiByStyle": dict(ai_by_style),
        "aiByLengthBucket": dict(ai_by_bucket),
        "rejectedDraftsCount": len(rej_rows),
        "rejectedReasonCounts": dict(rej_reasons),
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_sha = _sha256(MANIFEST_JSON)

    # Update validation_protocol.json
    proto = json.loads(PROTOCOL_JSON.read_text("utf-8"))
    proto["frozenHoldoutManifest"] = {
        "manifestVersion": "phase12f-holdout-v1.0.0",
        "path": "research/datasets/phase12f_holdout/manifest.json",
        "manifestSha256": manifest_sha,
        "eligibleHumanSha256": human_sha,
        "eligibleHumanCount": len(human_rows),
        "eligibleAiAndDerivativeSha256": ai_sha,
        "eligibleAiAndDerivativeCount": len(ai_rows),
        "totalHoldoutCount": len(all_rows),
    }
    PROTOCOL_JSON.write_text(json.dumps(proto, indent=2), encoding="utf-8")

    summary = {
        "manifestSha256": manifest_sha,
        "localGenStorageGb": _dir_size_gb(LOCAL_GEN_DIR),
        "holdoutStorageGb": _dir_size_gb(HOLDOUT_DIR),
        **manifest,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("FROZEN HOLDOUT:", json.dumps({
        "total": len(all_rows),
        "byCategory": dict(by_cat),
        "manifestSha256": manifest_sha,
        "localGenGb": summary["localGenStorageGb"],
        "internalDups": internal_dups,
    }, indent=2))


if __name__ == "__main__":
    main()
