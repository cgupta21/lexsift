"""Phase 13E.1 Dataset Quality, Leakage, Shortcut Audit & Manifest Freeze."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
P13E_DIR = DATASETS_DIR / "phase13e_holdout"
OUT_AUDIT = ROOT / "research" / "results" / "phase13e1" / "dataset_quality_audit.json"
MANIFEST_PATH = P13E_DIR / "manifest.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _shingles(s: str, k: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", s.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _length_bucket(wc: int) -> str:
    if wc < 50:
        return "<50w"
    if wc < 100:
        return "50-99w"
    if wc < 150:
        return "100-149w"
    if wc < 300:
        return "150-299w"
    return "300w+"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def main() -> None:
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)

    human_rows = _load_jsonl(P13E_DIR / "phase13e_human.jsonl")
    raid_ai_rows = _load_jsonl(P13E_DIR / "phase13e_raid_ai.jsonl")
    local_ai_rows = _load_jsonl(P13E_DIR / "phase13e_local_ai.jsonl")
    ai_rows = raid_ai_rows + local_ai_rows
    (P13E_DIR / "phase13e_ai.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ai_rows) + "\n",
        encoding="utf-8",
    )
    assist_rows = _load_jsonl(P13E_DIR / "phase13e_ai_assisted.jsonl")
    mixed_rows = _load_jsonl(P13E_DIR / "phase13e_mixed.jsonl")

    # 1. Prior dataset hashes & lineage keys
    prior_hashes: set[str] = set()
    prior_docs: set[str] = set()
    prior_authors: set[str] = set()
    prior_shingle_index: dict[str, list[str]] = defaultdict(list)

    prior_files = list(DATASETS_DIR.glob("*.jsonl"))
    for sub in ("phase12f_holdout", "phase13b", "phase13c_splits"):
        sd = DATASETS_DIR / sub
        if sd.exists():
            prior_files.extend(sd.glob("*.jsonl"))

    for pf in prior_files:
        for r in _load_jsonl(pf):
            txt = str(r.get("text") or "")
            if txt:
                prior_hashes.add(hashlib.sha256(_norm_text(txt).encode()).hexdigest())
                ws = _shingles(txt, 7)
                if ws:
                    # Index 2 anchor 7-grams per prior doc for fast candidate near-dup check
                    for sh in sorted(ws)[:: max(1, len(ws) // 2)][:2]:
                        prior_shingle_index[sh].append(txt)
            prov = r.get("provenance") or {}
            if prov.get("doc_id"):
                prior_docs.add(str(prov["doc_id"]))
            if prov.get("author_id"):
                prior_authors.add(str(prov["author_id"]))

    all_13e = human_rows + ai_rows + assist_rows + mixed_rows
    exact_prior_collisions = 0
    near_dup_prior = 0
    internal_hashes: set[str] = set()
    internal_dups = 0

    for r in all_13e:
        h = hashlib.sha256(_norm_text(r["text"]).encode()).hexdigest()
        if h in prior_hashes:
            exact_prior_collisions += 1
        if h in internal_hashes:
            internal_dups += 1
        internal_hashes.add(h)

        # Near-duplicate check against prior datasets via 7-gram index
        sh7 = _shingles(r["text"], 7)
        matched_candidates: list[str] = []
        for s in sh7:
            if s in prior_shingle_index:
                matched_candidates.extend(prior_shingle_index[s])
                if len(matched_candidates) >= 5:
                    break
        for cand_txt in matched_candidates[:5]:
            c_sh = _shingles(cand_txt, 5)
            r_sh = _shingles(r["text"], 5)
            if c_sh and r_sh:
                jacc = len(c_sh & r_sh) / len(c_sh | r_sh)
                if jacc >= 0.65:
                    near_dup_prior += 1
                    break

    # 2. Distributions & Shortcut Audit
    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        wcs = [int(r.get("word_count") or len(r["text"].split())) for r in rows]
        styles = Counter(r.get("writing_style", "unknown") for r in rows)
        buckets = Counter(_length_bucket(w) for w in wcs)
        newline_rate = round(sum(1 for r in rows if "\n" in r["text"]) / max(1, len(rows)), 4)
        md_rate = round(
            sum(1 for r in rows if re.search(r"(^#|```|\*\*|\[.+?\]\(.+?\))", r["text"], re.M)) / max(1, len(rows)),
            4,
        )
        return {
            "count": len(rows),
            "meanWords": round(sum(wcs) / max(1, len(wcs)), 1),
            "minWords": min(wcs, default=0),
            "maxWords": max(wcs, default=0),
            "styles": dict(styles),
            "lengthBuckets": dict(buckets),
            "hasNewlineRate": newline_rate,
            "hasMarkdownRate": md_rate,
        }

    gen_counts = Counter((r.get("provenance") or {}).get("generator", "unknown") for r in ai_rows)
    edit_counts = Counter(r.get("edit_level", "unknown") for r in assist_rows)
    human_sources = Counter((r.get("provenance") or {}).get("source", "unknown") for r in human_rows)
    unique_human_authors = len({(r.get("provenance") or {}).get("author_id") for r in human_rows})

    audit = {
        "auditedAt": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "human": len(human_rows),
            "aiTotal": len(ai_rows),
            "aiUnfamiliarRaid": len(raid_ai_rows),
            "aiLocalQwenLlama": len(local_ai_rows),
            "aiAssistedHuman": len(assist_rows),
            "mixedAuthorship": len(mixed_rows),
            "totalHoldout": len(all_13e),
        },
        "leakageAndIsolation": {
            "exactPriorCollisions": exact_prior_collisions,
            "nearDupPriorCount": near_dup_prior,
            "internalExactDuplicates": internal_dups,
            "uniqueHumanAuthors": unique_human_authors,
            "humanAuthorDiversityRatio": round(unique_human_authors / max(1, len(human_rows)), 4),
        },
        "aiGeneratorDistribution": dict(gen_counts),
        "aiAssistedEditLevels": dict(edit_counts),
        "humanSourceCount": len(human_sources),
        "humanDistribution": _stats(human_rows),
        "aiDistribution": _stats(ai_rows),
        "aiAssistedDistribution": _stats(assist_rows),
        "mixedDistribution": _stats(mixed_rows),
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # 3. Freeze manifest.json
    artifacts = {}
    for fname in (
        "phase13e_human.jsonl",
        "phase13e_ai.jsonl",
        "phase13e_ai_assisted.jsonl",
        "phase13e_mixed.jsonl",
    ):
        fpath = P13E_DIR / fname
        artifacts[fname] = {
            "bytes": fpath.stat().st_size,
            "sha256": _sha256_file(fpath),
            "records": len(_load_jsonl(fpath)),
        }

    manifest = {
        "manifestVersion": "phase13e-holdout-v1.0.0",
        "frozenAt": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_UNTOUCHED_FOR_PHASE_13E2",
        "totalRecords": len(all_13e),
        "artifacts": artifacts,
        "auditSummary": audit["leakageAndIsolation"],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"counts": audit["counts"], "leakage": audit["leakageAndIsolation"], "generators": dict(gen_counts)}, indent=2))


if __name__ == "__main__":
    main()
