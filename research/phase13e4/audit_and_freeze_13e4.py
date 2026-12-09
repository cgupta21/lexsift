"""Phase 13E.4 Dataset Quality, Leakage, Prompt/Source Isolation Audit & Manifest Freeze."""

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
P13E4_DIR = DATASETS_DIR / "phase13e4_holdout"
OUT_AUDIT = ROOT / "research" / "results" / "phase13e4" / "dataset_quality_audit.json"
MANIFEST_PATH = P13E4_DIR / "manifest.json"
PROTOCOL_PATH = ROOT / "research" / "phase13e4" / "validation_protocol_13e4.json"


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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def main() -> None:
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    human_rows = _load_jsonl(P13E4_DIR / "phase13e4_human.jsonl")
    raid_ai_rows = _load_jsonl(P13E4_DIR / "phase13e4_raid_ai.jsonl")
    local_ai_rows = _load_jsonl(P13E4_DIR / "phase13e4_local_ai.jsonl")
    ai_rows = raid_ai_rows + local_ai_rows
    (P13E4_DIR / "phase13e4_ai.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ai_rows) + "\n", encoding="utf-8"
    )
    assist_rows = _load_jsonl(P13E4_DIR / "phase13e4_ai_assisted.jsonl")
    mixed_rows = _load_jsonl(P13E4_DIR / "phase13e4_mixed.jsonl")

    prior_hashes: set[str] = set()
    prior_docs: set[str] = set()
    prior_prompts: set[str] = set()
    prior_shingle_index: dict[str, list[str]] = defaultdict(list)

    prior_files = list(DATASETS_DIR.glob("*.jsonl"))
    for sub in ("phase12f_holdout", "phase13b", "phase13c_splits", "phase13e_holdout", "phase13e3_safety_dev"):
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
                    for sh in sorted(ws)[:: max(1, len(ws) // 2)][:2]:
                        prior_shingle_index[sh].append(txt)
            prov = r.get("provenance") or {}
            for k in ("doc_id", "source_doc_id", "human_source_doc_id", "ai_source_doc_id"):
                if prov.get(k):
                    prior_docs.add(str(prov[k]))
            if prov.get("prompt"):
                prior_prompts.add(hashlib.sha256(_norm_text(str(prov["prompt"])).encode()).hexdigest())

    all_13e4 = human_rows + ai_rows + assist_rows + mixed_rows
    exact_collisions = near_dups = internal_dups = doc_collisions = prompt_collisions = 0
    seen_internal: set[str] = set()

    for r in all_13e4:
        h = hashlib.sha256(_norm_text(r["text"]).encode()).hexdigest()
        if h in prior_hashes:
            exact_collisions += 1
        if h in seen_internal:
            internal_dups += 1
        seen_internal.add(h)
        prov = r.get("provenance") or {}
        for k in ("doc_id", "source_doc_id", "human_source_doc_id", "ai_source_doc_id"):
            if prov.get(k) and str(prov[k]) in prior_docs:
                doc_collisions += 1
        if prov.get("prompt"):
            ph = hashlib.sha256(_norm_text(str(prov["prompt"])).encode()).hexdigest()
            if ph in prior_prompts:
                prompt_collisions += 1
        sh7 = _shingles(r["text"], 7)
        matched = []
        for s in sh7:
            if s in prior_shingle_index:
                matched.extend(prior_shingle_index[s])
                if len(matched) >= 5:
                    break
        for c_txt in matched[:5]:
            c_sh, r_sh = _shingles(c_txt, 5), _shingles(r["text"], 5)
            if c_sh and r_sh and (len(c_sh & r_sh) / len(c_sh | r_sh)) >= 0.65:
                near_dups += 1
                break

    unique_h_authors = len({(r.get("provenance") or {}).get("author_id") for r in human_rows})
    audit = {
        "auditedAt": datetime.now(timezone.utc).isoformat(),
        "phase13e3ExclusionDocumentation": {
            "initialCollected": {"human": 650, "ai": 240},
            "finalSafetyDev": {"human": 600, "ai": 200},
            "excludedFromMainBinary": {"human": 50, "ai": 40},
            "reason": "Deterministic slice index reservation: 40 human and 40 AI records were routed exclusively to construct 40 safety_dev_mixed controls (10 human unused). Zero detector-score filtering.",
        },
        "counts": {
            "human": len(human_rows),
            "scriptedDialogues": sum(1 for r in human_rows if r.get("safety_subgroup") == "scripted_dialogue"),
            "aiTotal": len(ai_rows),
            "aiUnfamiliarRaid": len(raid_ai_rows),
            "aiLocalQwenLlama": len(local_ai_rows),
            "aiAssistedHuman": len(assist_rows),
            "mixedAuthorship": len(mixed_rows),
            "totalHoldout": len(all_13e4),
        },
        "leakageAndIsolation": {
            "priorFilesChecked": len(prior_files),
            "exactPriorCollisions": exact_collisions,
            "nearDupPriorCount": near_dups,
            "docIdCollisions": doc_collisions,
            "promptCollisions": prompt_collisions,
            "internalExactDuplicates": internal_dups,
            "uniqueHumanAuthors": unique_h_authors,
            "humanAuthorDiversityRatio": round(unique_h_authors / max(1, len(human_rows)), 4),
        },
        "aiGeneratorDistribution": dict(Counter((r.get("provenance") or {}).get("generator", "unknown") for r in ai_rows)),
        "aiAssistedEditLevels": dict(Counter(r.get("edit_level", "unknown") for r in assist_rows)),
        "humanStyles": dict(Counter(r.get("writing_style", "unknown") for r in human_rows)),
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    artifacts = {}
    for fname in ("phase13e4_human.jsonl", "phase13e4_ai.jsonl", "phase13e4_ai_assisted.jsonl", "phase13e4_mixed.jsonl"):
        fp = P13E4_DIR / fname
        artifacts[fname] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp), "records": len(_load_jsonl(fp))}

    manifest = {
        "manifestVersion": "phase13e4-holdout-v1.0.0",
        "frozenAt": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_UNTOUCHED_FOR_PHASE_13E4",
        "totalRecords": len(all_13e4),
        "artifacts": artifacts,
        "auditSummary": audit["leakageAndIsolation"],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    protocol = {
        "protocolVersion": "phase13e4-preregistered-v1",
        "frozenAt": datetime.now(timezone.utc).isoformat(),
        "experimentalCandidate": {
            "id": "T2_seed2_ONNX_INT8_safety_recovered",
            "modelSha256": "89d65df4c6707ebead24da3f92e994af25b77fcdf3ad2153a192d7d261d0bb6c",
            "tokenizerSha256": "ebea7a057f31d0c4e23695148f865d22538337d0209d3abf1b21a0336879bf927308",
            "documentCalibration": {"method": "platt", "plattCoef": 0.558691, "plattIntercept": -0.941237, "thrHumanLike": 0.5000, "thrAiLike": 0.9700, "minRecommendedWords": 50},
            "passageCalibration": {"method": "platt", "plattCoef": 0.558691, "plattIntercept": -0.941237, "thrHumanLike": 0.5000, "thrAiLike": 0.9500, "minRecommendedWords": 50},
        },
        "acceptanceCriteria": {
            "eligibleAiRecallMin": 0.80,
            "eligibleHumanRecognitionMin": 0.90,
            "eligibleClassificationCoverageMin": 0.85,
            "humanFprUpper95WilsonCiMax": 0.01,
            "passageF1Min": 0.80,
            "boundaryIouMin": 0.60,
            "sourceReconstructionCorruptionMax": 0,
            "browserTechnicalFailuresMax": 0,
        },
        "holdoutManifestSha256": _sha256_file(MANIFEST_PATH),
    }
    PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps({"counts": audit["counts"], "leakage": audit["leakageAndIsolation"]}, indent=2))


if __name__ == "__main__":
    main()
