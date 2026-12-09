"""Phase 13E.6B Dataset Audit, Protocol Domain Verification & Manifest Freeze."""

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
P13E6B_DIR = DATASETS_DIR / "phase13e6b_holdout"
OUT_AUDIT = ROOT / "research" / "results" / "phase13e6b" / "dataset_quality_audit.json"
MANIFEST_PATH = P13E6B_DIR / "manifest.json"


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
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)} if len(words) >= k else ({" ".join(words)} if words else set())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()] if path.exists() else []


def main() -> None:
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    human_rows = _load_jsonl(P13E6B_DIR / "phase13e6b_human.jsonl")
    raid_ai_rows = _load_jsonl(P13E6B_DIR / "phase13e6b_raid_ai.jsonl")
    local_ai_rows = _load_jsonl(P13E6B_DIR / "phase13e6b_local_ai.jsonl")
    ai_rows = raid_ai_rows + local_ai_rows
    (P13E6B_DIR / "phase13e6b_ai.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ai_rows) + "\n", encoding="utf-8")
    assist_rows = _load_jsonl(P13E6B_DIR / "phase13e6b_ai_assisted.jsonl")
    stress_rows = _load_jsonl(P13E6B_DIR / "phase13e6b_dialogue_stress.jsonl")

    prior_hashes: set[str] = set()
    prior_docs: set[str] = set()
    prior_prompts: set[str] = set()
    prior_shingle_index: dict[str, list[str]] = defaultdict(list)

    prior_files = list(DATASETS_DIR.glob("*.jsonl"))
    for sub in ("phase12f_holdout", "phase13b", "phase13c_splits", "phase13e_holdout", "phase13e3_safety_dev", "phase13e4_holdout", "phase13e5_dialogue_dev"):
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

    all_main = human_rows + ai_rows + assist_rows
    exact_collisions = near_dups = internal_dups = doc_collisions = prompt_collisions = 0
    seen_internal: set[str] = set()

    for r in all_main:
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
    dlg_h = sum(1 for r in human_rows if r.get("safety_subgroup") == "scripted_dialogue")
    style_cnt = Counter(r.get("writing_style", "unknown") for r in human_rows)
    audit = {
        "auditedAt": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "human": len(human_rows),
            "humanScriptedDialogue": dlg_h,
            "humanNaturalConversational": style_cnt.get("conversational", 0) - dlg_h,
            "humanAcademic": style_cnt.get("academic", 0),
            "humanProfessional": style_cnt.get("professional", 0),
            "humanPersonal": style_cnt.get("personal", 0),
            "humanCreativeAndTechnical": style_cnt.get("creative", 0) + style_cnt.get("technical", 0),
            "aiTotal": len(ai_rows),
            "aiScriptedDialogue": sum(1 for r in ai_rows if r.get("safety_subgroup") == "scripted_dialogue"),
            "aiUnfamiliarRaid": len(raid_ai_rows),
            "aiLocalQwenLlama": len(local_ai_rows),
            "aiAssistedHuman": len(assist_rows),
            "dialogueStressControls": len(stress_rows),
            "totalRecords": len(all_main) + len(stress_rows),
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
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    artifacts = {}
    for fname in ("phase13e6b_human.jsonl", "phase13e6b_ai.jsonl", "phase13e6b_ai_assisted.jsonl", "phase13e6b_dialogue_stress.jsonl"):
        fp = P13E6B_DIR / fname
        artifacts[fname] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp), "records": len(_load_jsonl(fp))}

    manifest = {
        "manifestVersion": "phase13e6b-holdout-v1.0.0",
        "frozenAt": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_UNTOUCHED_FOR_PHASE_13E6B",
        "totalRecords": len(all_main) + len(stress_rows),
        "artifacts": artifacts,
        "auditSummary": audit["leakageAndIsolation"],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"counts": audit["counts"], "leakage": audit["leakageAndIsolation"]}, indent=2))


if __name__ == "__main__":
    main()
