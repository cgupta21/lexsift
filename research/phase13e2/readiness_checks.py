"""Phase 13E.2 Mandatory Readiness Checks before consuming the 1,998-record holdout."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
P13E_DIR = DATASETS_DIR / "phase13e_holdout"
EXPORT_DIR = ROOT / "research" / "onnx_exports" / "phase13d_t2_seed2"
PROTOCOL_PATH = ROOT / "research" / "phase13e1" / "validation_protocol_13e.json"
OUT_PATH = ROOT / "research" / "results" / "phase13e2" / "readiness_checks.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _extract_lineage_keys(r: dict[str, Any]) -> set[str]:
    prov = r.get("provenance") or {}
    keys: set[str] = set()
    for field in (
        "doc_id",
        "source_doc_id",
        "author_id",
        "prompt_family",
        "lineage_group",
        "paraphrase_lineage",
        "human_source_doc_id",
        "human_author_id",
        "ai_source_doc_id",
    ):
        val = prov.get(field)
        if val:
            keys.add(f"{field}:{val}")
    return keys


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL_PATH.read_text("utf-8"))
    manifest = json.loads((P13E_DIR / "manifest.json").read_text("utf-8"))
    cal_int8 = json.loads((EXPORT_DIR / "calibration_int8.json").read_text("utf-8"))

    # 1. Verify model, tokenizer, calibration, worker, and dataset checksums
    model_path = EXPORT_DIR / "model_int8.onnx"
    tok_path = EXPORT_DIR / "tokenizer.json"
    worker_path = ROOT / "src" / "experimental" / "hybridExperimentalWorker.ts"
    engine_path = ROOT / "src" / "experimental" / "hybridExperimentalEngine.ts"
    prod_model_path = ROOT / "research" / "hf_dist_bundle" / "model_int8.onnx"

    model_sha = _sha256_file(model_path)
    tok_sha = _sha256_file(tok_path)
    assert model_sha == protocol["experimentalCandidate"]["model"]["sha256"], "Model SHA mismatch"
    assert tok_sha == protocol["experimentalCandidate"]["tokenizer"]["sha256"], "Tokenizer SHA mismatch"
    assert cal_int8 == protocol["experimentalCandidate"]["calibration"], "Calibration mismatch"

    manifest_checks = {}
    for fname, meta in manifest["artifacts"].items():
        actual_sha = _sha256_file(P13E_DIR / fname)
        assert actual_sha == meta["sha256"], f"Holdout {fname} SHA mismatch"
        manifest_checks[fname] = {"records": meta["records"], "bytes": meta["bytes"], "sha256": actual_sha, "verified": True}

    # 2. Lineage isolation across ALL prior datasets (train, cal, dev_eval, controls, phase12f, release_holdout, legacy)
    prior_hashes: set[str] = set()
    prior_keys: set[str] = set()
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
            prior_keys |= _extract_lineage_keys(r)

    holdout_files = ["phase13e_human.jsonl", "phase13e_ai.jsonl", "phase13e_ai_assisted.jsonl", "phase13e_mixed.jsonl"]
    text_hash_collisions = 0
    lineage_key_collisions = 0
    total_holdout = 0
    for hf in holdout_files:
        for r in _load_jsonl(P13E_DIR / hf):
            total_holdout += 1
            h = hashlib.sha256(_norm_text(r["text"]).encode()).hexdigest()
            if h in prior_hashes:
                text_hash_collisions += 1
            if _extract_lineage_keys(r) & prior_keys:
                lineage_key_collisions += 1

    # 3. Confirm no prior Phase 13E.2 inference results exist
    eval_ckpt_dir = ROOT / "research" / "results" / "phase13e2" / "checkpoints"
    prior_inference_exists = eval_ckpt_dir.exists() and any(eval_ckpt_dir.glob("*.jsonl"))

    report = {
        "protocolFrozen": protocol.get("protocolVersion"),
        "manifestStatus": manifest.get("status"),
        "totalHoldoutRecords": total_holdout,
        "checksums": {
            "candidateModelInt8": {"sha256": model_sha, "bytes": model_path.stat().st_size},
            "candidateTokenizer": {"sha256": tok_sha, "bytes": tok_path.stat().st_size},
            "productionModelInt8": {"sha256": _sha256_file(prod_model_path), "bytes": prod_model_path.stat().st_size},
            "experimentalWorkerTs": {"sha256": _sha256_file(worker_path)},
            "experimentalEngineTs": {"sha256": _sha256_file(engine_path)},
            "validationProtocol13e": {"sha256": _sha256_file(PROTOCOL_PATH)},
            "holdoutManifest": {"sha256": _sha256_file(P13E_DIR / "manifest.json")},
        },
        "calibrationVerified": cal_int8,
        "manifestArtifactsVerified": manifest_checks,
        "lineageIsolation": {
            "priorFilesChecked": len(prior_files),
            "textHashCollisions": text_hash_collisions,
            "secondaryLineageKeyCollisions": lineage_key_collisions,
            "isolated": (text_hash_collisions == 0 and lineage_key_collisions == 0),
        },
        "noPreviousInferenceOnHoldout": not prior_inference_exists,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "totalHoldoutRecords": total_holdout,
        "isolated": report["lineageIsolation"]["isolated"],
        "textHashCollisions": text_hash_collisions,
        "secondaryLineageKeyCollisions": lineage_key_collisions,
        "noPreviousInferenceOnHoldout": report["noPreviousInferenceOnHoldout"],
        "modelSha256": model_sha,
    }, indent=2))


if __name__ == "__main__":
    main()
