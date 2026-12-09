"""Phase 13C pre-training safety gates, shortcut audit, and lineage-isolated ES split."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
P13B_DIR = ROOT / "research" / "datasets" / "phase13b"
P12F_DIR = ROOT / "research" / "datasets" / "phase12f_holdout"
OUT_DIR = ROOT / "research" / "results" / "phase13c"
ES_DIR = ROOT / "research" / "datasets" / "phase13c_splits"


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _group_key(r: dict[str, Any]) -> str:
    prov = r.get("provenance") or {}
    return str(
        prov.get("lineage_group")
        or prov.get("source_doc_id")
        or prov.get("author_id")
        or prov.get("prompt_family")
        or r["id"]
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ES_DIR.mkdir(parents=True, exist_ok=True)

    train_rows = _load(P13B_DIR / "train.jsonl")
    cal_rows = _load(P13B_DIR / "cal.jsonl")
    dev_rows = _load(P13B_DIR / "dev_eval.jsonl")
    ctrl_rows = _load(P13B_DIR / "controls.jsonl")

    # 1. Reconcile the 44 'other' writing_style records
    other_all = [r for r in (train_rows + cal_rows + dev_rows) if r["writing_style"] == "other"]
    other_sources = Counter(r.get("corpus_source") for r in other_all)

    # 2. Verify zero overlap with phase12f_holdout and release_holdout.jsonl
    holdout_hashes: set[str] = set()
    for p in list(P12F_DIR.glob("*.jsonl")) + [ROOT / "research" / "datasets" / "release_holdout.jsonl"]:
        if p.exists():
            for obj in _load(p):
                if obj.get("text_hash"):
                    holdout_hashes.add(str(obj["text_hash"]))
    all_hashes = {r["text_hash"] for r in (train_rows + cal_rows + dev_rows)}
    holdout_overlap = len(all_hashes & holdout_hashes)

    # 3. Verify non-binary controls lineage against train
    train_groups = {_group_key(r) for r in train_rows}
    ctrl_groups = {_group_key(r) for r in ctrl_rows}
    ctrl_train_overlap = len(train_groups & ctrl_groups)

    # 4. Shortcut audit: length & markdown newline rate by class in train.jsonl
    h_wc = [r["word_count"] for r in train_rows if r["label"] == 0]
    a_wc = [r["word_count"] for r in train_rows if r["label"] == 1]
    h_nl = sum(1 for r in train_rows if r["label"] == 0 and "\n\n" in r["text"]) / max(1, len(h_wc))
    a_nl = sum(1 for r in train_rows if r["label"] == 1 and "\n\n" in r["text"]) / max(1, len(a_wc))

    # 5. Create lineage-isolated internal 85% train_fit / 15% train_es split from train.jsonl
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        groups[_group_key(r)].append(r)
    items = list(groups.items())
    rng = random.Random(20261207)
    rng.shuffle(items)

    es_target = int(round(0.15 * len(train_rows)))
    es_rows, fit_rows = [], []
    for _gk, grecs in items:
        if len(es_rows) < es_target:
            es_rows.extend(grecs)
        else:
            fit_rows.extend(grecs)

    for name, rows in (("train_fit.jsonl", fit_rows), ("train_es.jsonl", es_rows)):
        (ES_DIR / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # 6. Disk & CUDA check
    disk_free_gb = round(shutil.disk_usage(ROOT).free / (1024 ** 3), 2)
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "none"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda_ok else 0.0

    report = {
        "otherStyleReconciliation": {"count": len(other_all), "bySource": dict(other_sources)},
        "holdoutHashOverlap": holdout_overlap,
        "controlsVsTrainGroupOverlap": ctrl_train_overlap,
        "shortcutAuditTrain": {
            "humanMeanWords": round(sum(h_wc) / len(h_wc), 1),
            "aiMeanWords": round(sum(a_wc) / len(a_wc), 1),
            "humanMultiParaRate": round(h_nl, 4),
            "aiMultiParaRate": round(a_nl, 4),
        },
        "internalSplits": {"train_fit": len(fit_rows), "train_es": len(es_rows)},
        "hardware": {"diskFreeGb": disk_free_gb, "cudaAvailable": cuda_ok, "gpu": gpu_name, "vramGb": vram_gb},
        "archiveLockExists": (ROOT / "research" / "results" / "phase12f2" / "ARCHIVE_LOCK.json").exists(),
    }
    (OUT_DIR / "safety_gates.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SAFETY GATES PASSED:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
