"""Phase 13A diagnostics using ONLY legacy dev/cal/sel data (never Phase 12F or release holdout)."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from research.phase12a.metrics import wilson_ci

ROOT = Path(__file__).resolve().parent.parent.parent
P12F2_DIR = ROOT / "research" / "results" / "phase12f2"
P12D_DIR = ROOT / "research" / "results" / "phase12d"
DATASETS_DIR = ROOT / "research" / "datasets"
OUT_JSON = ROOT / "research" / "results" / "phase13a" / "diagnostics.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def archive_phase12f2() -> dict[str, Any]:
    targets = [
        ROOT / "research" / "datasets" / "phase12f_holdout" / "manifest.json",
        ROOT / "research" / "datasets" / "phase12f_holdout" / "independent_human_holdout.jsonl",
        ROOT / "research" / "datasets" / "phase12f_holdout" / "independent_ai_holdout.jsonl",
        P12F2_DIR / "phase12f2_report.json",
        P12F2_DIR / "checkpoints" / "paired_wasm_eval.jsonl",
        ROOT / "research" / "phase12f1" / "validation_protocol.json",
    ]
    lock = {
        "status": "ARCHIVED_EVALUATED_HOLDOUT",
        "doNotReuseForTrainingOrCalibration": True,
        "productionBaseline": "v1.0.0-beta.5 (7d63cfcc6bb2826b0b70d48ca24abe86bb8fa6cc)",
        "experimentalHybridCandidate": "12bca26ee58b54ee78bcce0e0ee1db59ccfe7a03",
        "artifacts": {str(p.relative_to(ROOT)): _sha256(p) for p in targets if p.exists()},
    }
    (P12F2_DIR / "ARCHIVE_LOCK.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def min_n_for_wilson_upper(k_fp: int, max_upper: float = 0.01) -> int:
    for n in range(max(1, k_fp), 5000):
        _, hi = wilson_ci(k_fp, n)
        if hi <= max_upper:
            return n
    return 5000


def analyze_legacy_dev_margins() -> dict[str, Any]:
    corpus = {
        r["id"]: r
        for r in (json.loads(l) for l in (DATASETS_DIR / "phase12b_corpus.jsonl").read_text("utf-8").splitlines() if l.strip())
    }
    sel_rows = [
        json.loads(l)
        for l in (P12D_DIR / "checkpoints" / "prod_510_lex013__sel.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    ]
    by_style_h: dict[str, list[float]] = defaultdict(list)
    by_style_a: dict[str, list[float]] = defaultdict(list)
    by_len_h: dict[str, list[float]] = defaultdict(list)
    by_len_a: dict[str, list[float]] = defaultdict(list)

    for r in sel_rows:
        m = r.get("margin")
        if m is None:
            continue
        cat = r["authorship_category"]
        st = r["writing_style"]
        bk = r["length_bucket"]
        if cat == "human":
            by_style_h[st].append(float(m))
            by_len_h[bk].append(float(m))
        elif cat in ("raw_ai", "paraphrased_ai"):
            by_style_a[st].append(float(m))
            by_len_a[bk].append(float(m))

    def _stats(d: dict[str, list[float]]) -> dict[str, Any]:
        out = {}
        for k, vals in sorted(d.items()):
            s = sorted(vals)
            n = len(s)
            out[k] = {
                "n": n,
                "meanMargin": round(sum(s) / n, 3),
                "medianMargin": round(s[n // 2], 3),
                "p10": round(s[max(0, int(0.1 * n))], 3),
                "p90": round(s[min(n - 1, int(0.9 * n))], 3),
            }
        return out

    # Legacy training inventory
    p07_train = [
        json.loads(l)
        for l in (DATASETS_DIR / "phase07_dev_train.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    ]
    p12b_dev = [r for r in corpus.values() if r["split"] == "development"]

    return {
        "devSelMarginStats": {
            "humanByStyle": _stats(by_style_h),
            "aiByStyle": _stats(by_style_a),
            "humanByLength": _stats(by_len_h),
            "aiByLength": _stats(by_len_a),
        },
        "legacyInventory": {
            "phase07DevTrainCount": len(p07_train),
            "phase07DevTrainLabels": dict(Counter(r["label"] for r in p07_train)),
            "phase12bDevCount": len(p12b_dev),
            "phase12bDevCategories": dict(Counter(r["authorship_category"] for r in p12b_dev)),
            "phase12bDevStyles": dict(Counter(r["writing_style"] for r in p12b_dev)),
        },
        "prospectiveSampleSizeForFpr1Pct": {
            f"{k}_fp": {
                "minHumanN": min_n_for_wilson_upper(k, 0.01),
                "observedFprAtMinN": round(k / min_n_for_wilson_upper(k, 0.01), 4),
            }
            for k in (0, 1, 2, 3, 4, 5)
        },
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    lock = archive_phase12f2()
    diag = analyze_legacy_dev_margins()
    OUT_JSON.write_text(json.dumps({"archiveLock": lock, "diagnostics": diag}, indent=2), encoding="utf-8")
    print("PHASE 13A DIAGNOSTICS SAVED.")
    print("SAMPLE SIZES FOR <=1% FPR CI:", json.dumps(diag["prospectiveSampleSizeForFpr1Pct"], indent=2))
    print("LEGACY INVENTORY:", json.dumps(diag["legacyInventory"], indent=2))


if __name__ == "__main__":
    main()
