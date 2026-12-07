"""Reconcile Phase 12E 304-record paired set vs 328-record full set without re-running inference."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from research.phase12a.metrics import compute_binary_metrics, compute_passage_metrics, wilson_ci

ROOT = Path(__file__).resolve().parent.parent.parent
P12D_CKPT = ROOT / "research" / "results" / "phase12d" / "checkpoints"
P12E_CKPT = ROOT / "research" / "results" / "phase12e" / "checkpoints"
OUT_PATH = ROOT / "research" / "results" / "phase12f1" / "reconciled_12e.json"


def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _latency_stats(rows: list[dict], key: str) -> dict[str, float]:
    vals = sorted(float(r.get(key) or 0.0) for r in rows)
    n = len(vals)
    return {
        "n": n,
        "meanMs": round(sum(vals) / n, 2) if n else 0.0,
        "p50Ms": round(vals[n // 2], 2) if n else 0.0,
        "p95Ms": round(vals[min(n - 1, int(n * 0.95))], 2) if n else 0.0,
    }


def main() -> None:
    fixed = _load(P12D_CKPT / "prod_510_lex013__sel.jsonl")
    adap = _load(P12D_CKPT / "prod_adap256_lex013__sel.jsonl")
    hybrid_all = _load(P12E_CKPT / "hybrid_510_adap256_lex013__sel.jsonl")

    fixed_map = {r["id"]: r for r in fixed}
    adap_map = {r["id"]: r for r in adap}
    hybrid_map = {r["id"]: r for r in hybrid_all}

    extra_ids = sorted(set(hybrid_map) - set(fixed_map))
    extra_rows = [hybrid_map[i] for i in extra_ids]
    extra_cats = Counter(r["authorship_category"] for r in extra_rows)

    paired_ids = [r["id"] for r in fixed]
    hybrid_paired = [hybrid_map[i] for i in paired_ids]

    # Compare every binary verdict difference between fixed510 and hybrid on paired n=304
    verdict_diffs = []
    for i in paired_ids:
        rf = fixed_map[i]
        rh = hybrid_map[i]
        if rf["classification"] != rh["classification"]:
            verdict_diffs.append(
                {
                    "id": i,
                    "category": rf["authorship_category"],
                    "wordCount": rf["wordCount"],
                    "fixedClass": rf["classification"],
                    "fixedProb": rf["calibratedAiProb"],
                    "fixedHet": rf.get("heterogeneous"),
                    "hybridClass": rh["classification"],
                    "hybridProb": rh["calibratedAiProb"],
                    "hybridHet": rh.get("heterogeneous"),
                }
            )

    summary = {
        "counts": {
            "pairedTotal": len(fixed),
            "fullTotal": len(hybrid_all),
            "extraRecordCount": len(extra_ids),
            "extraCategories": dict(extra_cats),
            "extraIds": extra_ids,
        },
        "pairedMetrics304": {
            "fixed510": compute_binary_metrics(fixed),
            "adap256": compute_binary_metrics(adap),
            "hybrid": compute_binary_metrics(hybrid_paired),
            "fixedPassage": compute_passage_metrics(fixed),
            "adapPassage": compute_passage_metrics(adap),
            "hybridPassage": compute_passage_metrics(hybrid_paired),
            "latency": {
                "fixed510": _latency_stats(fixed, "processingTimeMs"),
                "adap256": _latency_stats(adap, "processingTimeMs"),
                "hybrid": _latency_stats(hybrid_paired, "totalMs"),
            },
        },
        "fullMetrics328": {
            "hybrid": compute_binary_metrics(hybrid_all),
            "hybridPassage": compute_passage_metrics(hybrid_all),
            "latency": _latency_stats(hybrid_all, "totalMs"),
        },
        "verdictDiffCount": len(verdict_diffs),
        "verdictDiffs": verdict_diffs,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("RECONCILED:", json.dumps({
        "paired": len(fixed),
        "full": len(hybrid_all),
        "extra": dict(extra_cats),
        "verdictDiffCount": len(verdict_diffs),
        "latencyPaired": summary["pairedMetrics304"]["latency"],
    }, indent=2))
    for d in verdict_diffs:
        print("  DIFF:", d)


if __name__ == "__main__":
    main()
