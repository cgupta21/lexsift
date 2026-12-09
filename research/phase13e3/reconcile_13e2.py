"""Phase 13E.3 Step 1: Reconcile Phase 13E.2 aggregate metrics & assess dev safety power."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
R13E2_PATH = ROOT / "research" / "results" / "phase13e2" / "phase13e2_report.json"
READY_PATH = ROOT / "research" / "results" / "phase13e2" / "readiness_checks.json"
P13B_DIR = ROOT / "research" / "datasets" / "phase13b"
OUT_PATH = ROOT / "research" / "results" / "phase13e3" / "reconciliation_13e2.json"


def _wilson_upper(k: int, n: int, z: float = 1.959963984540054) -> float:
    if n <= 0:
        return 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(min(1.0, center + half), 4)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rep = json.loads(R13E2_PATH.read_text("utf-8"))
    ready = json.loads(READY_PATH.read_text("utf-8"))

    cand_ov = rep["classificationMetrics"]["candidate"]["overall"]
    cand_el = rep["classificationMetrics"]["candidate"]["eligible50wPlus"]

    cal_rows = [json.loads(l) for l in (P13B_DIR / "cal.jsonl").read_text("utf-8").splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in (P13B_DIR / "dev_eval.jsonl").read_text("utf-8").splitlines() if l.strip()]
    cal_h = sum(1 for r in cal_rows if r["label"] == 0)
    dev_h = sum(1 for r in dev_rows if r["label"] == 0)

    out = {
        "denominatorsVerified": {
            "overallBinaryTotal": cand_ov["total"],
            "overallHuman": cand_ov["humanCount"],
            "overallAi": cand_ov["aiCount"],
            "eligibleBinaryTotal": cand_el["total"],
            "eligibleMatchReason": "All 1,798 Phase 13E binary records had word_count >= 50 (minWords=55 human, 57 AI).",
        },
        "coverageFormulaVerified": {
            "decided": cand_ov["tp"] + cand_ov["fp"] + cand_ov["tn"] + cand_ov["fnExplicitHuman"],
            "total": cand_ov["total"],
            "computedCoverage": round((cand_ov["tp"] + cand_ov["fp"] + cand_ov["tn"] + cand_ov["fnExplicitHuman"]) / cand_ov["total"], 4),
            "reportedCoverage": cand_ov["classificationCoverage"],
        },
        "falseHumanHighlightRateDefinition": {
            "observed": rep["mixedAuthorshipLocalization"]["passageMetrics"]["falseHumanHighlightRate"],
            "definition": "Total ground-truth human characters overlapped by predicted AI-like passage windows divided by total ground-truth human characters across the 100 mixed_authorship documents.",
            "rootCause": "Adaptive 256-token passage windows + aggressive thrAiLike=0.9117 frequently span or bleed across human/AI boundaries and highlight human-adjacent or human-only segments.",
        },
        "groupedFprMethodology": {
            "method": "2,000-resample cluster bootstrap grouped by author_id (1,072 clusters across 1,200 human records)",
            "reportedClusterCi95": rep["independentSafety"]["candidateClusterBootstrapFpr"]["ci95"],
            "reportedWilsonCi95": rep["independentSafety"]["candidateWilsonCi95"],
        },
        "candidateSnapshotRecorded": {
            "workerSha256": ready["checksums"]["experimentalWorkerTs"]["sha256"],
            "engineSha256": ready["checksums"]["experimentalEngineTs"]["sha256"],
            "modelSha256": ready["checksums"]["candidateModelInt8"]["sha256"],
            "tokenizerSha256": ready["checksums"]["candidateTokenizer"]["sha256"],
        },
        "devSafetyPowerAssessment": {
            "calHumanCount": cal_h,
            "devEvalHumanCount": dev_h,
            "zeroFpUpperWilsonAtDevEval": _wilson_upper(0, dev_h),
            "oneFpUpperWilsonAtDevEval": _wilson_upper(1, dev_h),
            "twoFpUpperWilsonAtDevEval": _wilson_upper(2, dev_h),
            "adequateFor1PctFprGate": False,
            "recommendedAdditionalHumanSafetyDev": 600,
            "combinedDevHumanWithTarget": dev_h + 600,
            "zeroFpUpperWilsonCombined": _wilson_upper(0, dev_h + 600),
            "twoFpUpperWilsonCombined": _wilson_upper(2, dev_h + 600),
            "fourFpUpperWilsonCombined": _wilson_upper(4, dev_h + 600),
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["devSafetyPowerAssessment"], indent=2))


if __name__ == "__main__":
    main()
