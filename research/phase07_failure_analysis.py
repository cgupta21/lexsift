import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DATASETS_DIR = ROOT / "datasets"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def summarize_group(rows: list[dict[str, Any]], thr_ai: float = 0.9769, thr_h: float = 0.2907) -> dict[str, Any]:
    n = len(rows)
    humans = [r for r in rows if r["label"] == 0]
    ais = [r for r in rows if r["label"] == 1]

    fp = sum(1 for r in humans if r["prob"] >= thr_ai)
    hn = sum(1 for r in humans if r["prob"] <= thr_h)
    tp = sum(1 for r in ais if r["prob"] >= thr_ai)
    fn_h = sum(1 for r in ais if r["prob"] <= thr_h)
    uncertain = sum(1 for r in rows if thr_h < r["prob"] < thr_ai)
    covered = n - uncertain

    return {
        "n": n,
        "humans_n": len(humans),
        "ais_n": len(ais),
        "fpr": round(fp / len(humans), 4) if humans else None,
        "fpr_ci95": wilson_ci(fp, len(humans)) if humans else None,
        "human_specificity": round(hn / len(humans), 4) if humans else None,
        "ai_recall": round(tp / len(ais), 4) if ais else None,
        "ai_recall_ci95": wilson_ci(tp, len(ais)) if ais else None,
        "ai_fn_as_human": round(fn_h / len(ais), 4) if ais else None,
        "coverage": round(covered / n, 4) if n else None,
        "uncertain_rate": round(uncertain / n, 4) if n else None,
    }


def main() -> None:
    cal_preds = load_jsonl(DATASETS_DIR / "calibration_v2_predictions.jsonl")
    test_preds = load_jsonl(DATASETS_DIR / "test_v2_predictions.jsonl")
    rob = json.loads((RESULTS_DIR / "robustness_results.json").read_text(encoding="utf-8"))
    cal_res = json.loads((RESULTS_DIR / "calibration_results.json").read_text(encoding="utf-8"))
    agg_res = json.loads((RESULTS_DIR / "phase06_aggregation_eval.json").read_text(encoding="utf-8"))

    # Normalize probability key
    for r in cal_preds + test_preds:
        if "calibrated_prob" in r:
            r["prob"] = float(r["calibrated_prob"])
        elif "prob_ai" in r:
            r["prob"] = float(r["prob_ai"])
        else:
            lh, la = r["logits"]
            z = 0.5552 * (la - lh) - 0.8457
            r["prob"] = 1.0 / (1.0 + math.exp(-z))
        r["word_count"] = len(r["text"].split())

    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_len: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_gen: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in test_preds:
        by_slice[r.get("slice_tag", "unknown")].append(r)
        by_domain[f"{r.get('dataset', '?')}:{r.get('domain', '?')}"].append(r)
        by_gen[r.get("generator", "unknown")].append(r)
        wc = r["word_count"]
        if wc < 100:
            by_len["short_<100w"].append(r)
        elif wc < 300:
            by_len["medium_100_299w"].append(r)
        else:
            by_len["long_>=300w"].append(r)

    report = {
        "overall_cal_v2": summarize_group(cal_preds),
        "overall_test_v2": summarize_group(test_preds),
        "by_slice_tag": {k: summarize_group(v) for k, v in sorted(by_slice.items())},
        "by_domain": {k: summarize_group(v) for k, v in sorted(by_domain.items())},
        "by_length_bucket": {k: summarize_group(v) for k, v in sorted(by_len.items())},
        "by_generator": {k: summarize_group(v) for k, v in sorted(by_gen.items())},
        "robustness_summary": rob,
        "calibration_summary": cal_res,
        "phase06_long_doc_summary": agg_res["test"],
    }

    out = RESULTS_DIR / "phase07_failure_analysis.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("OVERALL_TEST_V2:", json.dumps(report["overall_test_v2"]))
    print("BY_SLICE:", json.dumps(report["by_slice_tag"]))
    print("BY_LEN:", json.dumps(report["by_length_bucket"]))
    print("BY_GEN:", json.dumps(report["by_generator"]))


if __name__ == "__main__":
    main()
