"""Summarize Phase 12B validation report breakdowns and style x length effects."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

rep = json.loads(
    Path("research/results/phase12b_validation/benchmark_report.json").read_text(encoding="utf-8")
)

print("NON_BINARY:", json.dumps(rep["nonBinaryCategories"], indent=2))
print("PASSAGE_METRICS:", json.dumps(rep["passageMetrics"], indent=2))

print("\nBY_WRITING_STYLE:")
for k, v in rep["groupedBreakdowns"]["byWritingStyle"].items():
    b = v["binary"]
    print(
        f"  {k}: total={v['totalRecords']}, bin={b.get('count', 0)}, "
        f"recall={b.get('aiRecall')}, fpr={b.get('explicitFpr')}, "
        f"cov={b.get('classificationCoverage')}, auroc={b.get('auroc')}"
    )

print("\nBY_LENGTH_BUCKET:")
for k, v in rep["groupedBreakdowns"]["byLengthBucket"].items():
    b = v["binary"]
    print(
        f"  {k}: total={v['totalRecords']}, bin={b.get('count', 0)}, "
        f"recall={b.get('aiRecall')}, fpr={b.get('explicitFpr')}, "
        f"cov={b.get('classificationCoverage')}, auroc={b.get('auroc')}"
    )

print("\nBY_GENERATOR (top 10):")
gens = sorted(
    rep["groupedBreakdowns"]["byGenerator"].items(),
    key=lambda x: x[1]["totalRecords"],
    reverse=True,
)[:10]
for k, v in gens:
    b = v["binary"]
    print(
        f"  {k}: total={v['totalRecords']}, bin={b.get('count', 0)}, "
        f"recall={b.get('aiRecall')}, miss={b.get('effectiveAiMissRate')}"
    )

reasons: Counter[str] = Counter()
long_lat: list[tuple[int, int, float]] = []
style_len_ai: dict[tuple[str, str], list[bool]] = defaultdict(list)

for p in rep["perSample"]:
    for r in p["abstentionReasons"]:
        reasons[r] += 1
    if p["wordCount"] >= 500 or p["windowCount"] > 1:
        long_lat.append((p["wordCount"], p["windowCount"], p["processingTimeMs"]))
    if p["authorship_category"] in ("raw_ai", "paraphrased_ai"):
        style_len_ai[(p["writing_style"], p["length_bucket"])].append(
            p["classification"] == "AI-like"
        )

print("\nABSTENTION_REASONS:", dict(reasons))
if long_lat:
    lats = [x[2] for x in long_lat]
    print(
        f"LONG_DOCS (n={len(long_lat)}, windows>1 or >=500w): "
        f"mean_ms={sum(lats) / len(lats):.2f}, max_ms={max(lats):.2f}"
    )

print("\nAI_RECALL BY STYLE x LENGTH:")
for (st, lb), hits in sorted(style_len_ai.items()):
    print(f"  ({st}, {lb}): n={len(hits)}, recall={sum(hits) / len(hits):.3f}")
