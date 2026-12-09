"""Phase 12C experiment runner: staged window/segmentation/aggregation, mixed & short-text diagnostics."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import psutil

from backend.pipeline import InputValidationError, RobertaOnnxEngine
from research.phase12a.metrics import (
    compute_binary_metrics,
    compute_non_binary_category_metrics,
    compute_passage_metrics,
)
from research.phase12a.schema import BenchmarkRecord, validate_record
from research.phase12c.strategies import ExperimentConfig, run_experiment_on_text

ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS_PATH = ROOT / "research" / "datasets" / "phase12b_corpus.jsonl"
OUT_DIR = ROOT / "research" / "results" / "phase12c"
SEED = 2026

CONFIGS = [
    ExperimentConfig("W510_O64_fixed_cov", "fixed", 510, 64, "cov_logit_platt"),
    ExperimentConfig("W384_O64_fixed_cov", "fixed", 384, 64, "cov_logit_platt"),
    ExperimentConfig("W384_O0_fixed_cov", "fixed", 384, 0, "cov_logit_platt"),
    ExperimentConfig("W256_O64_fixed_cov", "fixed", 256, 64, "cov_logit_platt"),
    ExperimentConfig("W256_O0_fixed_cov", "fixed", 256, 0, "cov_logit_platt"),
    ExperimentConfig("W128_O0_fixed_cov", "fixed", 128, 0, "cov_logit_platt"),
    ExperimentConfig("W256_O0_sent_cov", "sentence", 256, 0, "cov_logit_platt"),
    ExperimentConfig("W256_O0_para_cov", "paragraph", 256, 0, "cov_logit_platt"),
    ExperimentConfig("W256_O0_adap_cov", "adaptive", 256, 0, "cov_logit_platt"),
    ExperimentConfig("W256_O0_para_med", "paragraph", 256, 0, "median_logit_platt"),
    ExperimentConfig("W256_O0_para_het", "paragraph", 256, 0, "heterogeneity_strict"),
    ExperimentConfig("W256_O0_para_tier", "paragraph", 256, 0, "two_tier_evidence"),
]


def _load_dev_records() -> list[BenchmarkRecord]:
    out: list[BenchmarkRecord] = []
    for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        raw = json.loads(s)
        if raw.get("split") == "development":
            out.append(validate_record(raw))
    return out


def _stratified_dev_sample(dev_records: list[BenchmarkRecord], max_binary: int = 240, max_mixed: int = 80) -> list[BenchmarkRecord]:
    rng = random.Random(SEED)
    by_bucket: dict[tuple[str, str], list[BenchmarkRecord]] = defaultdict(list)
    mixed: list[BenchmarkRecord] = []
    for r in dev_records:
        if r.authorship_category == "mixed_authorship":
            mixed.append(r)
        elif r.authorship_category in {"human", "raw_ai", "paraphrased_ai"}:
            by_bucket[(r.authorship_category, r.length_bucket)].append(r)

    selected: list[BenchmarkRecord] = []
    per_bucket = max(4, max_binary // max(1, len(by_bucket)))
    for k in sorted(by_bucket):
        items = by_bucket[k][:]
        rng.shuffle(items)
        selected.extend(items[:per_bucket])
    rng.shuffle(mixed)
    selected.extend(mixed[:max_mixed])
    return selected


def _lineage_key(r: BenchmarkRecord) -> str:
    return r.source_doc_id or r.prompt_family or r.paraphrase_lineage or r.id


def _paired_bootstrap_ci(
    base_preds: list[dict[str, Any]],
    cand_preds: list[dict[str, Any]],
    records: list[BenchmarkRecord],
    n_boot: int = 300,
) -> dict[str, Any]:
    rng = random.Random(SEED)
    by_lin: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(records):
        by_lin[_lineage_key(r)].append(idx)
    lin_keys = sorted(by_lin.keys())

    recall_diffs: list[float] = []
    fpr_diffs: list[float] = []
    f1_diffs: list[float] = []
    iou_diffs: list[float] = []

    for _ in range(n_boot):
        sampled_keys = [rng.choice(lin_keys) for _ in range(len(lin_keys))]
        idxs = [i for k in sampled_keys for i in by_lin[k]]
        b_sub = [base_preds[i] for i in idxs]
        c_sub = [cand_preds[i] for i in idxs]
        bm_b = compute_binary_metrics(b_sub)
        bm_c = compute_binary_metrics(c_sub)
        pm_b = compute_passage_metrics(b_sub)
        pm_c = compute_passage_metrics(c_sub)
        if bm_b.get("count", 0) > 0 and bm_c.get("count", 0) > 0:
            recall_diffs.append(bm_c["aiRecall"] - bm_b["aiRecall"])
            fpr_diffs.append(bm_c["explicitFpr"] - bm_b["explicitFpr"])
            f1_diffs.append(bm_c["aiF1"] - bm_b["aiF1"])
        if pm_b.get("documentsEvaluated", 0) > 0 and pm_c.get("documentsEvaluated", 0) > 0:
            iou_diffs.append(pm_c["meanBoundaryIoU"] - pm_b["meanBoundaryIoU"])

    def _ci(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        s = sorted(vals)
        return [round(s[int(0.025 * len(s))], 4), round(s[int(0.975 * len(s))], 4)]

    return {
        "aiRecallDiff95CI": _ci(recall_diffs),
        "explicitFprDiff95CI": _ci(fpr_diffs),
        "aiF1Diff95CI": _ci(f1_diffs),
        "boundaryIoUDiff95CI": _ci(iou_diffs),
    }


def _eval_config(
    engine: RobertaOnnxEngine,
    records: list[BenchmarkRecord],
    cfg: ExperimentConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    preds: list[dict[str, Any]] = []
    latencies: list[float] = []
    win_counts: list[int] = []

    for rec in records:
        try:
            res = run_experiment_on_text(engine, rec.text, cfg)
            latencies.append(res["processingTimeMs"])
            win_counts.append(res["windowCount"])
            preds.append(
                {
                    "id": rec.id,
                    "authorship_category": rec.authorship_category,
                    "writing_style": rec.writing_style,
                    "length_bucket": rec.length_bucket,
                    "classification": res["classification"],
                    "calibratedAiProb": res["calibratedAiProb"],
                    "heterogeneous": res["heterogeneous"],
                    "abstentionReasons": res["abstentionReasons"],
                    "windowCount": res["windowCount"],
                    "passages": res["passages"],
                    "passageBoundaries": [
                        {
                            "start_char": b.start_char,
                            "end_char": b.end_char,
                            "authorship_label": b.authorship_label,
                        }
                        for b in rec.passage_boundaries
                    ],
                    "error": None,
                }
            )
        except Exception as exc:
            preds.append(
                {
                    "id": rec.id,
                    "authorship_category": rec.authorship_category,
                    "writing_style": rec.writing_style,
                    "length_bucket": rec.length_bucket,
                    "classification": "Uncertain",
                    "calibratedAiProb": None,
                    "heterogeneous": False,
                    "abstentionReasons": ["inference_error"],
                    "windowCount": 0,
                    "passages": [],
                    "passageBoundaries": [],
                    "error": str(exc),
                }
            )

    rss_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    bm = compute_binary_metrics(preds)
    nb = compute_non_binary_category_metrics(preds)
    pm = compute_passage_metrics(preds)
    summary = {
        "name": cfg.name,
        "segmentation": cfg.segmentation,
        "windowTokens": cfg.window_tokens,
        "overlapTokens": cfg.overlap_tokens,
        "aggregation": cfg.aggregation,
        "binary": bm,
        "mixedAuthorship": nb.get("mixed_authorship", {}),
        "passageMetrics": pm,
        "meanLatencyMs": round(sum(latencies) / max(1, len(latencies)), 2),
        "maxLatencyMs": round(max(latencies) if latencies else 0.0, 2),
        "totalWindows": sum(win_counts),
        "meanWindows": round(sum(win_counts) / max(1, len(win_counts)), 2),
        "rssMb": rss_mb,
    }
    return summary, preds


def _run_mixed_diagnostics(engine: RobertaOnnxEngine, dev_records: list[BenchmarkRecord]) -> list[dict[str, Any]]:
    long_h = [r for r in dev_records if r.authorship_category == "human" and r.word_count >= 180]
    long_a = [r for r in dev_records if r.authorship_category == "raw_ai" and r.word_count >= 180]
    if len(long_h) < 6 or len(long_a) < 6:
        return []

    def _words(txt: str, n: int) -> str:
        return " ".join(txt.split()[:n])

    scenarios: list[tuple[str, str, list[dict[str, Any]]]] = []
    h0, a0 = long_h[0].text.strip(), long_a[0].text.strip()
    h1, a1 = long_h[1].text.strip(), long_a[1].text.strip()

    # Proportions ~10%, ~25%, ~50%, ~75%, ~90% (total ~300 words)
    for pct in (10, 25, 50, 75, 90):
        ai_w = max(20, round(300 * pct / 100))
        hu_w = max(20, 300 - ai_w)
        ht, at = _words(h0, hu_w), _words(a0, ai_w)
        txt_hf = f"{ht}\n\n{at}"
        scenarios.append((f"prop_{pct}pct_human_first", txt_hf, [{"start_char": len(ht) + 2, "end_char": len(txt_hf), "authorship_label": "ai"}]))
        txt_af = f"{at}\n\n{ht}"
        scenarios.append((f"prop_{pct}pct_ai_first", txt_af, [{"start_char": 0, "end_char": len(at), "authorship_label": "ai"}]))

    # Alternating paragraphs (same-style vs cross-style)
    alt = f"{_words(h0, 90)}\n\n{_words(a0, 90)}\n\n{_words(h1, 90)}\n\n{_words(a1, 90)}"
    p1 = len(_words(h0, 90)) + 2
    p2 = p1 + len(_words(a0, 90)) + 2
    p3 = p2 + len(_words(h1, 90)) + 2
    scenarios.append(
        (
            "alternating_paragraphs",
            alt,
            [
                {"start_char": p1, "end_char": p1 + len(_words(a0, 90)), "authorship_label": "ai"},
                {"start_char": p3, "end_char": len(alt), "authorship_label": "ai"},
            ],
        )
    )

    cfgs = [CONFIGS[0], CONFIGS[7], CONFIGS[10]]  # Baseline 510, Para 256, Para 256 strict het
    diag_rows: list[dict[str, Any]] = []
    for name, txt, gt_b in scenarios:
        for cfg in cfgs:
            res = run_experiment_on_text(engine, txt, cfg)
            pm = compute_passage_metrics([{"passageBoundaries": gt_b, "passages": res["passages"]}])
            diag_rows.append(
                {
                    "scenario": name,
                    "config": cfg.name,
                    "classification": res["classification"],
                    "calibratedAiProb": res["calibratedAiProb"],
                    "heterogeneous": res["heterogeneous"],
                    "passageF1": pm["passageF1"],
                    "boundaryIoU": pm["meanBoundaryIoU"],
                }
            )
    return diag_rows


def _run_short_text_diagnostics(engine: RobertaOnnxEngine, dev_records: list[BenchmarkRecord]) -> dict[str, Any]:
    lt50 = [r for r in dev_records if r.word_count < 50 and r.authorship_category in {"human", "raw_ai", "paraphrased_ai"}][:60]
    w50_99 = [r for r in dev_records if 50 <= r.word_count < 100 and r.authorship_category in {"human", "raw_ai", "paraphrased_ai"}][:100]

    def _eval_slice(recs: list[BenchmarkRecord]) -> dict[str, Any]:
        single_win = 0
        by_cat: dict[str, list[float]] = defaultdict(list)
        abstained = 0
        errors = 0
        for r in recs:
            try:
                res = run_experiment_on_text(engine, r.text, CONFIGS[0])
            except InputValidationError:
                errors += 1
                abstained += 1
                continue
            if res["windowCount"] == 1:
                single_win += 1
            if res["classification"] == "Uncertain":
                abstained += 1
            by_cat[r.authorship_category].append(res["calibratedAiProb"])
        return {
            "count": len(recs),
            "validationErrors": errors,
            "singleWindowRate": round(single_win / max(1, len(recs)), 4),
            "abstentionRate": round(abstained / max(1, len(recs)), 4),
            "meanProbByCategory": {
                k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())
            },
        }

    return {"lt50w": _eval_slice(lt50), "w50_99": _eval_slice(w50_99)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_records = _load_dev_records()
    sample = _stratified_dev_sample(dev_records, max_binary=160, max_mixed=60)

    engine = RobertaOnnxEngine()
    engine.load()
    # Use 4 intra-op threads for faster offline research evaluation (mathematically identical ONNX CPU output)
    import onnxruntime as ort
    from tokenizers import Tokenizer
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    engine.session = ort.InferenceSession(
        str(engine.bundle_dir / "model_int8.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    summaries: list[dict[str, Any]] = []
    preds_by_cfg: dict[str, list[dict[str, Any]]] = {}

    for cfg in CONFIGS:
        s, preds = _eval_config(engine, sample, cfg)
        preds_by_cfg[cfg.name] = preds
        if cfg.name != CONFIGS[0].name:
            s["pairedVsBaseline"] = _paired_bootstrap_ci(preds_by_cfg[CONFIGS[0].name], preds, sample)
        summaries.append(s)
        print(
            f"{cfg.name}: recall={s['binary'].get('aiRecall')}, fpr={s['binary'].get('explicitFpr')}, "
            f"cov={s['binary'].get('classificationCoverage')}, passF1={s['passageMetrics'].get('passageF1')}, "
            f"IoU={s['passageMetrics'].get('meanBoundaryIoU')}, ms={s['meanLatencyMs']}",
            flush=True,
        )

    mixed_diag = _run_mixed_diagnostics(engine, dev_records)
    short_diag = _run_short_text_diagnostics(engine, dev_records)

    report = {
        "corpus": "phase12b-v1.0.0 (development split)",
        "sampleCount": len(sample),
        "configs": summaries,
        "mixedAuthorshipDiagnostics": mixed_diag,
        "shortTextDiagnostics": short_diag,
    }
    (OUT_DIR / "phase12c_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    with (OUT_DIR / "phase12c_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "name",
                "segmentation",
                "window_tokens",
                "overlap_tokens",
                "aggregation",
                "ai_recall",
                "ai_precision",
                "explicit_fpr",
                "coverage",
                "passage_f1",
                "boundary_iou",
                "mean_latency_ms",
                "mean_windows",
                "rss_mb",
            ]
        )
        for s in summaries:
            b = s["binary"]
            pm = s["passageMetrics"]
            w.writerow(
                [
                    s["name"],
                    s["segmentation"],
                    s["windowTokens"],
                    s["overlapTokens"],
                    s["aggregation"],
                    b.get("aiRecall"),
                    b.get("aiPrecision"),
                    b.get("explicitFpr"),
                    b.get("classificationCoverage"),
                    pm.get("passageF1"),
                    pm.get("meanBoundaryIoU"),
                    s["meanLatencyMs"],
                    s["meanWindows"],
                    s["rssMb"],
                ]
            )


if __name__ == "__main__":
    main()
