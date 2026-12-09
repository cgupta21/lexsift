"""Reproducible JSON and CSV report generation for Phase 12A benchmarks."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.pipeline import (
    PLATT_COEF,
    PLATT_INTERCEPT,
    PRIMARY_MODEL_ID,
    PRIMARY_MODEL_REVISION,
    THR_AI_LIKE,
    THR_HUMAN_LIKE,
)
from research.phase12a.metrics import (
    compute_binary_metrics,
    compute_grouped_metrics,
    compute_non_binary_category_metrics,
    compute_passage_metrics,
)
from research.phase12a.schema import SCHEMA_VERSION, BenchmarkRecord, summarize_dataset_inventory

METRIC_DEFINITIONS: dict[str, str] = {
    "aiRecall": "TP / total_ai (effective AI recall treating Uncertain abstentions as missed detections).",
    "aiRecallSelective": "TP / (TP + FN_explicit) among non-abstained AI samples.",
    "effectiveAiMissRate": "(FN_explicit + abstained_ai) / total_ai.",
    "explicitFpr": "FP_explicit / total_human (human samples explicitly labeled AI-like).",
    "humanRecognitionRate": "TN / total_human (human samples explicitly labeled Human-like).",
    "classificationCoverage": "(TP + TN + FP_explicit + FN_explicit) / total_binary_samples.",
    "selectiveAccuracy": "(TP + TN) / classified_binary_samples.",
    "passageF1": "Character-level F1 between predicted AI-like spans and ground-truth AI/AI-assisted boundaries.",
}


def build_report_payload(
    *,
    dataset_version: str,
    records: list[BenchmarkRecord],
    predictions: list[dict[str, Any]],
    parity: dict[str, Any],
    split_isolation_errors: list[str],
) -> dict[str, Any]:
    inventory = summarize_dataset_inventory(records)
    splits_present = sorted({r.split for r in records})
    runtime_version = predictions[0]["runtimeVersion"] if predictions else "unknown"

    return {
        "schemaVersion": SCHEMA_VERSION,
        "datasetVersion": dataset_version,
        "generatedAtIso": datetime.now(timezone.utc).isoformat(),
        "model": {
            "modelId": PRIMARY_MODEL_ID,
            "modelRevision": PRIMARY_MODEL_REVISION,
            "runtimeVersion": runtime_version,
            "calibration": {
                "method": "platt",
                "plattCoef": PLATT_COEF,
                "plattIntercept": PLATT_INTERCEPT,
                "thrAiLike": THR_AI_LIKE,
                "thrHumanLike": THR_HUMAN_LIKE,
            },
        },
        "splitsEvaluated": splits_present,
        "splitIsolationErrors": split_isolation_errors,
        "parity": parity,
        "inventory": inventory,
        "metricDefinitions": METRIC_DEFINITIONS,
        "overallBinary": compute_binary_metrics(predictions),
        "nonBinaryCategories": compute_non_binary_category_metrics(predictions),
        "passageMetrics": compute_passage_metrics(predictions),
        "groupedBreakdowns": {
            "byWritingStyle": compute_grouped_metrics(predictions, "writing_style"),
            "byLengthBucket": compute_grouped_metrics(predictions, "length_bucket"),
            "byGenerator": compute_grouped_metrics(predictions, "generator"),
            "byAuthorshipCategory": compute_grouped_metrics(predictions, "authorship_category"),
        },
        "limitations": [
            "Uncertain outputs are treated as abstentions rather than correct binary classifications.",
            "AI-assisted human and mixed-authorship categories are evaluated separately from pure binary metrics.",
            "Small development fixtures are non-representative; statistical conclusions require meeting collection targets.",
        ],
        "perSample": predictions,
    }


def write_reports(payload: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_report.json"
    summary_csv_path = out_dir / "benchmark_summary.csv"
    per_sample_csv_path = out_dir / "per_sample.csv"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Summary CSV across overall + grouped slices
    with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "group_type",
                "group_value",
                "count",
                "ai_precision",
                "ai_recall",
                "ai_f1",
                "human_recognition_rate",
                "explicit_fpr",
                "effective_ai_miss_rate",
                "coverage",
                "selective_accuracy",
                "auroc",
                "auprc",
                "brier",
                "ece",
            ]
        )

        def _row(gt: str, gv: str, m: dict[str, Any]) -> list[Any]:
            return [
                gt,
                gv,
                m.get("count", 0),
                m.get("aiPrecision", ""),
                m.get("aiRecall", ""),
                m.get("aiF1", ""),
                m.get("humanRecognitionRate", ""),
                m.get("explicitFpr", ""),
                m.get("effectiveAiMissRate", ""),
                m.get("classificationCoverage", ""),
                m.get("selectiveAccuracy", ""),
                m.get("auroc", ""),
                m.get("auprc", ""),
                m.get("brierScore", ""),
                m.get("ece", ""),
            ]

        writer.writerow(_row("overall", "binary", payload["overallBinary"]))
        for group_key, group_map in payload["groupedBreakdowns"].items():
            for val, entry in group_map.items():
                writer.writerow(_row(group_key, val, entry["binary"]))

    # Per-sample CSV
    with per_sample_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "split",
                "authorship_category",
                "writing_style",
                "length_bucket",
                "generator",
                "word_count",
                "token_count",
                "window_count",
                "raw_softmax_ai_prob",
                "calibrated_ai_prob",
                "classification",
                "abstention_reasons",
                "processing_time_ms",
                "error",
            ]
        )
        for p in payload["perSample"]:
            writer.writerow(
                [
                    p["id"],
                    p["split"],
                    p["authorship_category"],
                    p["writing_style"],
                    p["length_bucket"],
                    p["generator"],
                    p["wordCount"],
                    p["tokenCount"],
                    p["windowCount"],
                    p["rawSoftmaxAiProb"],
                    p["calibratedAiProb"],
                    p["classification"],
                    "|".join(p["abstentionReasons"]),
                    p["processingTimeMs"],
                    p["error"] or "",
                ]
            )

    return {
        "json": json_path,
        "summary_csv": summary_csv_path,
        "per_sample_csv": per_sample_csv_path,
    }
