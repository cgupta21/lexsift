"""Run genuine local PyTorch inference benchmarks across candidate AI text detectors."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "model_id": "fakespot-ai/roberta-base-ai-text-detection-v1",
        "max_length": 512,
        "expected_ai_index": 1,
        "contaminated_datasets": [],
        "notes": "Fakespot RoBERTa; Apache-2.0; id2label={'0':'Human','1':'AI'}",
    },
    {
        "model_id": "rasbt/ai-text-detector-modernbert",
        "max_length": 1024,
        "expected_ai_index": 1,
        "contaminated_datasets": [],
        "notes": "ModernBERT-base (BF16 weights); Apache-2.0; id2label={'0':'HUMAN','1':'AI'}",
    },
    {
        "model_id": "AICodexLab/answerdotai-ModernBERT-base-ai-detector",
        "max_length": 1024,
        "expected_ai_index": None,  # Verify from calibration polarity
        "contaminated_datasets": [],
        "notes": "ModernBERT-base trained on DAIGT V2; Apache-2.0; generic LABEL_0/LABEL_1",
    },
    {
        "model_id": "GeorgeDrayson/modernbert-ai-detection-raid-mage",
        "max_length": 1024,
        "expected_ai_index": None,
        "contaminated_datasets": ["raid", "mage_test"],
        "notes": "ModernBERT-base trained on RAID & MAGE; Apache-2.0; RAID/MAGE contaminated",
    },
    {
        "model_id": "openai-community/roberta-base-openai-detector",
        "max_length": 512,
        "expected_ai_index": 0,  # 0=Fake, 1=Real
        "contaminated_datasets": [],
        "notes": "RoBERTa-base OpenAI GPT-2 detector; MIT; inverted labels (0=Fake, 1=Real)",
    },
    {
        "model_id": "Hello-SimpleAI/chatgpt-detector-roberta",
        "max_length": 512,
        "expected_ai_index": 1,
        "contaminated_datasets": ["hc3"],
        "notes": "RoBERTa-base HC3 detector; no explicit license; HC3 contaminated",
    },
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Any,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(metric_fn(yt, y_score[idx])))
    if not vals:
        return (0.0, 0.0)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    n = int(len(y_true))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n_neg = int(tn + fp)
    n_pos = int(tp + fn)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fpr = float(fp / n_neg) if n_neg > 0 else 0.0
    fnr = float(fn / n_pos) if n_pos > 0 else 0.0

    acc_ci = wilson_ci(int(tp + tn), n)
    fpr_ci = wilson_ci(int(fp), n_neg)
    fnr_ci = wilson_ci(int(fn), n_pos)

    auroc = None
    auroc_ci = None
    rec_at_1fpr_oracle = None
    rec_at_5fpr_oracle = None
    if len(np.unique(y_true)) == 2:
        auroc = float(roc_auc_score(y_true, y_prob))
        auroc_ci = bootstrap_metric_ci(y_true, y_prob, roc_auc_score)
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        rec_at_1fpr_oracle = float(np.max(tpr_arr[fpr_arr <= 0.01])) if np.any(fpr_arr <= 0.01) else 0.0
        rec_at_5fpr_oracle = float(np.max(tpr_arr[fpr_arr <= 0.05])) if np.any(fpr_arr <= 0.05) else 0.0

    return {
        "n": n,
        "n_human": n_neg,
        "n_ai": n_pos,
        "threshold": threshold,
        "accuracy": round(acc, 4),
        "accuracy_ci95": [round(acc_ci[0], 4), round(acc_ci[1], 4)],
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auroc_ci95": [round(auroc_ci[0], 4), round(auroc_ci[1], 4)] if auroc_ci else None,
        "fpr": round(fpr, 4),
        "fpr_ci95": [round(fpr_ci[0], 4), round(fpr_ci[1], 4)],
        "fnr": round(fnr, 4),
        "fnr_ci95": [round(fnr_ci[0], 4), round(fnr_ci[1], 4)],
        "recall_at_1pct_fpr_oracle": round(rec_at_1fpr_oracle, 4) if rec_at_1fpr_oracle is not None else None,
        "recall_at_5pct_fpr_oracle": round(rec_at_5fpr_oracle, 4) if rec_at_5fpr_oracle is not None else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def predict_probs(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_length: int,
    ai_index: int,
    batch_size: int = 16,
) -> tuple[np.ndarray, float]:
    probs: list[float] = []
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            logits = model(**enc).logits
            soft = torch.softmax(logits.float(), dim=-1)
            probs.extend(soft[:, ai_index].detach().cpu().tolist())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.array(probs, dtype=np.float64), elapsed_ms


def measure_cpu_single_latency(
    model_id: str,
    tokenizer: Any,
    sample_texts: list[str],
    max_length: int,
) -> dict[str, float]:
    cpu_model = AutoModelForSequenceClassification.from_pretrained(model_id)
    cpu_model.to("cpu")
    cpu_model.eval()
    latencies: list[float] = []
    with torch.no_grad():
        # Warmup
        warm = tokenizer(sample_texts[0], return_tensors="pt", truncation=True, max_length=max_length)
        _ = cpu_model(**warm)
        for text in sample_texts[:20]:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            t0 = time.perf_counter()
            _ = cpu_model(**enc)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    del cpu_model
    gc.collect()
    return {
        "cpu_mean_ms": round(float(np.mean(latencies)), 2),
        "cpu_p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def evaluate_model(
    spec: dict[str, Any],
    cal_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    model_id = spec["model_id"]
    max_length = spec["max_length"]
    print(f"\n=== Evaluating {model_id} ===")

    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.to(device)
    model.eval()

    rss_after_mb = proc.memory_info().rss / (1024 * 1024)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
    )

    id2label = getattr(model.config, "id2label", None)
    num_params = sum(p.numel() for p in model.parameters())

    # Determine & verify AI label index using calibration slice
    cal_texts = [r["text"] for r in cal_rows]
    cal_y = np.array([r["label"] for r in cal_rows], dtype=int)

    if spec["expected_ai_index"] is not None:
        ai_index = int(spec["expected_ai_index"])
        cal_probs, _ = predict_probs(model, tokenizer, cal_texts, device, max_length, ai_index)
        human_mean = float(np.mean(cal_probs[cal_y == 0]))
        ai_mean = float(np.mean(cal_probs[cal_y == 1]))
        label_verified = f"explicit_config (index={ai_index}, human_mean={human_mean:.3f}, ai_mean={ai_mean:.3f})"
    else:
        p1, _ = predict_probs(model, tokenizer, cal_texts, device, max_length, 1)
        auc1 = float(roc_auc_score(cal_y, p1))
        if auc1 >= 0.5:
            ai_index = 1
            cal_probs = p1
        else:
            ai_index = 0
            cal_probs = 1.0 - p1
        human_mean = float(np.mean(cal_probs[cal_y == 0]))
        ai_mean = float(np.mean(cal_probs[cal_y == 1]))
        label_verified = f"empirical_calibration (chosen_index={ai_index}, human_mean={human_mean:.3f}, ai_mean={ai_mean:.3f})"

    # Calibrated thresholds for 1% and 5% FPR on calibration human samples
    cal_human_probs = cal_probs[cal_y == 0]
    thr_1pct = float(np.quantile(cal_human_probs, 0.99))
    thr_5pct = float(np.quantile(cal_human_probs, 0.95))

    # Run test inference
    test_texts = [r["text"] for r in test_rows]
    test_y = np.array([r["label"] for r in test_rows], dtype=int)
    test_probs, gpu_total_ms = predict_probs(model, tokenizer, test_texts, device, max_length, ai_index)
    if device.type == "cuda":
        peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated() / (1024 * 1024))

    overall = compute_binary_metrics(test_y, test_probs, threshold=0.5)
    overall["calibrated_thr_1pct_fpr"] = round(thr_1pct, 4)
    overall["calibrated_thr_5pct_fpr"] = round(thr_5pct, 4)
    overall["calibrated_1pct_fpr_actual"] = round(float(np.mean(test_probs[test_y == 0] >= thr_1pct)), 4)
    overall["calibrated_1pct_recall"] = round(float(np.mean(test_probs[test_y == 1] >= thr_1pct)), 4)
    overall["calibrated_5pct_fpr_actual"] = round(float(np.mean(test_probs[test_y == 0] >= thr_5pct)), 4)
    overall["calibrated_5pct_recall"] = round(float(np.mean(test_probs[test_y == 1] >= thr_5pct)), 4)

    # Uncontaminated OOD overall (if model trained on HC3 or RAID/MAGE)
    contaminated = set(spec["contaminated_datasets"])
    ood_idx = [i for i, r in enumerate(test_rows) if r["dataset"] not in contaminated]
    ood_metrics = (
        compute_binary_metrics(test_y[ood_idx], test_probs[ood_idx], threshold=0.5)
        if contaminated and len(ood_idx) < len(test_rows)
        else None
    )

    # Slice breakdown
    slices: dict[str, Any] = {}
    slice_names = [
        "human",
        "ai_clean",
        "unseen_generator",
        "academic_professional",
        "non_native_english",
        "paraphrased",
        "human_edited_like",
        "short",
        "long",
    ]
    for sname in slice_names:
        idx = [i for i, r in enumerate(test_rows) if sname in r["slice_tags"]]
        if not idx:
            continue
        sy = test_y[idx]
        sp = test_probs[idx]
        if len(np.unique(sy)) == 2:
            slices[sname] = compute_binary_metrics(sy, sp, threshold=0.5)
        else:
            pred = (sp >= 0.5).astype(int)
            if int(sy[0]) == 0:
                fp = int(np.sum(pred == 1))
                ci = wilson_ci(fp, len(sy))
                slices[sname] = {
                    "n": len(sy),
                    "class": "human_only",
                    "fpr": round(fp / len(sy), 4),
                    "fpr_ci95": [round(ci[0], 4), round(ci[1], 4)],
                }
            else:
                tp = int(np.sum(pred == 1))
                ci = wilson_ci(tp, len(sy))
                slices[sname] = {
                    "n": len(sy),
                    "class": "ai_only",
                    "recall": round(tp / len(sy), 4),
                    "recall_ci95": [round(ci[0], 4), round(ci[1], 4)],
                }

    by_dataset: dict[str, Any] = {}
    for ds_name in sorted({r["dataset"] for r in test_rows}):
        idx = [i for i, r in enumerate(test_rows) if r["dataset"] == ds_name]
        sy = test_y[idx]
        sp = test_probs[idx]
        if len(np.unique(sy)) == 2:
            by_dataset[ds_name] = compute_binary_metrics(sy, sp, threshold=0.5)
        else:
            pred = (sp >= 0.5).astype(int)
            fp = int(np.sum(pred == 1))
            ci = wilson_ci(fp, len(sy))
            by_dataset[ds_name] = {
                "n": len(sy),
                "class": "human_only",
                "fpr": round(fp / len(sy), 4),
                "fpr_ci95": [round(ci[0], 4), round(ci[1], 4)],
            }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    cpu_latency = measure_cpu_single_latency(model_id, tokenizer, test_texts[:20], max_length)

    return {
        "model_id": model_id,
        "notes": spec["notes"],
        "parameters": num_params,
        "max_length_tested": max_length,
        "id2label": id2label,
        "ai_index": ai_index,
        "label_verification": label_verified,
        "contaminated_datasets": list(contaminated),
        "ram_delta_mb": round(max(0.0, rss_after_mb - rss_before_mb), 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "gpu_ms_per_sample": round(gpu_total_ms / len(test_rows), 2),
        **cpu_latency,
        "overall": overall,
        "ood_uncontaminated": ood_metrics,
        "slices": slices,
        "by_dataset": by_dataset,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cal_rows = load_jsonl(Path("research/datasets/calibration.jsonl"))
    test_rows = load_jsonl(Path("research/datasets/test.jsonl"))
    print(f"Loaded calibration={len(cal_rows)}, test={len(test_rows)}")

    results: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        try:
            res = evaluate_model(spec, cal_rows, test_rows, device)
            results.append(res)
            print(
                f"Done {spec['model_id']}: acc={res['overall']['accuracy']}, "
                f"auroc={res['overall']['auroc']}, fpr={res['overall']['fpr']}, "
                f"fnr={res['overall']['fnr']}, cpu={res['cpu_mean_ms']}ms"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {spec['model_id']}: {exc}")
            results.append({"model_id": spec["model_id"], "error": str(exc)})

    out_path = Path("research/results/benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
