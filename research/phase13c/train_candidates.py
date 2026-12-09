"""Phase 13C controlled sequential fine-tuning (T0, T1, T2 LoRA, T3, conditional T4).

Resumable with atomic best-checkpoint saving in git-ignored research/weights/phase13c/.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.pipeline import PLATT_COEF, PLATT_INTERCEPT, THR_AI_LIKE, THR_HUMAN_LIKE
from research.phase12a.metrics import compute_auroc
from research.phase12d.preprocessing import clean_text_lex013
from research.phase13c.eval_utils import (
    evaluate_all_slices,
    fit_and_select_thresholds,
    predict_windowed_margins,
)

ROOT = Path(__file__).resolve().parent.parent.parent
P13B_DIR = ROOT / "research" / "datasets" / "phase13b"
ES_DIR = ROOT / "research" / "datasets" / "phase13c_splits"
WEIGHTS_DIR = ROOT / "research" / "weights" / "phase13c"
OUT_DIR = ROOT / "research" / "results" / "phase13c"
MODEL_ID = "fakespot-ai/roberta-base-ai-text-detection-v1"
MODEL_REV = "f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db"
TOKENIZER_DIR = ROOT / "research" / "hf_dist_bundle"


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = 512) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        cleaned = clean_text_lex013(r["text"].strip())
        enc = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
        }


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper for RoBERTa attention query/value projections."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.randn(base.in_features, r) * (1.0 / math.sqrt(r)))
        self.lora_b = nn.Parameter(torch.zeros(r, base.out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.lora_a @ self.lora_b) * self.scale


def _build_candidate_model(cand_id: str, device: torch.device) -> tuple[Any, int, int]:
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        local_files_only=True,
        use_kernels=False,
    )
    if cand_id == "T0":
        for p in model.parameters():
            p.requires_grad = False
    elif cand_id == "T1":
        for n, p in model.named_parameters():
            p.requires_grad = "classifier" in n
    elif cand_id.startswith("T2"):
        for p in model.parameters():
            p.requires_grad = False
        for layer in model.roberta.encoder.layer:
            layer.attention.self.query = LoRALinear(layer.attention.self.query, r=8, alpha=16, dropout=0.05)
            layer.attention.self.value = LoRALinear(layer.attention.self.value, r=8, alpha=16, dropout=0.05)
        for n, p in model.named_parameters():
            if "classifier" in n or "lora_" in n:
                p.requires_grad = True
    elif cand_id == "T3":
        for n, p in model.named_parameters():
            p.requires_grad = ("classifier" in n) or ("layer.11." in n)
    elif cand_id == "T4":
        for n, p in model.named_parameters():
            p.requires_grad = ("classifier" in n) or ("layer.10." in n) or ("layer.11." in n)
    else:
        raise ValueError(f"Unknown candidate: {cand_id}")

    model.to(device)
    tot_p = sum(p.numel() for p in model.parameters())
    tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, tot_p, tr_p


def _run_smoke_test(model: Any, dl: DataLoader, device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.reset_peak_memory_stats(device)
    batch = next(iter(dl))
    ids = batch["input_ids"].to(device)
    mask = batch["attention_mask"].to(device)
    labels = batch["label"].to(device)
    with torch.amp.autocast("cuda", enabled=True):
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    loss.backward()
    model.zero_grad(set_to_none=True)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    assert peak_mb <= 4500.0, f"Smoke test VRAM {peak_mb:.1f} MB exceeded 4500 MB limit"
    return round(peak_mb, 2)


def run_candidate(
    cand_id: str,
    cfg: dict[str, Any],
    tokenizer: Any,
    fit_rows: list[dict[str, Any]],
    es_rows: list[dict[str, Any]],
    cal_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    cand_dir = WEIGHTS_DIR / cand_id
    cand_dir.mkdir(parents=True, exist_ok=True)
    res_file = cand_dir / "eval_result.json"
    if res_file.exists():
        print(f"[RESUME] {cand_id} already evaluated.", flush=True)
        return json.loads(res_file.read_text("utf-8"))

    seed = int(cfg.get("seed", 20261207))
    _set_seed(seed)
    model, tot_p, tr_p = _build_candidate_model(cand_id, device)
    print(f"\n=== CANDIDATE {cand_id} ({cfg['name']}) | trainable={tr_p:,}/{tot_p:,} ===", flush=True)

    train_history: list[dict[str, Any]] = []
    peak_vram_mb = 0.0
    train_s = 0.0

    if cand_id != "T0":
        bs = int(cfg["batchSize"])
        accum = int(cfg["gradAccum"])
        epochs = int(cfg["maxEpochs"])
        patience = int(cfg["earlyStoppingPatience"])
        lr = float(cfg["lr"])
        wd = float(cfg["weightDecay"])

        fit_ds = TrainDataset(fit_rows, tokenizer, max_len=512)
        fit_dl = DataLoader(fit_ds, batch_size=bs, shuffle=True)
        peak_vram_mb = _run_smoke_test(model, fit_dl, device)
        print(f"  [SMOKE OK] peak_vram={peak_vram_mb} MB", flush=True)

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
        total_steps = max(1, (len(fit_dl) // accum) * epochs)
        warmup_steps = max(1, int(0.10 * total_steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: (
                (step + 1) / warmup_steps
                if step < warmup_steps
                else max(0.1, 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))))
            ),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        loss_fn = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("labelSmoothing", 0.0)))

        best_es_auroc = -1.0
        best_ckpt = cand_dir / "best_state.pt"
        no_improve = 0
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(fit_dl, start=1):
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(input_ids=ids, attention_mask=mask).logits
                    loss = loss_fn(logits, labels) / accum
                scaler.scale(loss).backward()
                ep_loss += float(loss.item()) * accum
                if step % accum == 0 or step == len(fit_dl):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

            if device.type == "cuda":
                peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2))

            es_margins = predict_windowed_margins(model, tokenizer, es_rows, device, batch_size=16)
            es_labels = [int(r["label"]) for r in es_rows]
            es_auroc = round(float(compute_auroc(es_labels, es_margins) or 0.0), 4)
            avg_loss = round(ep_loss / len(fit_dl), 4)
            rec = {"epoch": epoch, "trainLoss": avg_loss, "esAuroc": es_auroc, "peakVramMb": peak_vram_mb}
            train_history.append(rec)
            print(f"  Epoch {epoch}/{epochs}: train_loss={avg_loss} es_auroc={es_auroc} vram={peak_vram_mb}MB", flush=True)

            if es_auroc > best_es_auroc + 1e-4:
                best_es_auroc = es_auroc
                no_improve = 0
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, best_ckpt)
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  [EARLY STOP] at epoch {epoch} (best es_auroc={best_es_auroc})", flush=True)
                    break

        train_s = round(time.perf_counter() - t0, 2)
        if best_ckpt.exists():
            model.load_state_dict(torch.load(best_ckpt, map_location=device))

    # Calibrate on cal.jsonl and evaluate on dev_eval.jsonl
    cal_margins = predict_windowed_margins(model, tokenizer, cal_rows, device, batch_size=16)
    dev_margins = predict_windowed_margins(model, tokenizer, dev_rows, device, batch_size=16)

    if cand_id == "T0":
        prod_eval = evaluate_all_slices(dev_rows, dev_margins, PLATT_COEF, PLATT_INTERCEPT, THR_HUMAN_LIKE, THR_AI_LIKE)
    else:
        prod_eval = None

    a, b, thr_h, thr_ai = fit_and_select_thresholds(
        cal_margins,
        [int(r["label"]) for r in cal_rows],
        [int(r["word_count"]) for r in cal_rows],
        max_cal_fpr=0.005,
    )
    cal_eval = evaluate_all_slices(dev_rows, dev_margins, a, b, thr_h, thr_ai)

    out = {
        "id": cand_id,
        "name": cfg["name"],
        "seed": seed,
        "totalParams": tot_p,
        "trainableParams": tr_p,
        "trainTimeSec": train_s,
        "peakVramMb": peak_vram_mb,
        "trainHistory": train_history,
        "calibration": {"plattCoef": round(a, 6), "plattIntercept": round(b, 6), "thrHuman": thr_h, "thrAi": thr_ai},
        "prodCalDevEval": prod_eval,
        "calFittedDevEval": cal_eval,
    }
    res_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))

    fit_rows = _load(ES_DIR / "train_fit.jsonl")
    es_rows = _load(ES_DIR / "train_es.jsonl")
    cal_rows = _load(P13B_DIR / "cal.jsonl")
    dev_rows = _load(P13B_DIR / "dev_eval.jsonl")

    configs = {
        "T0": {"name": "Frozen Original Model (FP32)"},
        "T1": {"name": "Classification Head Only", "batchSize": 16, "gradAccum": 2, "lr": 1e-4, "weightDecay": 0.01, "maxEpochs": 6, "earlyStoppingPatience": 2, "seed": 20261207},
        "T2": {"name": "LoRA (r=8, alpha=16 Q/V + head)", "batchSize": 8, "gradAccum": 4, "lr": 8e-5, "weightDecay": 0.01, "maxEpochs": 6, "earlyStoppingPatience": 2, "seed": 20261207},
        "T3": {"name": "Top-1 Transformer Layer (layer.11) + Head", "batchSize": 8, "gradAccum": 4, "lr": 1e-5, "weightDecay": 0.01, "maxEpochs": 5, "earlyStoppingPatience": 2, "seed": 20261207},
    }

    results = {}
    for cid in ("T0", "T1", "T2", "T3"):
        results[cid] = run_candidate(cid, configs[cid], tokenizer, fit_rows, es_rows, cal_rows, dev_rows, device)

    # Conditional T4 only if none of T1-T3 cleared >= 0.80 dev AI recall & <= 0.01 FPR
    best_prev_rec = max(results[c]["calFittedDevEval"]["eligible50wPlus"]["aiRecall"] for c in ("T1", "T2", "T3"))
    if best_prev_rec < 0.80:
        t4_cfg = {"name": "Top-2 Transformer Layers (layer.10-11) + Head", "batchSize": 8, "gradAccum": 4, "lr": 5e-6, "weightDecay": 0.02, "maxEpochs": 4, "earlyStoppingPatience": 2, "seed": 20261207}
        results["T4"] = run_candidate("T4", t4_cfg, tokenizer, fit_rows, es_rows, cal_rows, dev_rows, device)

    # Pick strongest trained candidate and verify with 2nd seed
    trained_ids = [c for c in results if c != "T0"]
    best_id = max(
        trained_ids,
        key=lambda c: (
            results[c]["calFittedDevEval"]["eligible50wPlus"]["auroc"] or 0.0,
            results[c]["calFittedDevEval"]["eligible50wPlus"]["aiRecall"] - 5.0 * results[c]["calFittedDevEval"]["overall"]["explicitFpr"],
        ),
    )
    seed2_id = f"{best_id}_seed2"
    seed2_cfg = {**configs.get(best_id, {"name": f"{best_id} Seed 2", "batchSize": 8, "gradAccum": 4, "lr": 5e-6, "weightDecay": 0.02, "maxEpochs": 4, "earlyStoppingPatience": 2}), "seed": 20261208}
    # Map T2_seed2 -> build_candidate_model handles startswith('T2')
    results[seed2_id] = run_candidate(seed2_id, seed2_cfg, tokenizer, fit_rows, es_rows, cal_rows, dev_rows, device)

    (OUT_DIR / "phase13c_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (OUT_DIR / "phase13c_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "trainable_params", "vram_mb", "train_s", "elig_ai_recall", "overall_fpr", "elig_h_recog", "elig_cov", "elig_auroc", "ece", "qwen3_recall", "llama_recall"])
        for cid, r in results.items():
            ev = r["calFittedDevEval"]
            el = ev["eligible50wPlus"]
            ov = ev["overall"]
            sg = ev["subgroups"]
            w.writerow([
                cid, r["trainableParams"], r["peakVramMb"], r["trainTimeSec"],
                el["aiRecall"], ov["explicitFpr"], el["humanRecognitionRate"], el["classificationCoverage"],
                el["auroc"], ov["ece"], sg["qwen3_4b_instruct_2507"]["aiRecall"], sg["llama32_3b_instruct"]["aiRecall"],
            ])

    print("\nPHASE 13C COMPLETE. Best candidate:", best_id, flush=True)


if __name__ == "__main__":
    main()
