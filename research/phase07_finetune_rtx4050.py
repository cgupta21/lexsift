import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"
OUT_MODEL_DIR = ROOT / "onnx_exports" / "phase07_finetuned_candidate"
MODEL_ID = "fakespot-ai/roberta-base-ai-text-detection-v1"
MODEL_REV = "f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db"
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


class TextClsDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = 512) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        enc = self.tokenizer(
            r["text"],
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


@torch.no_grad()
def predict_margins(model: Any, rows: list[dict[str, Any]], tokenizer: Any, device: torch.device) -> np.ndarray:
    model.eval()
    ds = TextClsDataset(rows, tokenizer)
    dl = DataLoader(ds, batch_size=16, shuffle=False)
    margins: list[float] = []
    for batch in dl:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(input_ids=ids, attention_mask=mask).logits
        diff = (logits[:, 1] - logits[:, 0]).detach().cpu().numpy().tolist()
        margins.extend(diff)
    return np.array(margins, dtype=float)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return round(float(ece), 4)


def select_thresholds_1pct(y_cal: np.ndarray, p_cal: np.ndarray) -> tuple[float, float]:
    h_probs = np.sort(p_cal[y_cal == 0])
    max_fp = max(0, int(math.floor(0.01 * len(h_probs))))
    thr_ai = float(h_probs[-1]) + 1e-4 if max_fp == 0 else float(h_probs[-(max_fp + 1)]) + 1e-4
    thr_ai = min(0.9995, max(0.5, thr_ai))

    a_probs = np.sort(p_cal[y_cal == 1])
    max_fn = max(0, int(math.floor(0.02 * len(a_probs))))
    thr_h = max(0.01, min(thr_ai - 0.05, float(a_probs[max_fn]) - 1e-4))
    return (round(thr_ai, 4), round(thr_h, 4))


def eval_split(rows: list[dict[str, Any]], probs: np.ndarray, thr_ai: float, thr_h: float) -> dict[str, Any]:
    y = np.array([r["label"] for r in rows], dtype=int)
    fp = int(np.sum((probs >= thr_ai) & (y == 0)))
    hn = int(np.sum((probs <= thr_h) & (y == 0)))
    tp = int(np.sum((probs >= thr_ai) & (y == 1)))
    covered = int(np.sum((probs >= thr_ai) | (probs <= thr_h)))
    n_h = int(np.sum(y == 0))
    n_a = int(np.sum(y == 1))
    return {
        "n": len(rows),
        "fpr": round(fp / max(1, n_h), 4),
        "ai_recall": round(tp / max(1, n_a), 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "human_specificity": round(hn / max(1, n_h), 4),
        "coverage": round(covered / max(1, len(rows)), 4),
        "auroc": round(float(roc_auc_score(y, probs)), 4) if len(np.unique(y)) == 2 else None,
        "brier": round(float(brier_score_loss(y, probs)), 4),
        "ece": compute_ece(y, probs),
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "hf_dist_bundle"))
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        local_files_only=True,
        use_kernels=False,
    )
    model.to(device)

    # Freeze lower 8 encoder layers + embeddings; fine-tune top 4 encoder layers + classifier head
    for name, param in model.named_parameters():
        if name.startswith("roberta.embeddings") or any(
            name.startswith(f"roberta.encoder.layer.{i}.") for i in range(8)
        ):
            param.requires_grad = False

    train_rows = load_jsonl(DATASETS_DIR / "phase07_dev_train.jsonl")
    cal_rows = load_jsonl(DATASETS_DIR / "phase07_dev_cal.jsonl")
    eval_rows = load_jsonl(DATASETS_DIR / "phase07_dev_eval.jsonl")

    train_ds = TextClsDataset(train_rows, tokenizer)
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=2e-5,
        weight_decay=0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    t0 = time.perf_counter()
    for epoch in range(3):
        model.train()
        total_loss = 0.0
        for batch in train_dl:
            optimizer.zero_grad(set_to_none=True)
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(input_ids=ids, attention_mask=mask, labels=labels)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())
        print(f"Epoch {epoch + 1}/3 loss={total_loss / len(train_dl):.4f}", flush=True)
    train_s = round(time.perf_counter() - t0, 2)

    m_cal = predict_margins(model, cal_rows, tokenizer, device)
    m_eval = predict_margins(model, eval_rows, tokenizer, device)

    y_cal = np.array([r["label"] for r in cal_rows], dtype=int)
    platt = LogisticRegression()
    platt.fit(m_cal.reshape(-1, 1), y_cal)
    p_cal = platt.predict_proba(m_cal.reshape(-1, 1))[:, 1]
    p_eval = platt.predict_proba(m_eval.reshape(-1, 1))[:, 1]

    thr_ai, thr_h = select_thresholds_1pct(y_cal, p_cal)
    eval_overall = eval_split(eval_rows, p_eval, thr_ai, thr_h)

    by_slice: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(eval_rows):
        by_slice[str(r.get("slice_tag", "unknown"))].append(idx)

    slice_metrics = {}
    for sl, idxs in sorted(by_slice.items()):
        sub_rows = [eval_rows[i] for i in idxs]
        sub_probs = p_eval[idxs]
        slice_metrics[sl] = eval_split(sub_rows, sub_probs, thr_ai, thr_h)

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_MODEL_DIR)
    tokenizer.save_pretrained(OUT_MODEL_DIR)

    res = {
        "train_time_s": train_s,
        "platt_coef": round(float(platt.coef_[0][0]), 4),
        "platt_intercept": round(float(platt.intercept_[0]), 4),
        "thr_ai": thr_ai,
        "thr_h": thr_h,
        "dev_eval_overall": eval_overall,
        "dev_eval_by_slice": slice_metrics,
    }
    (RESULTS_DIR / "phase07_finetune_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("FINETUNE_EVAL:", json.dumps(eval_overall), flush=True)
    print("FINETUNE_SLICES:", json.dumps(slice_metrics), flush=True)


if __name__ == "__main__":
    main()
