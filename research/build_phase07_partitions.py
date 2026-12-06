import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"
SEED = 2026


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ngrams_5(text: str) -> set[tuple[str, ...]]:
    words = text.lower().split()
    if len(words) < 5:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def main() -> None:
    raw = load_jsonl(DATASETS_DIR / "calibration_v2.jsonl") + load_jsonl(DATASETS_DIR / "test_v2.jsonl")
    seen_hashes: set[str] = set()
    unique_rows: list[dict[str, Any]] = []
    for r in raw:
        h = r.get("text_hash") or hashlib.sha256(" ".join(r["text"].lower().split()).encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        r["text_hash"] = h
        unique_rows.append(r)

    # Group by group_key to prevent prompt/source/author leakage across splits
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in unique_rows:
        gk = str(r.get("group_key") or r["text_hash"][:16])
        groups[gk].append(r)

    # Stratify groups by primary slice_tag of first item
    by_slice: dict[str, list[str]] = defaultdict(list)
    for gk, items in groups.items():
        by_slice[str(items[0].get("slice_tag", "unknown"))].append(gk)

    rng = random.Random(SEED)
    train_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for slice_tag, gkeys in sorted(by_slice.items()):
        rng.shuffle(gkeys)
        n = len(gkeys)
        n_cal = max(1, round(n * 0.225))
        n_eval = max(1, round(n * 0.225))
        n_train = max(0, n - n_cal - n_eval)
        for gk in gkeys[:n_train]:
            train_rows.extend(groups[gk])
        for gk in gkeys[n_train : n_train + n_cal]:
            cal_rows.extend(groups[gk])
        for gk in gkeys[n_train + n_cal :]:
            eval_rows.extend(groups[gk])

    # Verify zero group_key & text_hash overlap
    g_tr = {r["group_key"] for r in train_rows}
    g_ca = {r["group_key"] for r in cal_rows}
    g_ev = {r["group_key"] for r in eval_rows}
    assert len(g_tr & g_ca) == 0
    assert len(g_tr & g_ev) == 0
    assert len(g_ca & g_ev) == 0

    h_tr = {r["text_hash"] for r in train_rows}
    h_ca = {r["text_hash"] for r in cal_rows}
    h_ev = {r["text_hash"] for r in eval_rows}
    assert len(h_tr & h_ca) == 0
    assert len(h_tr & h_ev) == 0
    assert len(h_ca & h_ev) == 0

    # 5-gram Jaccard near-duplicate check between dev_eval and dev_train+dev_cal
    train_cal_5g = [(r["text_hash"], ngrams_5(r["text"])) for r in (train_rows + cal_rows)]
    near_dups = 0
    clean_eval: list[dict[str, Any]] = []
    for r in eval_rows:
        eg = ngrams_5(r["text"])
        is_dup = False
        if len(eg) >= 5:
            for _, tg in train_cal_5g:
                if len(tg) >= 5:
                    inter = len(eg & tg)
                    if inter > 0:
                        jacc = inter / len(eg | tg)
                        if jacc >= 0.5:
                            is_dup = True
                            break
        if is_dup:
            near_dups += 1
        else:
            clean_eval.append(r)

    save_jsonl(DATASETS_DIR / "phase07_dev_train.jsonl", train_rows)
    save_jsonl(DATASETS_DIR / "phase07_dev_cal.jsonl", cal_rows)
    save_jsonl(DATASETS_DIR / "phase07_dev_eval.jsonl", clean_eval)

    audit = {
        "raw_combined": len(raw),
        "exact_dedup": len(unique_rows),
        "near_dup_removed_from_eval": near_dups,
        "dev_train_n": len(train_rows),
        "dev_cal_n": len(cal_rows),
        "dev_eval_n": len(clean_eval),
        "group_overlap": 0,
        "hash_overlap": 0,
        "dev_eval_slices": dict(Counter(r.get("slice_tag") for r in clean_eval)),
        "dev_eval_labels": dict(Counter(r["label"] for r in clean_eval)),
    }
    (RESULTS_DIR / "phase07_dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("DATASET_AUDIT:", json.dumps(audit))


if __name__ == "__main__":
    main()
