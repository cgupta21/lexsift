"""Phase 13B resumable local CUDA generator for missing raw AI and paraphrased AI training data.

Reuses Qwen3-4B-Instruct-2507-Q4_K_M and Llama-3.2-3B-Instruct-Q4_K_M via loopback llama-server.
Prioritizes 50-149w, weak styles (informal, conversational, creative, personal, technical, professional),
and Qwen3-4B representation. Never evaluates samples with LEXSIFT.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase12f1c.pilot_and_generate import (
    REJECTED_JSONL,
    RUNTIME_VERSION,
    SETUP_MANIFEST,
    LoopbackLlamaServer,
    _check_eligibility,
    _clean_response,
    _norm_hash,
)

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "research" / "datasets" / "phase13b"
OUT_AI = OUT_DIR / "ai_new.jsonl"
REJ_13B = ROOT / "research" / "results" / "phase13b" / "rejected_samples.jsonl"

TRAIN_STYLES = [
    "informal",
    "conversational",
    "creative",
    "personal",
    "technical",
    "professional",
    "opinion",
    "academic",
]

TRAIN_TOPICS = [
    "troubleshooting intermittent Wi-Fi dropouts in older apartments",
    "comparing cast-iron and carbon-steel skillets for weeknight cooking",
    "organizing a neighborhood tool-lending library from scratch",
    "the quiet satisfaction of repairing a bicycle derailleur",
    "why small regional airports feel calmer than major hubs",
    "notes from switching a home garden to drip irrigation",
    "handling scope creep in a three-person software project",
    "memorizing bus routes in a new city without a phone map",
    "how winter daylight affects evening reading habits",
    "evaluating acoustic foam panels in a makeshift podcast closet",
    "teaching a teenager how to balance a simple monthly budget",
    "restoring water-damaged hardwood floorboards in a hallway",
    "why handwritten grocery lists still beat phone apps for some shoppers",
    "documenting family recipes when nobody uses exact measurements",
    "managing cold-brew coffee acidity across different roast levels",
    "planning a three-day train trip with minimal luggage",
    "comparing static site generators for a local club newsletter",
    "navigating awkward silence in first-time mentorship meetings",
]

TRAIN_TONES = ["conversational", "candid", "grounded", "practical", "reflective", "direct", "casual"]

# Prioritize 50-149w short AI alongside 150-550w
LENGTH_TARGETS = [
    ("50-99w", 55, 95, 160),
    ("50-99w", 60, 98, 165),
    ("100-149w", 100, 145, 240),
    ("100-149w", 105, 148, 245),
    ("150-299w", 160, 260, 430),
    ("300-650w", 320, 520, 860),
]


def _gen_with_retry(
    srv: LoopbackLlamaServer,
    sys_p: str,
    usr_p: str,
    *,
    base_seed: int,
    temp: float,
    top_p: float,
    max_tok: int,
    min_w: int,
    max_w: int,
    model_id: str,
    tid: str,
    rej_fh: Any,
) -> tuple[str, int] | None:
    for attempt in range(6):
        seed = base_seed + attempt * 13109
        try:
            raw = srv.chat(sys_p, usr_p, seed=seed, temp=temp, top_p=top_p, max_tokens=max_tok)
        except Exception as exc:
            rej_fh.write(json.dumps({"id": tid, "model": model_id, "seed": seed, "reason": f"err:{exc}"}) + "\n")
            rej_fh.flush()
            continue
        txt = _clean_response(raw)
        ok, reason = _check_eligibility(txt, min_words=min_w, max_words=max_w)
        if ok:
            return txt, seed
        rej_fh.write(json.dumps({"id": tid, "model": model_id, "seed": seed, "reason": reason}) + "\n")
        rej_fh.flush()
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REJ_13B.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(SETUP_MANIFEST.read_text("utf-8"))
    models = {m["id"]: m for m in manifest["models"]}

    existing: dict[str, dict[str, Any]] = {}
    if OUT_AI.exists():
        for line in OUT_AI.read_text("utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing[obj["id"]] = obj

    # Plan: 260 Qwen3 raw_ai + 180 Llama raw_ai = 440 raw_ai
    #       125 Qwen3 paraphrased_ai + 125 Llama paraphrased_ai = 250 paraphrased_ai
    raw_plan = [("qwen3_4b_instruct_2507", 260), ("llama32_3b_instruct", 180)]
    para_plan = [("qwen3_4b_instruct_2507", 125), ("llama32_3b_instruct", 125)]

    with OUT_AI.open("a", encoding="utf-8") as out_fh, REJ_13B.open("a", encoding="utf-8") as rej_fh:
        for m_idx, (mid, n_raw) in enumerate(raw_plan):
            m = models[mid]
            needed = [i for i in range(n_raw) if f"p13b_ai_{mid}_{i+1:03d}" not in existing]
            if not needed:
                continue
            with LoopbackLlamaServer(Path(m["localPath"])) as srv:
                for i in needed:
                    tid = f"p13b_ai_{mid}_{i+1:03d}"
                    style = TRAIN_STYLES[i % len(TRAIN_STYLES)]
                    b_name, min_w, max_w, max_tok = LENGTH_TARGETS[i % len(LENGTH_TARGETS)]
                    topic = TRAIN_TOPICS[(i + m_idx * 5) % len(TRAIN_TOPICS)]
                    tone = TRAIN_TONES[(i + m_idx * 2) % len(TRAIN_TONES)]
                    temp = [0.68, 0.78, 0.88][i % 3]
                    top_p = [0.90, 0.95][i % 2]
                    sys_p = "Write natural, grounded English prose directly. Output only the prose without titles or meta-commentary."
                    usr_p = f"Write a {style} piece in a {tone} tone about {topic}. Keep length between {min_w} and {max_w} words."
                    res = _gen_with_retry(
                        srv, sys_p, usr_p,
                        base_seed=70000 + m_idx * 10000 + i, temp=temp, top_p=top_p, max_tok=max_tok,
                        min_w=max(40, min_w - 10), max_w=max_w + 180,
                        model_id=mid, tid=tid, rej_fh=rej_fh,
                    )
                    if not res:
                        continue
                    txt, used_seed = res
                    row = {
                        "id": tid,
                        "text": txt,
                        "text_hash": _norm_hash(txt),
                        "authorship_category": "raw_ai",
                        "writing_style": style,
                        "word_count": len(txt.split()),
                        "provenance": {
                            "generator": mid,
                            "model_repo": m["repo"],
                            "model_revision": m["revision"],
                            "quantization": "Q4_K_M",
                            "runtime": RUNTIME_VERSION,
                            "prompt_family": f"p13b_raw_{style}_{b_name}",
                            "prompt": usr_p,
                            "seed": used_seed,
                            "temperature": temp,
                            "top_p": top_p,
                            "lineage_group": tid,
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    existing[tid] = row

        raw_pool = sorted([r for r in existing.values() if r["authorship_category"] == "raw_ai" and r["word_count"] >= 55], key=lambda x: x["id"])
        for m_idx, (mid, n_para) in enumerate(para_plan):
            m = models[mid]
            needed = [i for i in range(n_para) if f"p13b_para_{mid}_{i+1:03d}" not in existing]
            if not needed:
                continue
            with LoopbackLlamaServer(Path(m["localPath"])) as srv:
                for i in needed:
                    tid = f"p13b_para_{mid}_{i+1:03d}"
                    src = raw_pool[(m_idx * 125 + i) % len(raw_pool)]
                    instr = [
                        "Rewrite this text in natural everyday phrasing while preserving every fact and approximate word count.",
                        "Paraphrase this passage using varied sentence rhythm without adding intro or commentary.",
                    ][i % 2]
                    res = _gen_with_retry(
                        srv, "Output only the rewritten prose.", f"{instr}\n\n{src['text']}",
                        base_seed=90000 + m_idx * 10000 + i, temp=0.75, top_p=0.92, max_tok=750,
                        min_w=35, max_w=900, model_id=mid, tid=tid, rej_fh=rej_fh,
                    )
                    if not res:
                        continue
                    txt, used_seed = res
                    row = {
                        "id": tid,
                        "text": txt,
                        "text_hash": _norm_hash(txt),
                        "authorship_category": "paraphrased_ai",
                        "writing_style": src["writing_style"],
                        "word_count": len(txt.split()),
                        "provenance": {
                            "generator": mid,
                            "model_repo": m["repo"],
                            "model_revision": m["revision"],
                            "quantization": "Q4_K_M",
                            "runtime": RUNTIME_VERSION,
                            "prompt_family": "p13b_paraphrase",
                            "transformation_instruction": instr,
                            "parent_id": src["id"],
                            "lineage_group": src["provenance"]["lineage_group"],
                            "seed": used_seed,
                            "temperature": 0.75,
                            "top_p": 0.92,
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    existing[tid] = row

    print("AI_NEW COMPLETE:", len(existing), dict(Counter(r["authorship_category"] for r in existing.values())), dict(Counter(r["provenance"]["generator"] for r in existing.values())), flush=True)


if __name__ == "__main__":
    main()
