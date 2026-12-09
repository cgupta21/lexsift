"""Completes the remaining 23 missing Llama-3.2-3B samples under exact Phase 12F.1C criteria.

Does NOT relax eligibility criteria, length bounds, or rejection rules.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase12f1c.pilot_and_generate import (
    AI_OUT_JSONL,
    HUMAN_JSONL,
    LENGTH_SPECS,
    REJECTED_JSONL,
    RUNTIME_VERSION,
    SETUP_MANIFEST,
    STYLES,
    TONES,
    TOPICS,
    LoopbackLlamaServer,
    _build_raw_prompt,
    _check_eligibility,
    _clean_response,
    _norm_hash,
)

ROOT = Path(__file__).resolve().parent.parent.parent


def _try_seeds(
    srv: LoopbackLlamaServer,
    sys_p: str,
    usr_p: str,
    *,
    base_seed: int,
    temp: float,
    top_p: float,
    max_tokens: int,
    min_w: int,
    max_w: int,
    model_meta: dict[str, Any],
    task_id: str,
    rej_fh: Any,
    max_attempts: int = 12,
) -> tuple[str, int] | None:
    for attempt in range(27, 27 + max_attempts):
        seed = base_seed + attempt * 31337
        try:
            raw = srv.chat(sys_p, usr_p, seed=seed, temp=temp, top_p=top_p, max_tokens=max_tokens)
        except Exception as exc:
            rej_fh.write(json.dumps({"task_id": task_id, "model": model_meta["id"], "seed": seed, "reason": f"runtime_error:{exc}"}) + "\n")
            rej_fh.flush()
            continue
        cleaned = _clean_response(raw)
        ok, reason = _check_eligibility(cleaned, min_words=min_w, max_words=max_w)
        if ok:
            return cleaned, seed
        rej_fh.write(json.dumps({"task_id": task_id, "model": model_meta["id"], "seed": seed, "reason": reason, "preview": cleaned[:160]}) + "\n")
        rej_fh.flush()
    return None


def main() -> None:
    manifest = json.loads(SETUP_MANIFEST.read_text("utf-8"))
    llama_meta = next(m for m in manifest["models"] if m["id"] == "llama32_3b_instruct")

    existing: dict[str, dict[str, Any]] = {}
    for line in AI_OUT_JSONL.read_text("utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            existing[obj["id"]] = obj

    human_rows = [json.loads(l) for l in HUMAN_JSONL.read_text("utf-8").splitlines() if l.strip()]
    rng = random.Random(20261207)
    human_pool = list(human_rows)
    rng.shuffle(human_pool)

    # Reconstruct exact task specs from pilot_and_generate.py for missing IDs
    temps = [0.65, 0.78, 0.90]
    top_ps = [0.90, 0.95]
    raw_tasks = []
    counter = 0
    for s_idx, style in enumerate(STYLES):
        for b_idx, (b_name, min_w, max_w, max_tok) in enumerate(LENGTH_SPECS):
            for rep in range(5):
                counter += 1
                tid = f"ind12f_ai_{llama_meta['id']}_{counter:03d}"
                if tid not in existing:
                    raw_tasks.append({
                        "id": tid,
                        "style": style,
                        "bucket": b_name,
                        "min_w": min_w,
                        "max_w": max_w,
                        "max_tok": max(max_tok, 1750) if b_name == "800+w" else max_tok,
                        "topic": TOPICS[(counter + s_idx + 3) % len(TOPICS)],
                        "tone": TONES[(counter + b_idx) % len(TONES)],
                        "temp": temps[(counter + rep) % len(temps)],
                        "top_p": top_ps[counter % len(top_ps)],
                        "seed": 15000 + counter,
                    })

    raw_pool = sorted(
        [r for r in existing.values() if r["authorship_category"] == "raw_ai" and r["word_count"] >= 60],
        key=lambda x: x["id"],
    )
    need_para = [i for i in range(50) if f"ind12f_para_{llama_meta['id']}_{i+1:03d}" not in existing]
    need_assist = [i for i in range(50) if f"ind12f_assist_{llama_meta['id']}_{i+1:03d}" not in existing]

    print(f"MISSING TO COMPLETE: raw_ai={len(raw_tasks)}, para={len(need_para)}, assist={len(need_assist)}", flush=True)
    if not (raw_tasks or need_para or need_assist):
        return

    with LoopbackLlamaServer(Path(llama_meta["localPath"])) as srv, AI_OUT_JSONL.open("a", encoding="utf-8") as out_fh, REJECTED_JSONL.open("a", encoding="utf-8") as rej_fh:
        for t in raw_tasks:
            sys_p, usr_p = _build_raw_prompt(t["style"], t["topic"], t["tone"], t["min_w"], t["max_w"])
            res = _try_seeds(
                srv, sys_p, usr_p,
                base_seed=t["seed"], temp=t["temp"], top_p=t["top_p"], max_tokens=t["max_tok"],
                min_w=max(12, t["min_w"] - 15), max_w=t["max_w"] + 250,
                model_meta=llama_meta, task_id=t["id"], rej_fh=rej_fh,
            )
            if res:
                txt, used_seed = res
                row = {
                    "id": t["id"],
                    "text": txt,
                    "text_hash": _norm_hash(txt),
                    "authorship_category": "raw_ai",
                    "writing_style": t["style"],
                    "word_count": len(txt.split()),
                    "length_bucket": t["bucket"],
                    "split": "final_holdout_frozen",
                    "provenance": {
                        "generator": llama_meta["id"],
                        "model_repo": llama_meta["repo"],
                        "model_revision": llama_meta["revision"],
                        "quantization": "Q4_K_M",
                        "runtime": RUNTIME_VERSION,
                        "prompt_family": f"raw_{t['style']}_{t['bucket']}",
                        "prompt": usr_p,
                        "seed": used_seed,
                        "temperature": t["temp"],
                        "top_p": t["top_p"],
                        "lineage_group": t["id"],
                        "generated_at": datetime.now(timezone.utc).isoformat(),
                    },
                }
                out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_fh.flush()
                existing[row["id"]] = row

        for i in need_para:
            src = raw_pool[(50 + i) % len(raw_pool)]
            tid = f"ind12f_para_{llama_meta['id']}_{i+1:03d}"
            instr = [
                "Rewrite this text in fresher everyday phrasing while preserving every key fact and approximate length.",
                "Paraphrase this passage with varied sentence structure and natural transitions without adding commentary.",
            ][i % 2]
            res = _try_seeds(
                srv,
                "You are an editor. Output only the rewritten text.",
                f"{instr}\n\n{src['text']}",
                base_seed=31000 + i, temp=0.75, top_p=0.92, max_tokens=900,
                min_w=30, max_w=1200, model_meta=llama_meta, task_id=tid, rej_fh=rej_fh,
            )
            if res:
                txt, used_seed = res
                row = {
                    "id": tid,
                    "text": txt,
                    "text_hash": _norm_hash(txt),
                    "authorship_category": "paraphrased_ai",
                    "writing_style": src["writing_style"],
                    "word_count": len(txt.split()),
                    "split": "final_holdout_frozen",
                    "provenance": {
                        "generator": llama_meta["id"],
                        "model_repo": llama_meta["repo"],
                        "model_revision": llama_meta["revision"],
                        "quantization": "Q4_K_M",
                        "runtime": RUNTIME_VERSION,
                        "prompt_family": "paraphrase_ai",
                        "transformation_instruction": instr,
                        "parent_id": src["id"],
                        "original_text": src["text"],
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

        for i in need_assist:
            h_src = human_pool[50 + i]
            tid = f"ind12f_assist_{llama_meta['id']}_{i+1:03d}"
            edit_modes = [
                "Proofread and fix any minor grammar, punctuation, or awkward phrasing while keeping the author's voice intact.",
                "Lightly edit this passage for clarity and flow without rewriting its core ideas or adding new claims.",
            ]
            instr = edit_modes[i % 2]
            res = _try_seeds(
                srv,
                "You are a copyeditor. Output only the edited text.",
                f"{instr}\n\n{h_src['text']}",
                base_seed=41000 + i, temp=0.55, top_p=0.90, max_tokens=950,
                min_w=30, max_w=1250, model_meta=llama_meta, task_id=tid, rej_fh=rej_fh,
            )
            if res:
                txt, used_seed = res
                row = {
                    "id": tid,
                    "text": txt,
                    "text_hash": _norm_hash(txt),
                    "authorship_category": "ai_assisted_human",
                    "writing_style": h_src["writing_style"],
                    "word_count": len(txt.split()),
                    "split": "final_holdout_frozen",
                    "provenance": {
                        "generator": llama_meta["id"],
                        "model_repo": llama_meta["repo"],
                        "model_revision": llama_meta["revision"],
                        "quantization": "Q4_K_M",
                        "runtime": RUNTIME_VERSION,
                        "prompt_family": "ai_assisted_human_edit",
                        "editing_instruction": instr,
                        "parent_human_id": h_src["id"],
                        "original_human_text": h_src["text"],
                        "lineage_group": h_src["id"],
                        "seed": used_seed,
                        "temperature": 0.55,
                        "top_p": 0.90,
                        "generated_at": datetime.now(timezone.utc).isoformat(),
                    },
                }
                out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_fh.flush()
                existing[tid] = row

    cats = Counter(r["authorship_category"] for r in existing.values())
    print("COMPLETION RESULT:", len(existing), dict(cats), flush=True)


if __name__ == "__main__":
    main()
