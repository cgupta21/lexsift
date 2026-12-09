"""Phase 13E.1 resumable local CUDA generator for:
1. 200 brand-new Qwen3-4B & Llama-3.2-3B raw + paraphrased AI samples (disjoint prompt families/configs)
2. 100 controlled AI-assisted human samples (20 each across 5 edit levels)
3. 100 mixed-authorship samples with exact character-level passage_boundaries

Reuses existing LoopbackLlamaServer and GGUF models; never uses detector scores.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase12f1c.pilot_and_generate import (
    SETUP_MANIFEST,
    LoopbackLlamaServer,
    _check_eligibility,
    _clean_response,
    _norm_hash,
)

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "research" / "datasets" / "phase13e_holdout"
OUT_LOCAL_AI = OUT_DIR / "phase13e_local_ai.jsonl"
OUT_AI_ASSISTED = OUT_DIR / "phase13e_ai_assisted.jsonl"
OUT_MIXED = OUT_DIR / "phase13e_mixed.jsonl"
CONTROL_POOL_PATH = OUT_DIR / "phase13e_control_source_pool.jsonl"
REJ_PATH = ROOT / "research" / "results" / "phase13e1" / "rejected_local_samples.jsonl"

P13E_STYLES = [
    "informal",
    "conversational",
    "creative",
    "personal",
    "technical",
    "professional",
    "opinion",
    "academic",
]

P13E_TOPICS = [
    "calibrating a mechanical espresso grinder for light-roast beans",
    "why neighborhood book-swap boxes succeed in some blocks and stall in others",
    "building a cedar cold-frame box for early spring greens",
    "comparing wool and synthetic base layers on windy ridge hikes",
    "troubleshooting hum and ground loops in a home turntable setup",
    "what changes when a small town replaces four-way stops with roundabouts",
    "keeping sourdough starter predictable during humid summer weeks",
    "designing an offline-first field notebook for weekend birding",
    "why older public libraries still anchor downtown foot traffic",
    "restoring oxidized aluminum trim on a vintage camper trailer",
    "managing battery thermal limits during winter commuter cycling",
    "lessons from running a community repair cafe once a month",
    "how acoustic guitars respond to seasonal indoor humidity swings",
    "structuring post-incident reviews without turning them into blame sessions",
    "choosing native groundcovers to replace a steep patch of turfgrass",
    "why paper transit maps remain useful even with live arrival apps",
    "debugging color shifts between matte photo prints and laptop screens",
    "organizing shared workshop tools for four weekend woodworkers",
]

P13E_TONES = ["reflective", "measured", "observational", "candid", "analytical", "vivid"]

LENGTH_SPECS = [
    ("50-99w", 55, 95, 170),
    ("100-149w", 100, 145, 250),
    ("150-299w", 160, 260, 440),
    ("300-650w", 310, 500, 840),
]

EDIT_LEVELS = [
    (
        "grammar_correction",
        "Fix only clear grammatical errors (subject-verb agreement, tense, articles, prepositions) in the text below. Keep the original phrasing, vocabulary, and sentence structure intact. Return only the edited text.",
    ),
    (
        "spelling_correction",
        "Fix only spelling, capitalization, and punctuation typos in the text below. Do not rephrase sentences or change word choice. Return only the edited text.",
    ),
    (
        "light_proofreading",
        "Lightly proofread the text below for punctuation, flow, and minor clarity fixes while preserving the author's voice, tone, and sentence structure. Return only the edited text.",
    ),
    (
        "stylistic_editing",
        "Perform stylistic editing on the text below to improve polish, rhythm, and word choice while keeping the original ideas and paragraph structure. Return only the edited text.",
    ),
    (
        "substantial_rewriting",
        "Substantially rewrite and reorganize the draft below for publication-quality clarity and flow while preserving the core factual points. Return only the rewritten text.",
    ),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _gen_retry(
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
    for attempt in range(5):
        seed = base_seed + attempt * 17389
        try:
            raw = srv.chat(sys_p, usr_p, seed=seed, temp=temp, top_p=top_p, max_tokens=max_tok)
        except Exception as exc:
            rej_fh.write(json.dumps({"id": tid, "model": model_id, "seed": seed, "reason": f"err:{exc}"}) + "\n")
            rej_fh.flush()
            continue
        txt = _clean_response(raw)
        ok, reason = _check_eligibility(txt, min_w, max_w)
        if ok:
            return txt, seed
        rej_fh.write(json.dumps({"id": tid, "model": model_id, "seed": seed, "reason": reason}) + "\n")
        rej_fh.flush()
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REJ_PATH.parent.mkdir(parents=True, exist_ok=True)

    local_ai_rows = _load_jsonl(OUT_LOCAL_AI)
    assisted_rows = _load_jsonl(OUT_AI_ASSISTED)
    mixed_rows = _load_jsonl(OUT_MIXED)
    pool_rows = _load_jsonl(CONTROL_POOL_PATH)

    done_ids = {r["id"] for r in local_ai_rows} | {r["id"] for r in assisted_rows}
    seen_hashes = {r["text_hash"] for r in local_ai_rows}

    human_pool = [r for r in pool_rows if r.get("pool_role") == "control_human_source"]
    ai_pool = [r for r in pool_rows if r.get("pool_role") == "control_ai_source"]

    # Build tasks for 200 local AI (100 Qwen3, 100 Llama-3.2; 70 raw + 30 paraphrased each)
    ai_tasks: list[dict[str, Any]] = []
    for m_idx, model_key in enumerate(["qwen3_4b_instruct_2507", "llama32_3b_instruct"]):
        for i in range(100):
            tid = f"p13e_loc_{model_key[:5]}_{i:03d}"
            if tid in done_ids:
                continue
            style = P13E_STYLES[i % len(P13E_STYLES)]
            topic = P13E_TOPICS[(i * 5 + m_idx * 7) % len(P13E_TOPICS)]
            tone = P13E_TONES[(i + m_idx * 3) % len(P13E_TONES)]
            lb, min_w, max_w, max_tok = LENGTH_SPECS[i % len(LENGTH_SPECS)]
            is_para = i >= 70
            ai_tasks.append({
                "id": tid,
                "model_key": model_key,
                "style": style,
                "topic": topic,
                "tone": tone,
                "length_bucket": lb,
                "min_w": min_w,
                "max_w": max_w,
                "max_tok": max_tok,
                "is_para": is_para,
                "seed": 910000 + m_idx * 50000 + i * 31,
                "temp": 0.72 + (i % 5) * 0.04,
                "top_p": 0.88 + (i % 3) * 0.03,
            })

    # Build tasks for 100 AI-assisted human (20 per edit level, split 50 Qwen3 / 50 Llama-3.2)
    assist_tasks: list[dict[str, Any]] = []
    for i in range(100):
        tid = f"p13e_assist_{i:03d}"
        if tid in done_ids:
            continue
        if i >= len(human_pool):
            break
        edit_level, instr = EDIT_LEVELS[i % len(EDIT_LEVELS)]
        model_key = "qwen3_4b_instruct_2507" if (i % 2 == 0) else "llama32_3b_instruct"
        src = human_pool[i]
        wc = max(45, len(src["text"].split()))
        assist_tasks.append({
            "id": tid,
            "model_key": model_key,
            "edit_level": edit_level,
            "instruction": instr,
            "src": src,
            "min_w": max(35, int(wc * 0.55)),
            "max_w": min(850, int(wc * 1.65) + 40),
            "max_tok": min(1100, int(wc * 2.1) + 80),
            "seed": 960000 + i * 29,
        })

    models_cfg = {m["id"]: m for m in json.loads(SETUP_MANIFEST.read_text("utf-8"))["models"]}
    with REJ_PATH.open("a", encoding="utf-8") as rej_fh:
        for model_key in ("qwen3_4b_instruct_2507", "llama32_3b_instruct"):
            m_ai = [t for t in ai_tasks if t["model_key"] == model_key]
            m_as = [t for t in assist_tasks if t["model_key"] == model_key]
            if not m_ai and not m_as:
                continue
            print(f"Starting {model_key}: ai={len(m_ai)}, assist={len(m_as)}", flush=True)
            with LoopbackLlamaServer(Path(models_cfg[model_key]["localPath"])) as srv:
                for t in m_ai:
                    sys_p = "You are a careful writer producing original, natural prose. Output only the requested text with no preamble."
                    usr_p = (
                        f"Write a {t['style']} piece in a {t['tone']} tone about {t['topic']}. "
                        f"Keep the length between {t['min_w']} and {t['max_w']} words."
                    )
                    res = _gen_retry(
                        srv, sys_p, usr_p,
                        base_seed=t["seed"], temp=t["temp"], top_p=t["top_p"],
                        max_tok=t["max_tok"], min_w=t["min_w"], max_w=t["max_w"],
                        model_id=model_key, tid=t["id"], rej_fh=rej_fh,
                    )
                    if res is None:
                        continue
                    txt, used_seed = res
                    cat = "raw_ai"
                    if t["is_para"]:
                        p_usr = (
                            f"Paraphrase the following text in fresh wording while keeping the same ideas and "
                            f"staying between {t['min_w']} and {t['max_w']} words:\n\n{txt}"
                        )
                        p_res = _gen_retry(
                            srv, sys_p, p_usr,
                            base_seed=t["seed"] + 777, temp=0.80, top_p=0.92,
                            max_tok=t["max_tok"], min_w=t["min_w"], max_w=t["max_w"],
                            model_id=model_key, tid=t["id"] + "_para", rej_fh=rej_fh,
                        )
                        if p_res is None:
                            continue
                        txt, used_seed = p_res
                        cat = "paraphrased_ai"
                    h = _norm_hash(txt)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    row = {
                        "id": t["id"],
                        "text": txt,
                        "text_hash": h,
                        "label": 1,
                        "authorship_category": cat,
                        "writing_style": t["style"],
                        "word_count": len(txt.split()),
                        "length_bucket": t["length_bucket"],
                        "corpus_source": f"p13e_local_{model_key}",
                        "provenance": {
                            "generator": model_key,
                            "prompt_family": f"p13e_{cat}_{t['style']}_{t['length_bucket']}",
                            "seed": used_seed,
                            "temperature": round(t["temp"], 3),
                            "top_p": round(t["top_p"], 3),
                            "lineage_group": f"p13e_loc_{model_key}_{t['id']}",
                            "prior_exposure": "none",
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    _append_jsonl(OUT_LOCAL_AI, row)
                    local_ai_rows.append(row)

                for t in m_as:
                    src = t["src"]
                    sys_p = "You are a precise text editor. Follow the editing instruction exactly and output only the edited text."
                    usr_p = f"{t['instruction']}\n\n{src['text']}"
                    res = _gen_retry(
                        srv, sys_p, usr_p,
                        base_seed=t["seed"], temp=0.35, top_p=0.90,
                        max_tok=t["max_tok"], min_w=t["min_w"], max_w=t["max_w"],
                        model_id=model_key, tid=t["id"], rej_fh=rej_fh,
                    )
                    if res is None:
                        continue
                    edited_txt, used_seed = res
                    row = {
                        "id": t["id"],
                        "text": edited_txt,
                        "text_hash": _norm_hash(edited_txt),
                        "authorship_category": "ai_assisted_human",
                        "edit_level": t["edit_level"],
                        "transformation_instruction": t["instruction"],
                        "original_human_text": src["text"],
                        "writing_style": src.get("writing_style", "general"),
                        "word_count": len(edited_txt.split()),
                        "corpus_source": "p13e_controlled_ai_assisted",
                        "provenance": {
                            "source": src["provenance"]["source"],
                            "source_doc_id": src["provenance"]["doc_id"],
                            "author_id": src["provenance"]["author_id"],
                            "generator": model_key,
                            "edit_level": t["edit_level"],
                            "seed": used_seed,
                            "lineage_group": f"p13e_assist_{src['provenance']['doc_id']}",
                            "prior_exposure": "none",
                        },
                    }
                    _append_jsonl(OUT_AI_ASSISTED, row)
                    assisted_rows.append(row)

    # 3. Construct 100 mixed_authorship samples from unused human_pool[100:] + ai_pool
    if len(mixed_rows) < 100:
        unused_human = human_pool[100:]
        # If unused_human < 100, we can split multi-paragraph human/AI docs or reuse disjoint segments from unused_human
        rng = random.Random(20261208)
        for i in range(len(mixed_rows), 100):
            if not unused_human or not ai_pool:
                break
            h_src = unused_human[i % len(unused_human)]
            a_src = ai_pool[i % len(ai_pool)]
            h_paras = [p.strip() for p in h_src["text"].split("\n\n") if len(p.split()) >= 25]
            a_paras = [p.strip() for p in a_src["text"].split("\n\n") if len(p.split()) >= 25]
            h_seg = h_paras[0] if h_paras else h_src["text"]
            a_seg = a_paras[0] if a_paras else a_src["text"]

            # Alternate patterns: H-A, A-H, H-A-H (if >=2 h_paras), A-H-A (if >=2 a_paras)
            pattern = i % 4
            segs: list[tuple[str, str]] = []
            if pattern == 0:
                segs = [("Human-like", h_seg), ("AI-like", a_seg)]
            elif pattern == 1:
                segs = [("AI-like", a_seg), ("Human-like", h_seg)]
            elif pattern == 2 and len(h_paras) >= 2:
                segs = [("Human-like", h_paras[0]), ("AI-like", a_seg), ("Human-like", h_paras[1])]
            elif pattern == 3 and len(a_paras) >= 2:
                segs = [("AI-like", a_paras[0]), ("Human-like", h_seg), ("AI-like", a_paras[1])]
            else:
                segs = [("Human-like", h_seg), ("AI-like", a_seg)]

            full_text = ""
            boundaries = []
            for idx_s, (lbl, seg_txt) in enumerate(segs):
                if idx_s > 0:
                    full_text += "\n\n"
                start = len(full_text)
                full_text += seg_txt
                end = len(full_text)
                boundaries.append({"startOffset": start, "endOffset": end, "label": lbl})

            row = {
                "id": f"p13e_mixed_{i:03d}",
                "text": full_text,
                "text_hash": _norm_hash(full_text),
                "authorship_category": "mixed_authorship",
                "writing_style": h_src.get("writing_style", "general"),
                "word_count": len(full_text.split()),
                "corpus_source": "p13e_mixed_constructed",
                "passage_boundaries": boundaries,
                "provenance": {
                    "human_source_doc_id": h_src["provenance"]["doc_id"],
                    "human_author_id": h_src["provenance"]["author_id"],
                    "ai_source_doc_id": a_src["provenance"]["doc_id"],
                    "ai_generator": a_src["provenance"]["generator"],
                    "lineage_group": f"p13e_mixed_{i:03d}",
                    "prior_exposure": "none",
                },
            }
            _append_jsonl(OUT_MIXED, row)
            mixed_rows.append(row)

    print(
        f"LOCAL GENERATION COMPLETE: local_ai={len(local_ai_rows)}, ai_assisted={len(assisted_rows)}, mixed={len(mixed_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
