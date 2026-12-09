"""Phase 13E.6B Resumable Public Collector for Independent Document-Only Holdout.

Strictly excludes ALL hashes, doc_ids, source_doc_ids, author_ids, and RAID prompts
from all 8 prior datasets:
release_holdout, phase12b_corpus, phase12f_holdout, phase13b, phase13c_splits,
phase13e_holdout, phase13e3_safety_dev, phase13e4_holdout, phase13e5_dialogue_dev.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from research.phase13e1.collect_phase13e_public import (
    _clean_text_basic,
    _collect_se_site,
    _fetch_json,
    _norm_hash,
)
from research.phase13e4.collect_phase13e4_public import _fetch_raid_strict

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
OUT_DIR = DATASETS_DIR / "phase13e6b_holdout"
OUT_HUMAN = OUT_DIR / "phase13e6b_human.jsonl"
OUT_RAID_AI = OUT_DIR / "phase13e6b_raid_ai.jsonl"
OUT_ASSIST_POOL = OUT_DIR / "phase13e6b_assist_source_pool.jsonl"


def _load_all_8_exclusions() -> tuple[set[str], set[str], set[str], set[str]]:
    seen_hashes: set[str] = set()
    excluded_authors: set[str] = set()
    excluded_docs: set[str] = set()
    excluded_prompts: set[str] = set()

    jsonl_paths = list(DATASETS_DIR.glob("*.jsonl"))
    for sub in (
        "phase12f_holdout",
        "phase13b",
        "phase13c_splits",
        "phase13e_holdout",
        "phase13e3_safety_dev",
        "phase13e4_holdout",
        "phase13e5_dialogue_dev",
    ):
        sd = DATASETS_DIR / sub
        if sd.exists():
            jsonl_paths.extend(sd.glob("*.jsonl"))

    for p in jsonl_paths:
        for line in p.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("text_hash"):
                seen_hashes.add(str(obj["text_hash"]))
            if obj.get("text"):
                seen_hashes.add(_norm_hash(str(obj["text"])))
            prov = obj.get("provenance") or {}
            for k in ("author_id", "human_author_id"):
                if prov.get(k):
                    excluded_authors.add(str(prov[k]))
            for k in ("doc_id", "source_doc_id", "human_source_doc_id", "ai_source_doc_id"):
                if prov.get(k):
                    excluded_docs.add(str(prov[k]))
            if prov.get("prompt"):
                excluded_prompts.add(_norm_hash(str(prov["prompt"])))
    return seen_hashes, excluded_authors, excluded_docs, excluded_prompts


def _fetch_dialogsum_split(split: str, target: int, seen_hashes: set[str], excluded_docs: set[str], start_offset: int = 0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = start_offset
    while len(out) < target and offset < start_offset + 2500:
        url = f"https://datasets-server.huggingface.co/rows?dataset=knkarthick%2Fdialogsum&config=default&split={split}&offset={offset}&length=100"
        try:
            data = _fetch_json(url)
        except Exception as exc:
            print(f"  [warn] dialogsum {split}@{offset}: {exc}", flush=True)
            time.sleep(1.5)
            offset += 100
            continue
        rows = data.get("rows") or []
        if not rows:
            break
        for item in rows:
            if len(out) >= target:
                break
            row = item["row"]
            did = f"dialogsum_{row['id']}"
            if did in excluded_docs:
                continue
            raw_dlg = str(row.get("dialogue") or "").replace("#Person1#:", "Person1:").replace("#Person2#:", "Person2:")
            txt = _clean_text_basic(raw_dlg)
            wc = len(txt.split())
            if wc < 55 or wc > 600:
                continue
            h = _norm_hash(txt)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            excluded_docs.add(did)
            out.append({
                "id": f"p13e6b_dlg_{split}_{row['id']}",
                "text": txt,
                "text_hash": h,
                "label": 0,
                "authorship_category": "human",
                "writing_style": "conversational",
                "safety_subgroup": "scripted_dialogue",
                "word_count": wc,
                "corpus_source": f"knkarthick_dialogsum_{split}",
                "provenance": {
                    "source": f"knkarthick/dialogsum:{split}",
                    "license": "CC-BY-NC-SA-4.0",
                    "doc_id": did,
                    "source_doc_id": did,
                    "author_id": f"dlg_{row['id']}",
                    "generator": "human",
                    "prior_exposure": "none",
                },
            })
        offset += 100
        time.sleep(0.15)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes, excluded_authors, excluded_docs, excluded_prompts = _load_all_8_exclusions()
    used_authors: Counter[str] = Counter()

    # Follow validation_protocol_13e6b.json requiredHumanDomains:
    # scripted_dialogue (>=100), natural_conversational (>=100), academic (>=250),
    # professional (>=200), personal (>=100), creative_and_technical (>=350)
    se_plan = [
        # natural_conversational (>=100)
        ("interpersonal", "conversational", 70),
        ("coffee", "conversational", 60),
        # personal (>=100)
        ("expatriates", "personal", 65),
        ("sustainability", "personal", 65),
        # academic (>=250)
        ("earthscience", "academic", 75),
        ("space", "academic", 75),
        ("datascience", "academic", 75),
        ("ai", "academic", 75),
        # professional (>=200)
        ("pm", "professional", 75),
        ("freelancing", "professional", 75),
        ("aviation", "professional", 75),
        # creative_and_technical (>=350)
        ("worldbuilding", "creative", 80),
        ("mythology", "creative", 80),
        ("woodworking", "technical", 75),
        ("robotics", "technical", 75),
        ("hamradio", "technical", 75),
        ("homebrew", "technical", 75),
    ]

    se_all: list[dict[str, Any]] = []
    for site, style, tgt in se_plan:
        got = _collect_se_site(site, style, tgt, seen_hashes, excluded_authors, excluded_docs, used_authors)
        for r in got:
            r["id"] = "p13e6b_" + r["id"].replace("p13e_", "")
        se_all.extend(got)
        print(f"13E6B SE {site} ({style}): +{len(got)} (se_total={len(se_all)})", flush=True)

    # Reserve last 110 SE records for ai_assisted_human source pool
    assist_pool = se_all[-110:]
    human_rows = se_all[:-110]

    # Add 110 scripted dialogues (from dialogsum test + validation splits)
    dlg_test = _fetch_dialogsum_split("test", 60, seen_hashes, excluded_docs, 0)
    dlg_val = _fetch_dialogsum_split("validation", 50, seen_hashes, excluded_docs, 0)
    human_rows.extend(dlg_test + dlg_val)
    print(f"13E6B Scripted Dialogues: +{len(dlg_test) + len(dlg_val)}", flush=True)

    # Top up with RAID human if < 1200 (using offsets >= 1200)
    style_map = {"abstracts": "academic", "news": "professional", "books": "creative"}
    need = max(0, 1200 - len(human_rows))
    if need > 0:
        for where_c, tgt, off in [
            ("\"model\"='human' AND \"attack\"='none' AND \"domain\"='abstracts'", min(100, need), 1200),
            ("\"model\"='human' AND \"attack\"='none' AND \"domain\"='news'", min(100, need), 1200),
            ("\"model\"='human' AND \"attack\"='none' AND \"domain\"='books'", min(100, need), 1200),
        ]:
            if len(human_rows) >= 1200:
                break
            got = _fetch_raid_strict(where_c, min(tgt, 1200 - len(human_rows)), off, seen_hashes, excluded_docs, excluded_prompts, is_human=True, style_map=style_map)
            human_rows.extend(got)
            print(f"13E6B RAID human: +{len(got)} (human_total={len(human_rows)})", flush=True)

    OUT_HUMAN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in human_rows) + "\n", encoding="utf-8")
    OUT_ASSIST_POOL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in assist_pool) + "\n", encoding="utf-8")

    # 400 Unfamiliar-generator RAID AI (offsets >= 8000, strictly unseen source_ids & prompts)
    raid_ai_rows: list[dict[str, Any]] = []
    for where_c, tgt, off in [
        ("\"model\"='gpt4' AND \"attack\"='none'", 80, 8000),
        ("\"model\"='gpt4' AND \"attack\"='paraphrase'", 40, 8000),
        ("\"model\"='chatgpt' AND \"attack\"='none'", 60, 8000),
        ("\"model\"='chatgpt' AND \"attack\"='paraphrase'", 40, 8000),
        ("\"model\"='gpt3' AND \"attack\"='none'", 45, 8000),
        ("\"model\"='mistral-chat' AND \"attack\"='none'", 45, 8000),
        ("\"model\"='mistral-chat' AND \"attack\"='paraphrase'", 30, 8000),
        ("\"model\"='cohere-chat' AND \"attack\"='none'", 30, 8000),
        ("\"model\"='mpt-chat' AND \"attack\"='none'", 30, 8000),
    ]:
        got = _fetch_raid_strict(where_c, tgt, off, seen_hashes, excluded_docs, excluded_prompts, is_human=False, style_map=style_map)
        raid_ai_rows.extend(got)
        print(f"13E6B RAID AI ({where_c}): +{len(got)}", flush=True)

    OUT_RAID_AI.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raid_ai_rows) + "\n", encoding="utf-8")
    print(f"13E6B PUBLIC COMPLETE: human={len(human_rows)}, raid_ai={len(raid_ai_rows)}, assist_pool={len(assist_pool)}", flush=True)


if __name__ == "__main__":
    main()
