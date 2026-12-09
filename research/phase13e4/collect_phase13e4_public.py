"""Phase 13E.4 Resumable Public Collector for Fresh Independent Validation Holdout.

Strictly excludes ALL hashes, doc_ids, source_doc_ids, author_ids, and RAID prompts
from: phase12b_corpus, release_holdout, phase12f_holdout, phase13b, phase13c_splits,
phase13e_holdout, phase13e3_safety_dev, and legacy splits.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase13e1.collect_phase13e_public import (
    _clean_text_basic,
    _collect_se_site,
    _fetch_json,
    _norm_hash,
)

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
OUT_DIR = DATASETS_DIR / "phase13e4_holdout"
OUT_HUMAN = OUT_DIR / "phase13e4_human.jsonl"
OUT_RAID_AI = OUT_DIR / "phase13e4_raid_ai.jsonl"
OUT_CONTROL_POOL = OUT_DIR / "phase13e4_control_pool.jsonl"


def _load_strict_exclusions() -> tuple[set[str], set[str], set[str], set[str]]:
    seen_hashes: set[str] = set()
    excluded_authors: set[str] = set()
    excluded_docs: set[str] = set()
    excluded_prompts: set[str] = set()

    jsonl_paths = list(DATASETS_DIR.glob("*.jsonl"))
    for sub in ("phase12f_holdout", "phase13b", "phase13c_splits", "phase13e_holdout", "phase13e3_safety_dev"):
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


def _fetch_raid_strict(
    where_clause: str,
    target: int,
    start_offset: int,
    seen_hashes: set[str],
    excluded_docs: set[str],
    excluded_prompts: set[str],
    *,
    is_human: bool,
    style_map: dict[str, str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = start_offset
    while len(out) < target and offset < start_offset + 4000:
        qs = urllib.parse.urlencode({
            "dataset": "liamdugan/raid",
            "config": "raid",
            "split": "train",
            "where": where_clause,
            "offset": offset,
            "length": 100,
        })
        url = f"https://datasets-server.huggingface.co/filter?{qs}"
        try:
            data = _fetch_json(url)
        except Exception as exc:
            print(f"  [warn] RAID {where_clause}@{offset}: {exc}", flush=True)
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
            src_id = str(row.get("source_id") or row.get("id") or "")
            if not src_id or src_id in excluded_docs:
                continue
            prompt_str = str(row.get("prompt") or "")
            prompt_h = _norm_hash(prompt_str) if prompt_str and prompt_str != "None" else ""
            if prompt_h and prompt_h in excluded_prompts:
                continue
            text = _clean_text_basic(str(row.get("generation") or ""))
            wc = len(text.split())
            if wc < 55 or wc > 750:
                continue
            h = _norm_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            excluded_docs.add(src_id)
            if prompt_h:
                excluded_prompts.add(prompt_h)
            domain = str(row.get("domain") or "general")
            model = str(row.get("model") or "unknown")
            attack = str(row.get("attack") or "none")
            cat = "human" if is_human else ("paraphrased_ai" if attack == "paraphrase" else "raw_ai")
            out.append({
                "id": f"p13e4_raid_{'h' if is_human else model}_{row['id'][:12]}",
                "text": text,
                "text_hash": h,
                "label": 0 if is_human else 1,
                "authorship_category": cat,
                "writing_style": style_map.get(domain, "general"),
                "word_count": wc,
                "corpus_source": f"raid_train_{domain}",
                "provenance": {
                    "source": f"liamdugan/raid:train:{domain}",
                    "license": "MIT",
                    "doc_id": str(row["id"]),
                    "source_doc_id": src_id,
                    "author_id": f"raid_src_{src_id}",
                    "generator": "human" if is_human else model,
                    "attack": attack,
                    "domain": domain,
                    "prompt": prompt_str if prompt_str != "None" else None,
                    "prior_exposure": "none",
                },
            })
        offset += 100
        time.sleep(0.15)
    return out


def _fetch_dialogsum_human(
    target: int,
    seen_hashes: set[str],
    excluded_docs: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = 3000
    while len(out) < target and offset < 9000:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset=knkarthick%2Fdialogsum&config=default&split=train&offset={offset}&length=100"
        )
        try:
            data = _fetch_json(url)
        except Exception as exc:
            print(f"  [warn] dialogsum@{offset}: {exc}", flush=True)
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
            text = _clean_text_basic(raw_dlg)
            wc = len(text.split())
            if wc < 55 or wc > 600:
                continue
            h = _norm_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            excluded_docs.add(did)
            out.append({
                "id": f"p13e4_dlg_{row['id']}",
                "text": text,
                "text_hash": h,
                "label": 0,
                "authorship_category": "human",
                "writing_style": "conversational",
                "safety_subgroup": "scripted_dialogue",
                "word_count": wc,
                "corpus_source": "knkarthick_dialogsum_train",
                "provenance": {
                    "source": "knkarthick/dialogsum:train",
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
    seen_hashes, excluded_authors, excluded_docs, excluded_prompts = _load_strict_exclusions()
    used_authors: Counter[str] = Counter()

    style_map = {
        "abstracts": "academic",
        "news": "professional",
        "books": "creative",
        "poetry": "creative",
    }

    human_rows: list[dict[str, Any]] = []
    # 1. 750 SE pre-2022 human across brand-new sites + 120 extra for control pool
    se_sites = [
        ("astronomy", "academic", 75),
        ("chess", "technical", 75),
        ("codereview", "technical", 75),
        ("crypto", "academic", 75),
        ("electronics", "technical", 75),
        ("gamedev", "creative", 75),
        ("linguistics", "academic", 75),
        ("mechanics", "technical", 75),
        ("movies", "opinion", 75),
        ("rpg", "creative", 75),
        ("security", "professional", 75),
        ("ux", "professional", 75),
    ]
    se_all: list[dict[str, Any]] = []
    for site, style, tgt in se_sites:
        got = _collect_se_site(site, style, tgt, seen_hashes, excluded_authors, excluded_docs, used_authors)
        for r in got:
            r["id"] = "p13e4_" + r["id"].replace("p13e_", "")
        se_all.extend(got)
        print(f"13E4 SE {site}: +{len(got)} (se_total={len(se_all)})", flush=True)

    human_rows.extend(se_all[:750])
    ctrl_human_pool = se_all[750:900]

    # 2. 350 RAID human (strictly unseen source_ids & offsets >= 3000)
    for where_c, tgt, off in [
        ("\"model\"='human' AND \"attack\"='none' AND \"domain\"='news'", 125, 3000),
        ("\"model\"='human' AND \"attack\"='none' AND \"domain\"='books'", 125, 3000),
        ("\"model\"='human' AND \"attack\"='none' AND \"domain\"='abstracts'", 100, 3000),
    ]:
        got = _fetch_raid_strict(where_c, tgt, off, seen_hashes, excluded_docs, excluded_prompts, is_human=True, style_map=style_map)
        human_rows.extend(got)
        print(f"13E4 RAID human ({where_c[:45]}): +{len(got)}", flush=True)

    # 3. 100 Scripted Dialogues (predefined safety subgroup)
    dlg_rows = _fetch_dialogsum_human(100, seen_hashes, excluded_docs)
    human_rows.extend(dlg_rows)
    print(f"13E4 Scripted Dialogues: +{len(dlg_rows)} (human_total={len(human_rows)})", flush=True)

    OUT_HUMAN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in human_rows) + "\n", encoding="utf-8")

    # 4. 400 Unfamiliar-generator RAID AI (strictly unseen source_ids & prompts, offsets >= 4000)
    raid_ai_rows: list[dict[str, Any]] = []
    for where_c, tgt, off in [
        ("\"model\"='gpt4' AND \"attack\"='none'", 80, 4000),
        ("\"model\"='gpt4' AND \"attack\"='paraphrase'", 40, 4000),
        ("\"model\"='chatgpt' AND \"attack\"='none'", 60, 4000),
        ("\"model\"='chatgpt' AND \"attack\"='paraphrase'", 40, 4000),
        ("\"model\"='gpt3' AND \"attack\"='none'", 45, 4000),
        ("\"model\"='mistral-chat' AND \"attack\"='none'", 45, 4000),
        ("\"model\"='mistral-chat' AND \"attack\"='paraphrase'", 30, 4000),
        ("\"model\"='cohere-chat' AND \"attack\"='none'", 30, 4000),
        ("\"model\"='mpt-chat' AND \"attack\"='none'", 30, 4000),
    ]:
        got = _fetch_raid_strict(where_c, tgt, off, seen_hashes, excluded_docs, excluded_prompts, is_human=False, style_map=style_map)
        raid_ai_rows.extend(got)
        print(f"13E4 RAID AI ({where_c}): +{len(got)}", flush=True)

    OUT_RAID_AI.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raid_ai_rows) + "\n", encoding="utf-8")

    # 5. Control AI pool (100 unseen RAID AI for mixed_authorship)
    ctrl_ai_pool: list[dict[str, Any]] = []
    for where_c, tgt, off in [
        ("\"model\"='gpt4' AND \"attack\"='none'", 50, 6000),
        ("\"model\"='mistral-chat' AND \"attack\"='none'", 50, 6000),
    ]:
        got = _fetch_raid_strict(where_c, tgt, off, seen_hashes, excluded_docs, excluded_prompts, is_human=False, style_map=style_map)
        for r in got:
            r["pool_role"] = "control_ai_source"
        ctrl_ai_pool.extend(got)

    for r in ctrl_human_pool:
        r["pool_role"] = "control_human_source"

    OUT_CONTROL_POOL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in (ctrl_human_pool + ctrl_ai_pool)) + "\n", encoding="utf-8")
    print(f"13E4 PUBLIC COLLECTION COMPLETE: human={len(human_rows)}, raid_ai={len(raid_ai_rows)}, ctrl_h={len(ctrl_human_pool)}, ctrl_a={len(ctrl_ai_pool)}", flush=True)


if __name__ == "__main__":
    main()
