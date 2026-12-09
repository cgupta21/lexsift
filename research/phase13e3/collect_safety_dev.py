"""Phase 13E.3 Targeted Safety-Development Corpus Collector.

Collects strictly disjoint development-only data (NEVER touching locked holdouts for selection):
- 600 pre-2022 human samples from brand-new StackExchange sites (CC-BY-SA-4.0)
- 200 AI samples from liamdugan/raid (MIT) at disjoint offsets/doc_ids
- 40 mixed_authorship dev controls from separate unused human/AI pool
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
from collections import Counter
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
OUT_DIR = DATASETS_DIR / "phase13e3_safety_dev"
OUT_HUMAN = OUT_DIR / "safety_dev_human.jsonl"
OUT_AI = OUT_DIR / "safety_dev_ai.jsonl"
OUT_MIXED = OUT_DIR / "safety_dev_mixed.jsonl"


def _load_all_exclusions_including_13e() -> tuple[set[str], set[str], set[str]]:
    seen_hashes: set[str] = set()
    excluded_authors: set[str] = set()
    excluded_docs: set[str] = set()

    jsonl_paths = list(DATASETS_DIR.glob("*.jsonl"))
    for sub in ("phase12f_holdout", "phase13b", "phase13c_splits", "phase13e_holdout"):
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
    return seen_hashes, excluded_authors, excluded_docs


def _fetch_raid_offset(
    where_clause: str,
    target: int,
    start_offset: int,
    seen_hashes: set[str],
    excluded_docs: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = start_offset
    while len(out) < target and offset < start_offset + 2500:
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
            text = _clean_text_basic(str(row.get("generation") or ""))
            wc = len(text.split())
            if wc < 55 or wc > 750:
                continue
            h = _norm_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            excluded_docs.add(src_id)
            model = str(row.get("model") or "unknown")
            attack = str(row.get("attack") or "none")
            out.append({
                "id": f"sdev_raid_{model}_{row['id'][:12]}",
                "text": text,
                "text_hash": h,
                "label": 1,
                "authorship_category": "paraphrased_ai" if attack == "paraphrase" else "raw_ai",
                "writing_style": str(row.get("domain") or "general"),
                "word_count": wc,
                "provenance": {
                    "source": f"liamdugan/raid:train:{row.get('domain')}",
                    "doc_id": str(row["id"]),
                    "source_doc_id": src_id,
                    "generator": model,
                    "attack": attack,
                },
            })
        offset += 100
        time.sleep(0.15)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes, excluded_authors, excluded_docs = _load_all_exclusions_including_13e()
    used_authors: Counter[str] = Counter()

    # 1. Collect 640 pre-2022 human samples (600 for safety-dev + 40 for mixed controls)
    se_sites = [
        ("music", "opinion", 65),
        ("outdoors", "personal", 65),
        ("literature", "creative", 65),
        ("law", "professional", 65),
        ("economics", "academic", 65),
        ("physics", "academic", 65),
        ("biology", "academic", 65),
        ("unix", "technical", 65),
        ("tex", "technical", 65),
        ("askubuntu", "informal", 65),
    ]
    all_human: list[dict[str, Any]] = []
    for site, style, tgt in se_sites:
        got = _collect_se_site(site, style, tgt, seen_hashes, excluded_authors, excluded_docs, used_authors)
        for r in got:
            r["id"] = "sdev_" + r["id"]
        all_human.extend(got)
        print(f"Safety-dev SE {site}: +{len(got)} (total={len(all_human)})", flush=True)

    human_main = all_human[:600]
    human_mix_pool = all_human[600:640]
    OUT_HUMAN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in human_main) + "\n", encoding="utf-8")

    # 2. Collect 240 AI samples (200 for safety-dev + 40 for mixed controls)
    ai_specs = [
        ("\"model\"='gpt4' AND \"attack\"='none'", 60, 2000),
        ("\"model\"='chatgpt' AND \"attack\"='none'", 60, 2000),
        ("\"model\"='mistral-chat' AND \"attack\"='none'", 60, 2000),
        ("\"model\"='gpt4' AND \"attack\"='paraphrase'", 60, 2000),
    ]
    all_ai: list[dict[str, Any]] = []
    for where_c, tgt, off in ai_specs:
        got = _fetch_raid_offset(where_c, tgt, off, seen_hashes, excluded_docs)
        all_ai.extend(got)
        print(f"Safety-dev RAID {where_c}: +{len(got)}", flush=True)

    ai_main = all_ai[:200]
    ai_mix_pool = all_ai[200:240]
    OUT_AI.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ai_main) + "\n", encoding="utf-8")

    # 3. Construct 40 mixed_authorship safety-dev controls
    mixed_rows: list[dict[str, Any]] = []
    for i in range(min(40, len(human_mix_pool), len(ai_mix_pool))):
        h_src = human_mix_pool[i]
        a_src = ai_mix_pool[i]
        h_paras = [p.strip() for p in h_src["text"].split("\n\n") if len(p.split()) >= 25]
        a_paras = [p.strip() for p in a_src["text"].split("\n\n") if len(p.split()) >= 25]
        h_seg = h_paras[0] if h_paras else h_src["text"]
        a_seg = a_paras[0] if a_paras else a_src["text"]
        segs = [("human", h_seg), ("ai", a_seg)] if i % 2 == 0 else [("ai", a_seg), ("human", h_seg)]
        full_text = ""
        bounds = []
        for idx_s, (lbl, seg_txt) in enumerate(segs):
            if idx_s > 0:
                full_text += "\n\n"
            st = len(full_text)
            full_text += seg_txt
            en = len(full_text)
            bounds.append({"authorship_label": lbl, "start_char": st, "end_char": en})
        mixed_rows.append({
            "id": f"sdev_mixed_{i:03d}",
            "text": full_text,
            "text_hash": _norm_hash(full_text),
            "authorship_category": "mixed_authorship",
            "word_count": len(full_text.split()),
            "passageBoundaries": bounds,
        })
    OUT_MIXED.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mixed_rows) + "\n", encoding="utf-8")

    print(f"SAFETY-DEV COMPLETE: human={len(human_main)}, ai={len(ai_main)}, mixed={len(mixed_rows)}", flush=True)


if __name__ == "__main__":
    main()
