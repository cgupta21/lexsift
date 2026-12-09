"""Phase 13E.1 resumable collector for independent human & unfamiliar-generator AI holdout.

Sources:
- liamdugan/raid (MIT license) via HuggingFace Datasets Server API:
  * 600 human samples across diverse domains (abstracts, news, books, wiki, reddit, reviews, recipes, poetry)
  * 400 unfamiliar-generator AI samples (gpt4, chatgpt, gpt3, mistral-chat, cohere-chat, mpt-chat, llama-chat)
    across raw ('none') and paraphrased ('paraphrase') attacks
  * + 100 extra human & 100 extra AI samples reserved exclusively for mixed_authorship / ai_assisted_human construction
- StackExchange API (CC-BY-SA-4.0, pre-2022 creation_date <= 2021-12-31) from brand-new sites:
  * 600 human samples + 100 extra human samples reserved for ai_assisted_human controls

Strictly excludes all hashes, author_ids, and doc_ids from all prior datasets.
Never selects or rejects samples using detector scores.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
OUT_DIR = DATASETS_DIR / "phase13e_holdout"
OUT_HUMAN = OUT_DIR / "phase13e_human.jsonl"
OUT_RAID_AI = OUT_DIR / "phase13e_raid_ai.jsonl"
OUT_CONTROL_POOL = OUT_DIR / "phase13e_control_source_pool.jsonl"

USER_AGENT = "LexsiftPhase13ECurator/1.0 (https://github.com/cgupta21/Lexsift)"


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).strip().lower().encode("utf-8")).hexdigest()


def _clean_text_basic(text: str) -> str:
    paras = [" ".join(p.split()).strip() for p in re.split(r"\n\s*\n+", text.replace("\r\n", "\n")) if p.strip()]
    return "\n\n".join(paras)


def _strip_html(raw: str) -> str:
    t = re.sub(r"<pre[^>]*>.*?</pre>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<code[^>]*>.*?</code>", " ", t, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"</p\s*>", "\n\n", t, flags=re.IGNORECASE)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.IGNORECASE)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    return _clean_text_basic(t)


def _load_all_exclusions() -> tuple[set[str], set[str], set[str]]:
    seen_hashes: set[str] = set()
    excluded_authors: set[str] = set()
    excluded_docs: set[str] = set()

    jsonl_paths = list(DATASETS_DIR.glob("*.jsonl"))
    for sub in ("phase12f_holdout", "phase13b", "phase13c_splits"):
        sub_dir = DATASETS_DIR / sub
        if sub_dir.exists():
            jsonl_paths.extend(sub_dir.glob("*.jsonl"))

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
            for k in ("author_id",):
                if prov.get(k):
                    excluded_authors.add(str(prov[k]))
            for k in ("doc_id", "source_doc_id"):
                if prov.get(k):
                    excluded_docs.add(str(prov[k]))
    return seen_hashes, excluded_authors, excluded_docs


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        return json.loads(data.decode("utf-8"))


def _fetch_raid_filtered(
    split: str,
    where_clause: str,
    target: int,
    seen_hashes: set[str],
    excluded_docs: set[str],
    *,
    is_human: bool,
    style_map: dict[str, str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = 0
    while len(out) < target and offset < 5000:
        qs = urllib.parse.urlencode({
            "dataset": "liamdugan/raid",
            "config": "raid",
            "split": split,
            "where": where_clause,
            "offset": offset,
            "length": 100,
        })
        url = f"https://datasets-server.huggingface.co/filter?{qs}"
        try:
            data = _fetch_json(url)
        except Exception as exc:
            print(f"  [warn] RAID filter failed ({where_clause}@{offset}): {exc}", flush=True)
            break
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
            domain = str(row.get("domain") or "general")
            model = str(row.get("model") or "unknown")
            attack = str(row.get("attack") or "none")
            cat = "human" if is_human else ("paraphrased_ai" if attack == "paraphrase" else "raw_ai")
            out.append({
                "id": f"p13e_raid_{'h' if is_human else model}_{row['id'][:12]}",
                "text": text,
                "text_hash": h,
                "label": 0 if is_human else 1,
                "authorship_category": cat,
                "writing_style": style_map.get(domain, "general"),
                "word_count": wc,
                "corpus_source": f"raid_{split}_{domain}",
                "provenance": {
                    "source": f"liamdugan/raid:{split}:{domain}",
                    "license": "MIT",
                    "doc_id": str(row["id"]),
                    "source_doc_id": src_id,
                    "author_id": f"raid_src_{src_id}",
                    "generator": "human" if is_human else model,
                    "attack": attack,
                    "decoding": str(row.get("decoding") or "none"),
                    "domain": domain,
                    "prior_exposure": "none",
                },
            })
        offset += 100
        time.sleep(0.15)
    return out


def _collect_se_site(
    site: str,
    style: str,
    target: int,
    seen_hashes: set[str],
    excluded_authors: set[str],
    excluded_docs: set[str],
    used_authors: Counter[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in range(1, 14):
        if len(out) >= target:
            break
        url = (
            f"https://api.stackexchange.com/2.3/answers?page={page}&pagesize=50&order=desc&sort=votes"
            f"&todate=1640995199&site={site}&filter=withbody"
        )
        try:
            data = _fetch_json(url)
        except Exception as exc:
            print(f"  [warn] SE {site} p{page}: {exc}", flush=True)
            break
        for item in data.get("items") or []:
            if len(out) >= target:
                break
            cdate = int(item.get("creation_date") or 0)
            if cdate <= 0 or cdate > 1640995199:
                continue
            doc_id = str(item.get("answer_id"))
            owner = item.get("owner") or {}
            author_id = f"se_{site}_{owner.get('user_id') or owner.get('display_name') or doc_id}"
            if doc_id in excluded_docs or author_id in excluded_authors or used_authors[author_id] >= 2:
                continue
            text = _strip_html(str(item.get("body") or ""))
            wc = len(text.split())
            if wc < 55 or wc > 750:
                continue
            h = _norm_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            excluded_docs.add(doc_id)
            used_authors[author_id] += 1
            out.append({
                "id": f"p13e_se_{site}_{doc_id}",
                "text": text,
                "text_hash": h,
                "label": 0,
                "authorship_category": "human",
                "writing_style": style,
                "word_count": wc,
                "corpus_source": f"stackexchange_{site}_pre2022",
                "provenance": {
                    "source": f"stackexchange_{site}_pre2022",
                    "license": "CC-BY-SA-4.0",
                    "doc_id": doc_id,
                    "source_doc_id": doc_id,
                    "author_id": author_id,
                    "generator": "human",
                    "published_at": datetime.fromtimestamp(cdate, tz=timezone.utc).isoformat(),
                    "prior_exposure": "none",
                },
            })
        time.sleep(0.2)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes, excluded_authors, excluded_docs = _load_all_exclusions()
    used_authors: Counter[str] = Counter()

    # Load already checkpointed Phase 13E files if resuming
    def _load_existing(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows = [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]
        for r in rows:
            seen_hashes.add(r["text_hash"])
            prov = r.get("provenance") or {}
            if prov.get("doc_id"):
                excluded_docs.add(str(prov["doc_id"]))
            if prov.get("source_doc_id"):
                excluded_docs.add(str(prov["source_doc_id"]))
            if prov.get("author_id"):
                used_authors[str(prov["author_id"])] += 1
        return rows

    human_rows = _load_existing(OUT_HUMAN)
    raid_ai_rows = _load_existing(OUT_RAID_AI)
    pool_rows = _load_existing(OUT_CONTROL_POOL)

    style_map = {
        "abstracts": "academic",
        "news": "professional",
        "books": "creative",
        "poetry": "creative",
        "reddit": "conversational",
        "reviews": "opinion",
        "recipes": "informal",
        "wiki": "technical",
    }

    # 1. Collect 600 RAID human samples (if needed)
    raid_human_existing = sum(1 for r in human_rows if r["id"].startswith("p13e_raid_"))
    if raid_human_existing < 600:
        raid_h_plan = [
            ("train", "\"model\"='human' AND \"attack\"='none' AND \"domain\"='abstracts'", 150),
            ("train", "\"model\"='human' AND \"attack\"='none' AND \"domain\"='news'", 150),
            ("train", "\"model\"='human' AND \"attack\"='none' AND \"domain\"='books'", 150),
            ("extra", "\"model\"='human' AND \"attack\"='none' AND \"domain\"='reddit'", 50),
            ("extra", "\"model\"='human' AND \"attack\"='none' AND \"domain\"='reviews'", 50),
            ("extra", "\"model\"='human' AND \"attack\"='none' AND \"domain\"='wiki'", 50),
        ]
        for split, where_c, tgt in raid_h_plan:
            got = _fetch_raid_filtered(split, where_c, tgt, seen_hashes, excluded_docs, is_human=True, style_map=style_map)
            human_rows.extend(got)
            print(f"RAID human ({split}, {where_c[:40]}): +{len(got)}", flush=True)

    # 2. Collect 600 StackExchange pre-2022 human samples from brand-new sites
    se_human_existing = sum(1 for r in human_rows if r["id"].startswith("p13e_se_"))
    if se_human_existing < 600:
        se_plan = [
            ("workplace", "professional", 75),
            ("academia", "academic", 75),
            ("cooking", "informal", 75),
            ("bicycles", "technical", 75),
            ("photography", "technical", 60),
            ("philosophy", "opinion", 60),
            ("history", "academic", 60),
            ("writers", "creative", 60),
            ("english", "conversational", 60),
        ]
        for site, style, tgt in se_plan:
            got = _collect_se_site(site, style, tgt, seen_hashes, excluded_authors, excluded_docs, used_authors)
            human_rows.extend(got)
            print(f"SE human ({site}/{style}): +{len(got)}", flush=True)

    OUT_HUMAN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in human_rows) + "\n", encoding="utf-8")

    # 3. Collect 400 unfamiliar-generator AI samples from RAID
    if len(raid_ai_rows) < 400:
        raid_ai_plan = [
            ("train", "\"model\"='gpt4' AND \"attack\"='none'", 80),
            ("train", "\"model\"='gpt4' AND \"attack\"='paraphrase'", 40),
            ("train", "\"model\"='chatgpt' AND \"attack\"='none'", 60),
            ("train", "\"model\"='chatgpt' AND \"attack\"='paraphrase'", 40),
            ("train", "\"model\"='gpt3' AND \"attack\"='none'", 45),
            ("train", "\"model\"='mistral-chat' AND \"attack\"='none'", 45),
            ("train", "\"model\"='mistral-chat' AND \"attack\"='paraphrase'", 30),
            ("train", "\"model\"='cohere-chat' AND \"attack\"='none'", 30),
            ("train", "\"model\"='mpt-chat' AND \"attack\"='none'", 30),
        ]
        for split, where_c, tgt in raid_ai_plan:
            got = _fetch_raid_filtered(split, where_c, tgt, seen_hashes, excluded_docs, is_human=False, style_map=style_map)
            raid_ai_rows.extend(got)
            print(f"RAID AI ({where_c}): +{len(got)}", flush=True)

    OUT_RAID_AI.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raid_ai_rows) + "\n", encoding="utf-8")

    # 4. Collect control source pool (150 extra SE human + 100 extra RAID AI for mixed & ai_assisted_human)
    if len(pool_rows) < 250:
        for site, style, tgt in [("parenting", "personal", 60), ("fitness", "conversational", 60), ("pets", "informal", 60)]:
            got = _collect_se_site(site, style, tgt, seen_hashes, excluded_authors, excluded_docs, used_authors)
            for r in got:
                r["pool_role"] = "control_human_source"
            pool_rows.extend(got)
            print(f"Control pool SE ({site}): +{len(got)}", flush=True)
        for split, where_c, tgt in [
            ("train", "\"model\"='gpt4' AND \"attack\"='none'", 50),
            ("train", "\"model\"='mistral-chat' AND \"attack\"='none'", 50),
        ]:
            got = _fetch_raid_filtered(split, where_c, tgt, seen_hashes, excluded_docs, is_human=False, style_map=style_map)
            for r in got:
                r["pool_role"] = "control_ai_source"
            pool_rows.extend(got)
            print(f"Control pool RAID AI ({where_c}): +{len(got)}", flush=True)

    OUT_CONTROL_POOL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pool_rows) + "\n", encoding="utf-8")

    print(
        f"PUBLIC COLLECTION COMPLETE: human={len(human_rows)}, raid_ai={len(raid_ai_rows)}, control_pool={len(pool_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
