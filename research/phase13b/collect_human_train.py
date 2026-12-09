"""Phase 13B resumable collector for missing verified pre-2022 human training samples.

Strictly excludes all Phase 12F holdout hashes/authors/docs, release_holdout hashes,
and existing phase12b_corpus hashes.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
P12F_DIR = DATASETS_DIR / "phase12f_holdout"
OUT_DIR = DATASETS_DIR / "phase13b"
OUT_HUMAN = OUT_DIR / "human_new.jsonl"
USER_AGENT = "LexsiftTrainCurator/1.0 (https://github.com/cgupta21/Lexsift)"


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).strip().lower().encode("utf-8")).hexdigest()


def _load_exclusions() -> tuple[set[str], set[str], set[str]]:
    seen_hashes: set[str] = set()
    excluded_authors: set[str] = set()
    excluded_docs: set[str] = set()

    # 1. Legacy files including release_holdout.jsonl (hashes only)
    for p in DATASETS_DIR.glob("*.jsonl"):
        for line in p.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("text_hash"):
                seen_hashes.add(str(obj["text_hash"]))
            if obj.get("text"):
                seen_hashes.add(_norm_hash(str(obj["text"])))

    # 2. Phase 12F holdout + quarantine (hashes + author_ids + doc_ids)
    for p in P12F_DIR.glob("*.jsonl"):
        for line in p.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("text_hash"):
                seen_hashes.add(str(obj["text_hash"]))
            if obj.get("text"):
                seen_hashes.add(_norm_hash(str(obj["text"])))
            prov = obj.get("provenance") or {}
            if prov.get("author_id"):
                excluded_authors.add(str(prov["author_id"]))
            if prov.get("doc_id"):
                excluded_docs.add(str(prov["doc_id"]))

    return seen_hashes, excluded_authors, excluded_docs


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or data[:2] == b"\x1f\x8b":
            return gzip.decompress(data)
        return data


def _fetch_json(url: str) -> dict[str, Any]:
    return json.loads(_fetch_bytes(url).decode("utf-8"))


def _strip_html(raw: str) -> str:
    t = re.sub(r"<pre[^>]*>.*?</pre>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<code[^>]*>.*?</code>", " ", t, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"</p\s*>", "\n\n", t, flags=re.IGNORECASE)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.IGNORECASE)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    paras = [" ".join(p.split()).strip() for p in re.split(r"\n\s*\n+", t) if p.strip()]
    return "\n\n".join(paras)


def collect_se(
    site: str,
    style: str,
    target: int,
    seen_hashes: set[str],
    excluded_authors: set[str],
    excluded_docs: set[str],
    used_authors: Counter[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # Start from page 4 so we don't even hit the same top-voted pages as Phase 12F holdout
    for page in range(4, 16):
        if len(out) >= target:
            break
        url = (
            f"https://api.stackexchange.com/2.3/answers?page={page}&pagesize=50&order=desc&sort=votes"
            f"&todate=1640995199&site={site}&filter=withbody"
        )
        try:
            data = _fetch_json(url)
        except Exception:
            break
        for item in data.get("items") or []:
            if len(out) >= target:
                break
            cdate = int(item.get("creation_date") or 0)
            if cdate <= 0 or cdate > 1640995199:
                continue
            doc_id = str(item.get("answer_id"))
            owner = item.get("owner") or {}
            author_id = str(owner.get("user_id") or owner.get("display_name") or f"se_{doc_id}")
            if doc_id in excluded_docs or author_id in excluded_authors or used_authors[author_id] >= 3:
                continue
            text = _strip_html(str(item.get("body") or ""))
            wc = len(text.split())
            if wc < 45 or wc > 850:
                continue
            h = _norm_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            excluded_docs.add(doc_id)
            used_authors[author_id] += 1
            out.append({
                "id": f"p13b_se_{site}_{doc_id}",
                "text": text,
                "text_hash": h,
                "authorship_category": "human",
                "writing_style": style,
                "word_count": wc,
                "provenance": {
                    "source": f"stackexchange_{site}_pre2022",
                    "doc_id": doc_id,
                    "author_id": author_id,
                    "published_at": datetime.fromtimestamp(cdate, tz=timezone.utc).isoformat(),
                    "license": "CC-BY-SA-4.0",
                    "prior_exposure": "none",
                },
            })
        time.sleep(0.2)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes, excluded_authors, excluded_docs = _load_exclusions()
    existing: list[dict[str, Any]] = []
    used_authors: Counter[str] = Counter()

    if OUT_HUMAN.exists():
        for line in OUT_HUMAN.read_text("utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing.append(obj)
                seen_hashes.add(obj["text_hash"])
                used_authors[obj["provenance"]["author_id"]] += 1

    # Need ~830 new verified human samples across diverse styles & domains
    plan = [
        ("gardening", "informal", 130),
        ("diy", "technical", 130),
        ("travel", "personal", 130),
        ("scifi", "creative", 120),
        ("lifehacks", "conversational", 120),
        ("money", "professional", 110),
        ("skeptics", "opinion", 110),
    ]
    added: list[dict[str, Any]] = []
    for site, style, tgt in plan:
        got = collect_se(site, style, tgt, seen_hashes, excluded_authors, excluded_docs, used_authors)
        added.extend(got)
        print(f"  collected {site} ({style}): {len(got)}/{tgt}", flush=True)

    all_new = existing + added
    with OUT_HUMAN.open("w", encoding="utf-8") as fh:
        for r in all_new:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"HUMAN_NEW TOTAL: {len(all_new)} (+{len(added)}) byStyle={dict(Counter(r['writing_style'] for r in all_new))}", flush=True)


if __name__ == "__main__":
    main()
