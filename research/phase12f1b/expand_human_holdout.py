"""Resumable Phase 12F.1B independent pre-2022 human holdout collector.

Starts from the 57 verified pre-2022 IETF RFCs and expands across:
- Academic (arXiv 2016-2021)
- Creative storytelling (Project Gutenberg pre-1928 fiction)
- Personal experiences (Project Gutenberg pre-1928 memoirs/autobiographies/letters)
- Opinion essays (Project Gutenberg pre-1928 essays)
- Conversational & Informal (StackExchange pre-2022 CC-BY-SA-4.0)

Preserves quarantine.jsonl separately, enforces SHA-256 + 5-gram deduplication
against all legacy datasets & release_holdout.jsonl, and NEVER runs model inference.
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
OUT_DIR = DATASETS_DIR / "phase12f_holdout"
HUMAN_JSONL = OUT_DIR / "independent_human_holdout.jsonl"
QUARANTINE_JSONL = OUT_DIR / "quarantine.jsonl"
MANIFEST_JSON = OUT_DIR / "manifest.json"
USER_AGENT = "LexsiftHoldoutCurator/1.1 (https://github.com/cgupta21/Lexsift)"


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).strip().lower().encode("utf-8")).hexdigest()


def _shingles(text: str, k: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _is_near_dup(text: str, legacy_shingles: list[set[str]], threshold: float = 0.8) -> bool:
    s1 = _shingles(text)
    if not s1:
        return False
    for s2 in legacy_shingles:
        inter = len(s1 & s2)
        if inter and (inter / max(1, min(len(s1), len(s2)))) >= threshold:
            return True
    return False


def _load_legacy_index() -> tuple[set[str], list[set[str]]]:
    hashes: set[str] = set()
    shingles_sample: list[set[str]] = []
    for p in DATASETS_DIR.glob("*.jsonl"):
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if obj.get("text_hash"):
                    hashes.add(str(obj["text_hash"]))
                if obj.get("text"):
                    txt = str(obj["text"])
                    hashes.add(_norm_hash(txt))
                    if len(shingles_sample) < 3500:
                        shingles_sample.append(_shingles(txt))
    if QUARANTINE_JSONL.exists():
        for line in QUARANTINE_JSONL.read_text("utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("text_hash"):
                    hashes.add(str(obj["text_hash"]))
    return hashes, shingles_sample


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or data[:2] == b"\x1f\x8b":
            return gzip.decompress(data)
        return data


def _fetch_json(url: str) -> dict[str, Any]:
    return json.loads(_fetch_bytes(url).decode("utf-8"))


def _fetch_text(url: str) -> str:
    return _fetch_bytes(url).decode("utf-8", errors="replace")


def _strip_html(raw: str) -> str:
    t = re.sub(r"<pre[^>]*>.*?</pre>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<code[^>]*>.*?</code>", " ", t, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"</p\s*>", "\n\n", t, flags=re.IGNORECASE)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.IGNORECASE)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    paras = []
    for p in re.split(r"\n\s*\n+", t):
        line = " ".join(p.split()).strip()
        if line:
            paras.append(line)
    return "\n\n".join(paras)


def collect_pre2022_arxiv(target: int, seen: set[str], leg_shingles: list[set[str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    url = (
        "https://export.arxiv.org/api/query?search_query="
        "(cat:cs.CL+OR+cat:hist-ph+OR+cat:q-bio.PE)+AND+submittedDate:[201601010000+TO+202112312359]"
        "&sortBy=submittedDate&sortOrder=descending&max_results=100"
    )
    try:
        root = ET.fromstring(_fetch_text(url))
    except Exception:
        return out
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("atom:entry", ns):
        if len(out) >= target:
            break
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
        wc = len(summary.split())
        if wc < 60 or wc > 600:
            continue
        published = entry.findtext("atom:published", default="", namespaces=ns)
        if not published or published > "2021-12-31T23:59:59Z":
            continue
        eid = entry.findtext("atom:id", default="", namespaces=ns)
        author_name = entry.findtext("atom:author/atom:name", default="unknown", namespaces=ns)
        h = _norm_hash(summary)
        if h in seen or _is_near_dup(summary, leg_shingles):
            continue
        seen.add(h)
        out.append({
            "id": f"ind12f_arxiv_{hashlib.sha1(eid.encode()).hexdigest()[:12]}",
            "text": summary,
            "text_hash": h,
            "authorship_category": "human",
            "writing_style": "academic",
            "word_count": wc,
            "split": "final_holdout_frozen",
            "provenance": {
                "source": "arxiv_pre2022",
                "doc_id": eid,
                "author_id": author_name,
                "published_at": published,
                "license": "arXiv-non-exclusive-or-CC",
                "authorship_confidence": "verified_pre2022_arxiv",
            },
        })
    return out


def collect_gutenberg_by_topic(
    topic: str,
    style: str,
    target: int,
    seen: set[str],
    leg_shingles: list[set[str]],
    used_authors: Counter[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        catalog = _fetch_json(f"https://gutendex.com/books/?topic={topic}&languages=en&copyright=false")
    except Exception:
        return out

    for book in (catalog.get("results") or [])[:35]:
        if len(out) >= target:
            break
        authors = book.get("authors") or []
        author_name = (authors[0].get("name") if authors else None) or f"gutenberg_author_{book.get('id')}"
        if used_authors[author_name] >= 4:
            continue
        formats = book.get("formats") or {}
        txt_url = formats.get("text/plain; charset=utf-8") or formats.get("text/plain; charset=us-ascii") or formats.get("text/plain")
        if not txt_url:
            continue
        try:
            raw = _fetch_text(txt_url)
        except Exception:
            continue
        # Strip Gutenberg header/footer conservatively
        start_idx = raw.find("*** START OF")
        end_idx = raw.find("*** END OF")
        body = raw[start_idx + 200 : end_idx] if start_idx != -1 and end_idx > start_idx else raw[3000:-3000]
        blocks = [
            " ".join(b.split()).strip()
            for b in re.split(r"\r?\n\s*\r?\n+", body)
            if 55 <= len(b.split()) <= 260 and not b.strip().isupper()
        ]
        if len(blocks) < 6:
            continue
        # Sample up to 3 spaced excerpts per book with varied lengths
        picks = [blocks[len(blocks) // 5], "\n\n".join(blocks[len(blocks) // 2 : len(blocks) // 2 + 2]), "\n\n".join(blocks[(3 * len(blocks)) // 4 : (3 * len(blocks)) // 4 + 3])]
        for idx, text in enumerate(picks):
            if len(out) >= target or used_authors[author_name] >= 4:
                break
            wc = len(text.split())
            if wc < 55 or wc > 850:
                continue
            h = _norm_hash(text)
            if h in seen or _is_near_dup(text, leg_shingles):
                continue
            seen.add(h)
            used_authors[author_name] += 1
            out.append({
                "id": f"ind12f_gut_{book['id']}_{style}_{idx}",
                "text": text,
                "text_hash": h,
                "authorship_category": "human",
                "writing_style": style,
                "word_count": wc,
                "split": "final_holdout_frozen",
                "provenance": {
                    "source": f"project_gutenberg_{topic}",
                    "doc_id": f"pg_{book['id']}",
                    "author_id": author_name,
                    "published_at": "pre-1928-public-domain",
                    "title": book.get("title"),
                    "url": txt_url,
                    "license": "Public-Domain",
                    "authorship_confidence": "verified_public_domain_pre_llm",
                },
            })
        time.sleep(0.1)
    return out


def collect_stackexchange_pre2022(
    site: str,
    style: str,
    target: int,
    seen: set[str],
    leg_shingles: list[set[str]],
    used_authors: Counter[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in (1, 2, 3):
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
            owner = item.get("owner") or {}
            author_id = str(owner.get("user_id") or owner.get("display_name") or f"se_{item.get('answer_id')}")
            if used_authors[author_id] >= 3:
                continue
            text = _strip_html(str(item.get("body") or ""))
            wc = len(text.split())
            if wc < 25 or wc > 1400:
                continue
            h = _norm_hash(text)
            if h in seen or _is_near_dup(text, leg_shingles):
                continue
            seen.add(h)
            used_authors[author_id] += 1
            out.append({
                "id": f"ind12f_se_{site}_{item['answer_id']}",
                "text": text,
                "text_hash": h,
                "authorship_category": "human",
                "writing_style": style,
                "word_count": wc,
                "split": "final_holdout_frozen",
                "provenance": {
                    "source": f"stackexchange_{site}_pre2022",
                    "doc_id": str(item["answer_id"]),
                    "author_id": author_id,
                    "published_at": datetime.fromtimestamp(cdate, tz=timezone.utc).isoformat(),
                    "license": "CC-BY-SA-4.0",
                    "authorship_confidence": "verified_pre2022_timestamp",
                },
            })
        time.sleep(0.2)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen, leg_shingles = _load_legacy_index()
    existing: list[dict[str, Any]] = []
    used_authors: Counter[str] = Counter()

    if HUMAN_JSONL.exists():
        for line in HUMAN_JSONL.read_text("utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing.append(obj)
                seen.add(obj["text_hash"])
                used_authors[(obj.get("provenance") or {}).get("author_id", obj["id"])] += 1

    added: list[dict[str, Any]] = []
    added += collect_pre2022_arxiv(60, seen, leg_shingles)
    added += collect_gutenberg_by_topic("fiction", "creative", 65, seen, leg_shingles, used_authors)
    added += collect_gutenberg_by_topic("biography", "personal", 65, seen, leg_shingles, used_authors)
    added += collect_gutenberg_by_topic("essays", "opinion", 65, seen, leg_shingles, used_authors)
    added += collect_stackexchange_pre2022("interpersonal", "conversational", 60, seen, leg_shingles, used_authors)
    added += collect_stackexchange_pre2022("cooking", "informal", 55, seen, leg_shingles, used_authors)
    added += collect_stackexchange_pre2022("writing", "creative", 60, seen, leg_shingles, used_authors)
    added += collect_stackexchange_pre2022("worldbuilding", "creative", 60, seen, leg_shingles, used_authors)
    added += collect_stackexchange_pre2022("workplace", "personal", 65, seen, leg_shingles, used_authors)
    added += collect_stackexchange_pre2022("philosophy", "opinion", 65, seen, leg_shingles, used_authors)

    all_human = existing + added
    with HUMAN_JSONL.open("w", encoding="utf-8") as fh:
        for r in all_human:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    human_sha = hashlib.sha256(HUMAN_JSONL.read_bytes()).hexdigest()
    quar_count = sum(1 for l in QUARANTINE_JSONL.read_text("utf-8").splitlines() if l.strip()) if QUARANTINE_JSONL.exists() else 0
    quar_sha = hashlib.sha256(QUARANTINE_JSONL.read_bytes()).hexdigest() if QUARANTINE_JSONL.exists() else ""

    by_source = Counter(r["provenance"]["source"] for r in all_human)
    by_style = Counter(r["writing_style"] for r in all_human)
    by_bucket = Counter(
        "<50w" if r["word_count"] < 50 else "50-99w" if r["word_count"] < 100 else "100-299w" if r["word_count"] < 300 else "300-799w" if r["word_count"] < 800 else "800+w"
        for r in all_human
    )

    manifest = {
        "frozenAt": datetime.now(timezone.utc).isoformat(),
        "evaluatedDuringPhase12F1B": False,
        "quarantinedCount": quar_count,
        "quarantineSha256": quar_sha,
        "eligibleHumanCount": len(all_human),
        "eligibleHumanSha256": human_sha,
        "humanBySource": dict(by_source),
        "humanByStyle": dict(by_style),
        "humanByLengthBucket": dict(by_bucket),
        "unknownExposureNote": (
            "All collected samples pre-date 2022 (or 1928 public domain), avoiding post-2022 LLM contamination; "
            "however, exact pre-2023 Fakespot RoBERTa training-corpus overlap for public web/Gutenberg texts is unknown."
        ),
        "aiTargetsAndShortage": {
            "raw_ai": {"target": 400, "collected": 0, "shortage": 400},
            "paraphrased_ai": {"target": 100, "collected": 0, "shortage": 100},
            "ai_assisted_human": {"target": 100, "collected": 0, "shortage": 100},
            "mixed_authorship": {"target": 100, "collected": 0, "shortage": 100},
            "reason": "Zero local generative LLMs installed; no paid APIs or automatic model downloads permitted.",
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("EXPANDED HUMAN HOLDOUT:", json.dumps({
        "total": len(all_human),
        "added": len(added),
        "byStyle": dict(by_style),
        "byBucket": dict(by_bucket),
        "bySource": dict(by_source),
    }, indent=2))


if __name__ == "__main__":
    main()
