"""Protected collector for fresh, unexposed, legally reusable human holdout samples.

Collects metadata + text only; NEVER runs model inference on holdout records.
Deduplicates via SHA-256 against all legacy datasets without inspecting holdout text.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "research" / "datasets"
OUT_DIR = DATASETS_DIR / "phase12e_holdout_pending"
OUT_JSONL = OUT_DIR / "independent_human_holdout.jsonl"
OUT_MANIFEST = OUT_DIR / "manifest.json"
USER_AGENT = "LexsiftResearchCollector/1.0 (https://github.com/cgupta21/Lexsift)"


def _norm_hash(text: str) -> str:
    norm = " ".join(text.split()).strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _load_existing_hashes() -> set[str]:
    hashes: set[str] = set()
    for path in DATASETS_DIR.glob("*.jsonl"):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "text_hash" in obj and obj["text_hash"]:
                    hashes.add(str(obj["text_hash"]))
                if "text" in obj and obj["text"]:
                    hashes.add(_norm_hash(str(obj["text"])))
    return hashes


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8")


def collect_wikipedia_samples(target: int, seen_hashes: set[str]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    attempts = 0
    while len(samples) < target and attempts < 20:
        attempts += 1
        url = (
            "https://en.wikipedia.org/w/api.php?action=query&generator=random"
            "&grnnamespace=0&grnlimit=20&prop=extracts|info&explaintext=1"
            "&exsectionformat=plain&inprop=url&format=json"
        )
        try:
            data = _fetch_json(url)
        except Exception:
            time.sleep(0.5)
            continue

        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            extract = (page.get("extract") or "").strip()
            if not extract:
                continue
            # Keep first 1-3 substantive paragraphs, 60..700 words
            paras = [p.strip() for p in extract.split("\n\n") if len(p.strip().split()) >= 25]
            if not paras:
                continue
            text = "\n\n".join(paras[:3])
            wc = len(text.split())
            if wc < 60 or wc > 800:
                continue
            h = _norm_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            samples.append(
                {
                    "id": f"ind_wiki_{page.get('pageid')}",
                    "text": text,
                    "text_hash": h,
                    "authorship_category": "human",
                    "writing_style": "encyclopedic",
                    "word_count": wc,
                    "split": "final_holdout_pending",
                    "provenance": {
                        "source": "wikipedia_en_random",
                        "title": page.get("title"),
                        "url": page.get("fullurl"),
                        "license": "CC-BY-SA-4.0",
                        "collected_at": datetime.now(timezone.utc).isoformat(),
                    },
                }
            )
            if len(samples) >= target:
                break
        time.sleep(0.2)
    return samples


def collect_arxiv_samples(target: int, seen_hashes: set[str]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    url = (
        "https://export.arxiv.org/api/query?search_query=cat:cs.CL+OR+cat:cs.LG+OR+cat:econ.GN"
        "&sortBy=submittedDate&sortOrder=descending&max_results=120"
    )
    try:
        xml_text = _fetch_text(url)
        root = ET.fromstring(xml_text)
    except Exception:
        return samples

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("atom:entry", ns):
        if len(samples) >= target:
            break
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
        wc = len(summary.split())
        if wc < 60 or wc > 600:
            continue
        published = entry.findtext("atom:published", default="", namespaces=ns)
        entry_id = entry.findtext("atom:id", default="", namespaces=ns)
        h = _norm_hash(summary)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        samples.append(
            {
                "id": f"ind_arxiv_{hashlib.sha1(entry_id.encode('utf-8')).hexdigest()[:12]}",
                "text": summary,
                "text_hash": h,
                "authorship_category": "human",
                "writing_style": "academic",
                "word_count": wc,
                "split": "final_holdout_pending",
                "provenance": {
                    "source": "arxiv_api_recent",
                    "url": entry_id,
                    "published": published,
                    "license": "arXiv-non-exclusive-or-CC",
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                },
            }
        )
    return samples


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes = _load_existing_hashes()

    existing: list[dict[str, Any]] = []
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text("utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing.append(obj)
                seen_hashes.add(obj["text_hash"])

    wiki = collect_wikipedia_samples(target=150, seen_hashes=seen_hashes)
    arxiv = collect_arxiv_samples(target=100, seen_hashes=seen_hashes)
    all_records = existing + wiki + arxiv

    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for r in all_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_source: dict[str, int] = {}
    for r in all_records:
        src = r["provenance"]["source"]
        by_source[src] = by_source.get(src, 0) + 1

    manifest = {
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "totalCollectedHumanSamples": len(all_records),
        "targetHumanSamples": 400,
        "bySource": by_source,
        "exposureNotes": (
            "Deduplicated via SHA-256 against all legacy Phase 07/12B datasets including release_holdout.jsonl. "
            "Wikipedia and recent arXiv abstracts are public web texts; exact pre-2023 Fakespot RoBERTa "
            "training-corpus overlap cannot be ruled out for older Wikipedia pages, whereas recent arXiv "
            "submissions post-date the 2023 frozen model."
        ),
        "evaluatedDuringPhase12E": False,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"COLLECTED HOLD-OUT SEED: total={len(all_records)} bySource={by_source}")


if __name__ == "__main__":
    main()
