"""Top up phase13e_human.jsonl from 900 to 1,200 verified human samples."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from research.phase13e1.collect_phase13e_public import (
    OUT_HUMAN,
    _collect_se_site,
    _fetch_raid_filtered,
    _load_all_exclusions,
)

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "research" / "datasets" / "phase13e_holdout"


def main() -> None:
    seen_hashes, excluded_authors, excluded_docs = _load_all_exclusions()
    used_authors: Counter[str] = Counter()

    human_rows: list[dict[str, Any]] = []
    for p in OUT_DIR.glob("*.jsonl"):
        for line in p.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("text_hash"):
                seen_hashes.add(r["text_hash"])
            prov = r.get("provenance") or {}
            for k in ("doc_id", "source_doc_id", "human_source_doc_id"):
                if prov.get(k):
                    excluded_docs.add(str(prov[k]))
            for k in ("author_id", "human_author_id"):
                if prov.get(k):
                    used_authors[str(prov[k])] += 1
            if p == OUT_HUMAN:
                human_rows.append(r)

    need = 1200 - len(human_rows)
    if need <= 0:
        print(f"Already at {len(human_rows)} human rows.")
        return

    style_map = {"abstracts": "academic", "poetry": "creative"}
    # Try RAID abstracts with brief retry
    for attempt in range(3):
        if need <= 0:
            break
        got = _fetch_raid_filtered(
            "train",
            "\"model\"='human' AND \"attack\"='none' AND \"domain\"='abstracts'",
            min(150, need),
            seen_hashes,
            excluded_docs,
            is_human=True,
            style_map=style_map,
        )
        human_rows.extend(got)
        need = 1200 - len(human_rows)
        print(f"RAID abstracts attempt {attempt + 1}: +{len(got)} (total={len(human_rows)})", flush=True)
        if got:
            break
        time.sleep(2.0)

    for site, style, tgt in [
        ("softwareengineering", "technical", 80),
        ("boardgames", "informal", 80),
        ("outdoors", "personal", 80),
        ("music", "opinion", 80),
    ]:
        if need <= 0:
            break
        got = _collect_se_site(site, style, min(tgt, need), seen_hashes, excluded_authors, excluded_docs, used_authors)
        human_rows.extend(got)
        need = 1200 - len(human_rows)
        print(f"SE {site}: +{len(got)} (total={len(human_rows)})", flush=True)

    OUT_HUMAN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in human_rows) + "\n", encoding="utf-8")
    print(f"FINAL HUMAN COUNT: {len(human_rows)}", flush=True)


if __name__ == "__main__":
    main()
