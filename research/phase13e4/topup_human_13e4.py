"""Top up phase13e4_human.jsonl from 850 to 1,200 independent human samples."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from research.phase13e1.collect_phase13e_public import _collect_se_site
from research.phase13e4.collect_phase13e4_public import (
    OUT_HUMAN,
    _fetch_raid_strict,
    _load_strict_exclusions,
)

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "research" / "datasets" / "phase13e4_holdout"


def main() -> None:
    seen_hashes, excluded_authors, excluded_docs, excluded_prompts = _load_strict_exclusions()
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
            for k in ("doc_id", "source_doc_id", "human_source_doc_id", "ai_source_doc_id"):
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

    style_map = {"abstracts": "academic", "news": "professional", "books": "creative"}
    for where_c, tgt, off in [
        ("\"model\"='human' AND \"attack\"='none' AND \"domain\"='news'", 100, 600),
        ("\"model\"='human' AND \"attack\"='none' AND \"domain\"='books'", 100, 600),
    ]:
        if need <= 0:
            break
        got = _fetch_raid_strict(where_c, min(tgt, need), off, seen_hashes, excluded_docs, excluded_prompts, is_human=True, style_map=style_map)
        human_rows.extend(got)
        need = 1200 - len(human_rows)
        print(f"RAID human topup: +{len(got)} (total={len(human_rows)})", flush=True)

    for site, style, tgt in [
        ("stats", "academic", 75),
        ("superuser", "technical", 75),
        ("webmasters", "professional", 75),
        ("graphicdesign", "creative", 75),
        ("scicomp", "academic", 75),
        ("hermeneutics", "opinion", 75),
    ]:
        if need <= 0:
            break
        got = _collect_se_site(site, style, min(tgt, need), seen_hashes, excluded_authors, excluded_docs, used_authors)
        for r in got:
            r["id"] = "p13e4_" + r["id"].replace("p13e_", "")
        human_rows.extend(got)
        need = 1200 - len(human_rows)
        print(f"SE {site}: +{len(got)} (total={len(human_rows)})", flush=True)

    OUT_HUMAN.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in human_rows) + "\n", encoding="utf-8")
    print(f"FINAL 13E4 HUMAN COUNT: {len(human_rows)}", flush=True)


if __name__ == "__main__":
    main()
