"""Phase 13E.5 Bounded Targeted Dialogue Development Supplement (40 human + 40 AI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from research.phase12f1c.pilot_and_generate import SETUP_MANIFEST, LoopbackLlamaServer, _clean_response, _norm_hash
from research.phase13e1.collect_phase13e_public import _clean_text_basic, _fetch_json
from research.phase13e4.collect_phase13e4_public import _load_strict_exclusions

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "research" / "datasets" / "phase13e5_dialogue_dev"
OUT_JSONL = OUT_DIR / "dialogue_dev.jsonl"

TOPICS = [
    "rescheduling a dental appointment over the phone",
    "discussing a leaky kitchen faucet with a neighbor",
    "interviewing a local bakery owner about sourdough fermentation",
    "troubleshooting a slow laptop with an IT helpdesk technician",
    "planning a weekend hiking route with a friend",
    "reviewing a quarterly project timeline with a team lead",
    "asking a librarian for archival newspaper microfilm",
    "interviewing a bicycle mechanic about winter commuter tires",
    "coordinating a community garden volunteer shift",
    "comparing train versus bus schedules at a ticket counter",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_JSONL.exists():
        existing = [json.loads(l) for l in OUT_JSONL.read_text("utf-8").splitlines() if l.strip()]
        if len(existing) >= 80:
            print(f"Already have {len(existing)} dialogue_dev records.")
            return

    seen_hashes, _, excluded_docs, _ = _load_strict_exclusions()
    rows: list[dict[str, Any]] = []

    # 1. 40 Human scripted dialogues from dialogsum (offset=100..600, strictly isolated)
    offset = 100
    while sum(1 for r in rows if r["label"] == 0) < 40 and offset < 1200:
        url = f"https://datasets-server.huggingface.co/rows?dataset=knkarthick%2Fdialogsum&config=default&split=train&offset={offset}&length=100"
        data = _fetch_json(url)
        for item in data.get("rows") or []:
            if sum(1 for r in rows if r["label"] == 0) >= 40:
                break
            row = item["row"]
            did = f"dialogsum_{row['id']}"
            if did in excluded_docs:
                continue
            raw_dlg = str(row.get("dialogue") or "").replace("#Person1#:", "Person1:").replace("#Person2#:", "Person2:")
            txt = _clean_text_basic(raw_dlg)
            wc = len(txt.split())
            if wc < 55 or wc > 500:
                continue
            h = _norm_hash(txt)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            excluded_docs.add(did)
            rows.append({
                "id": f"p13e5_dlg_h_{row['id']}",
                "text": txt,
                "text_hash": h,
                "label": 0,
                "dialogue_type": "human_scripted_dialogue",
                "word_count": wc,
                "provenance": {"source": "knkarthick/dialogsum:train", "doc_id": did, "generator": "human"},
            })
        offset += 100

    # 2. 40 AI scripted dialogues (20 Qwen3 + 20 Llama3.2; half Person1/Person2, half Interviewer/Interviewee)
    models_cfg = {m["id"]: m for m in json.loads(SETUP_MANIFEST.read_text("utf-8"))["models"]}
    for m_idx, model_key in enumerate(("qwen3_4b_instruct_2507", "llama32_3b_instruct")):
        with LoopbackLlamaServer(Path(models_cfg[model_key]["localPath"])) as srv:
            for i in range(20):
                is_interview = i >= 10
                fmt_label = "Interviewer: / Interviewee:" if is_interview else "Person1: / Person2:"
                dlg_type = "ai_interview_transcript" if is_interview else "ai_scripted_dialogue"
                topic = TOPICS[(i + m_idx * 3) % len(TOPICS)]
                sys_p = "Output only the dialogue transcript with speaker labels, no intro or summary."
                usr_p = f"Write a realistic multi-turn conversation using '{fmt_label}' speaker labels about {topic}. Keep length between 90 and 200 words."
                raw = srv.chat(sys_p, usr_p, seed=1500000 + m_idx * 1000 + i * 17, temp=0.75, top_p=0.90, max_tokens=340)
                txt = _clean_response(raw)
                wc = len(txt.split())
                if wc < 55:
                    continue
                rows.append({
                    "id": f"p13e5_dlg_ai_{model_key[:5]}_{i:02d}",
                    "text": txt,
                    "text_hash": _norm_hash(txt),
                    "label": 1,
                    "dialogue_type": dlg_type,
                    "word_count": wc,
                    "provenance": {"source": f"p13e5_{model_key}", "generator": model_key},
                })

    OUT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"DIALOGUE DEV COMPLETE: total={len(rows)}, human={sum(1 for r in rows if r['label']==0)}, ai={sum(1 for r in rows if r['label']==1)}", flush=True)


if __name__ == "__main__":
    main()
