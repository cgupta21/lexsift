"""Phase 13E.6B Resumable Local CUDA Generator:
- 160 prose raw/paraphrased AI (80 Qwen3-4B + 80 Llama-3.2-3B)
- 40 AI scripted dialogues (20 Qwen3-4B + 20 Llama-3.2-3B)
- 100 controlled AI-assisted human (20 each across 5 edit levels)
- 20 separate predefined dialogue stress controls (renamed speaker labels)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase12f1c.pilot_and_generate import SETUP_MANIFEST, LoopbackLlamaServer, _clean_response, _norm_hash
from research.phase13e1.generate_phase13e_local import EDIT_LEVELS, LENGTH_SPECS, _append_jsonl, _gen_retry, _load_jsonl

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "research" / "datasets" / "phase13e6b_holdout"
OUT_LOCAL_AI = OUT_DIR / "phase13e6b_local_ai.jsonl"
OUT_AI_ASSISTED = OUT_DIR / "phase13e6b_ai_assisted.jsonl"
OUT_DLG_STRESS = OUT_DIR / "phase13e6b_dialogue_stress.jsonl"
ASSIST_POOL_PATH = OUT_DIR / "phase13e6b_assist_source_pool.jsonl"
OUT_HUMAN = OUT_DIR / "phase13e6b_human.jsonl"
REJ_PATH = ROOT / "research" / "results" / "phase13e6b" / "rejected_local_samples.jsonl"

P13E6B_STYLES = ["informal", "conversational", "creative", "personal", "technical", "professional", "opinion", "academic"]

P13E6B_TOPICS = [
    "restoring a cast-iron hand plane sole on granite lapping plates",
    "why small ferry terminals still rely on chalkboard schedule boards",
    "setting up a gravity-fed rainwater cistern for a backyard greenhouse",
    "comparing wool felt and cork turntable mats on vintage direct-drive decks",
    "diagnosing intermittent packet loss on a long outdoor PoE camera run",
    "how coastal fog patterns shape backyard vegetable planting calendars",
    "keeping hand-bound field journals flat in humid tropical weather",
    "designing quiet acoustic baffles for a shared community radio booth",
    "why paper library card pockets still survive in small archive rooms",
    "rebuilding a brass pressure regulator on an older espresso machine",
    "organizing winter avalanche beacon practice drills for local ski clubs",
    "lessons from indexing thirty years of neighborhood zoning minutes",
    "how lime mortar breathes differently than Portland cement on brick walls",
    "writing clear shift-change checklists for a municipal water plant",
    "converting a narrow urban alley strip into pollinator perennial beds",
    "why mechanical tide clocks remain popular in small boatyards",
]

P13E6B_TONES = ["grounded", "measured", "observational", "candid", "precise", "conversational"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REJ_PATH.parent.mkdir(parents=True, exist_ok=True)

    local_ai_rows = _load_jsonl(OUT_LOCAL_AI)
    assisted_rows = _load_jsonl(OUT_AI_ASSISTED)
    assist_pool = _load_jsonl(ASSIST_POOL_PATH)
    human_rows = _load_jsonl(OUT_HUMAN)

    done_ids = {r["id"] for r in local_ai_rows} | {r["id"] for r in assisted_rows}
    seen_hashes = {r["text_hash"] for r in local_ai_rows}

    # 160 prose AI + 40 AI scripted dialogues
    ai_tasks: list[dict[str, Any]] = []
    for m_idx, model_key in enumerate(("qwen3_4b_instruct_2507", "llama32_3b_instruct")):
        for i in range(100):
            tid = f"p13e6b_loc_{model_key[:5]}_{i:03d}"
            if tid in done_ids:
                continue
            is_dlg = i >= 80
            is_para = 55 <= i < 80
            style = "conversational" if is_dlg else P13E6B_STYLES[i % len(P13E6B_STYLES)]
            topic = P13E6B_TOPICS[(i * 5 + m_idx * 7) % len(P13E6B_TOPICS)]
            tone = P13E6B_TONES[(i + m_idx * 3) % len(P13E6B_TONES)]
            lb, min_w, max_w, max_tok = ("100-149w", 90, 180, 320) if is_dlg else LENGTH_SPECS[i % len(LENGTH_SPECS)]
            ai_tasks.append({
                "id": tid,
                "model_key": model_key,
                "style": style,
                "topic": topic,
                "tone": tone,
                "length_bucket": lb,
                "min_w": min_w,
                "max_w": max_w,
                "max_tok": max_tok,
                "is_para": is_para,
                "is_dlg": is_dlg,
                "seed": 1600000 + m_idx * 50000 + i * 41,
                "temp": 0.72 + (i % 5) * 0.04,
                "top_p": 0.88 + (i % 3) * 0.03,
            })

    assist_tasks: list[dict[str, Any]] = []
    for i in range(100):
        tid = f"p13e6b_assist_{i:03d}"
        if tid in done_ids or i >= len(assist_pool):
            continue
        edit_level, instr = EDIT_LEVELS[i % len(EDIT_LEVELS)]
        model_key = "qwen3_4b_instruct_2507" if (i % 2 == 0) else "llama32_3b_instruct"
        src = assist_pool[i]
        wc = max(45, len(src["text"].split()))
        assist_tasks.append({
            "id": tid,
            "model_key": model_key,
            "edit_level": edit_level,
            "instruction": instr,
            "src": src,
            "min_w": max(30, int(wc * 0.45)),
            "max_w": min(850, int(wc * 1.65) + 50),
            "max_tok": min(1100, int(wc * 2.1) + 80),
            "seed": 1690000 + i * 31,
        })

    models_cfg = {m["id"]: m for m in json.loads(SETUP_MANIFEST.read_text("utf-8"))["models"]}
    with REJ_PATH.open("a", encoding="utf-8") as rej_fh:
        for model_key in ("qwen3_4b_instruct_2507", "llama32_3b_instruct"):
            m_ai = [t for t in ai_tasks if t["model_key"] == model_key]
            m_as = [t for t in assist_tasks if t["model_key"] == model_key]
            if not m_ai and not m_as:
                continue
            print(f"Starting 13E6B {model_key}: ai={len(m_ai)}, assist={len(m_as)}", flush=True)
            with LoopbackLlamaServer(Path(models_cfg[model_key]["localPath"])) as srv:
                for t in m_ai:
                    if t["is_dlg"]:
                        sys_p = "Output only the dialogue transcript with speaker labels, no intro or summary."
                        usr_p = f"Write a realistic multi-turn conversation using 'Person1: / Person2:' speaker labels about {t['topic']}. Keep length between {t['min_w']} and {t['max_w']} words."
                    else:
                        sys_p = "You are a careful writer producing original, natural prose. Output only the requested text with no preamble."
                        usr_p = f"Write a {t['style']} piece in a {t['tone']} tone about {t['topic']}. Keep the length between {t['min_w']} and {t['max_w']} words."
                    res = _gen_retry(srv, sys_p, usr_p, base_seed=t["seed"], temp=t["temp"], top_p=t["top_p"], max_tok=t["max_tok"], min_w=t["min_w"], max_w=t["max_w"], model_id=model_key, tid=t["id"], rej_fh=rej_fh)
                    if res is None:
                        continue
                    txt, used_seed = res
                    cat = "raw_ai"
                    if t["is_para"]:
                        p_usr = f"Paraphrase the following text in fresh wording while keeping the same ideas and staying between {t['min_w']} and {t['max_w']} words:\n\n{txt}"
                        p_res = _gen_retry(srv, sys_p, p_usr, base_seed=t["seed"] + 777, temp=0.80, top_p=0.92, max_tok=t["max_tok"], min_w=t["min_w"], max_w=t["max_w"], model_id=model_key, tid=t["id"] + "_para", rej_fh=rej_fh)
                        if p_res is None:
                            continue
                        txt, used_seed = p_res
                        cat = "paraphrased_ai"
                    h = _norm_hash(txt)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    row = {
                        "id": t["id"],
                        "text": txt,
                        "text_hash": h,
                        "label": 1,
                        "authorship_category": cat,
                        "writing_style": t["style"],
                        **({"safety_subgroup": "scripted_dialogue"} if t["is_dlg"] else {}),
                        "word_count": len(txt.split()),
                        "length_bucket": t["length_bucket"],
                        "corpus_source": f"p13e6b_local_{model_key}",
                        "provenance": {
                            "generator": model_key,
                            "prompt_family": f"p13e6b_{cat}_{'dlg' if t['is_dlg'] else t['style']}_{t['length_bucket']}",
                            "seed": used_seed,
                            "lineage_group": f"p13e6b_loc_{model_key}_{t['id']}",
                            "prior_exposure": "none",
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    _append_jsonl(OUT_LOCAL_AI, row)
                    local_ai_rows.append(row)

                for t in m_as:
                    src = t["src"]
                    sys_p = "You are a precise text editor. Follow the editing instruction exactly and output only the edited text."
                    usr_p = f"{t['instruction']}\n\n{src['text']}"
                    res = _gen_retry(srv, sys_p, usr_p, base_seed=t["seed"], temp=0.35, top_p=0.90, max_tok=t["max_tok"], min_w=t["min_w"], max_w=t["max_w"], model_id=model_key, tid=t["id"], rej_fh=rej_fh)
                    if res is None:
                        continue
                    edited_txt, used_seed = res
                    row = {
                        "id": t["id"],
                        "text": edited_txt,
                        "text_hash": _norm_hash(edited_txt),
                        "authorship_category": "ai_assisted_human",
                        "edit_level": t["edit_level"],
                        "transformation_instruction": t["instruction"],
                        "original_human_text": src["text"],
                        "writing_style": src.get("writing_style", "general"),
                        "word_count": len(edited_txt.split()),
                        "corpus_source": "p13e6b_controlled_ai_assisted",
                        "provenance": {
                            "source": src["provenance"]["source"],
                            "source_doc_id": src["provenance"]["doc_id"],
                            "author_id": src["provenance"]["author_id"],
                            "generator": model_key,
                            "edit_level": t["edit_level"],
                            "seed": used_seed,
                            "lineage_group": f"p13e6b_assist_{src['provenance']['doc_id']}",
                            "prior_exposure": "none",
                        },
                    }
                    _append_jsonl(OUT_AI_ASSISTED, row)
                    assisted_rows.append(row)

    # 20 separate predefined dialogue stress controls (renamed speaker labels on 20 human scripted dialogues)
    dlg_humans = [r for r in human_rows if r.get("safety_subgroup") == "scripted_dialogue"][:20]
    label_variants = [
        ("Alice:", "Bob:", "renamed_alice_bob_inline"),
        ("Q:", "A:", "renamed_qa_newline"),
        ("Host:", "Guest:", "renamed_host_guest"),
        ("Dr. Chen:", "Patient:", "renamed_doctor_patient"),
    ]
    stress_rows = []
    for idx, d in enumerate(dlg_humans):
        l1, l2, vname = label_variants[idx % len(label_variants)]
        txt = d["text"].replace("Person1:", l1).replace("Person2:", l2)
        if "newline" in vname:
            txt = txt.replace(f" {l1}", f"\n{l1}").replace(f" {l2}", f"\n{l2}")
        stress_rows.append({
            "id": f"p13e6b_stress_{idx:02d}",
            "text": txt,
            "text_hash": _norm_hash(txt),
            "label": 0,
            "authorship_category": "dialogue_stress_control",
            "stress_variant": vname,
            "word_count": len(txt.split()),
            "source_dialogue_id": d["id"],
        })
    OUT_DLG_STRESS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in stress_rows) + "\n", encoding="utf-8")

    print(f"13E6B LOCAL GEN COMPLETE: local_ai={len(local_ai_rows)}, ai_assisted={len(assisted_rows)}, stress={len(stress_rows)}", flush=True)


if __name__ == "__main__":
    main()
