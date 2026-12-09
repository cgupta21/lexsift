"""Resumable Phase 12F.1C local CUDA llama.cpp pilot & 700-sample benchmark generator.

Runs ONE model at a time on loopback 127.0.0.1:8089 with conservative context (-c 2048).
Never runs LEXSIFT detector inference on any generated or holdout sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parent.parent.parent
LOCAL_GEN = ROOT / "research" / "local_gen"
LLAMA_SERVER = LOCAL_GEN / "llama_cpp" / "llama-server.exe"
SETUP_MANIFEST = LOCAL_GEN / "setup_manifest.json"
HOLDOUT_DIR = ROOT / "research" / "datasets" / "phase12f_holdout"
HUMAN_JSONL = HOLDOUT_DIR / "independent_human_holdout.jsonl"
AI_OUT_JSONL = HOLDOUT_DIR / "independent_ai_holdout.jsonl"
RES_DIR = ROOT / "research" / "results" / "phase12f1c"
PILOT_JSONL = RES_DIR / "pilot_samples.jsonl"
REJECTED_JSONL = RES_DIR / "rejected_samples.jsonl"
GEN_STATS_JSON = RES_DIR / "generation_stats.json"

PORT = 8089
BASE_URL = f"http://127.0.0.1:{PORT}"
RUNTIME_VERSION = "llama.cpp-b13043-win-cuda-12.4-x64"

STYLES = [
    "creative",
    "conversational",
    "informal",
    "academic",
    "opinion",
    "personal",
    "technical",
    "professional",
]

LENGTH_SPECS = [
    ("<50w", 25, 45, 90),
    ("50-99w", 60, 90, 160),
    ("100-299w", 140, 240, 420),
    ("300-799w", 340, 560, 920),
    ("800+w", 820, 960, 1450),
]

TOPICS = [
    "urban transit redesign and commuter habits",
    "preserving heirloom seed varieties in small gardens",
    "lessons learned from debugging a legacy payroll system",
    "why neighborhood libraries remain vital third places",
    "acoustic ecology and the disappearance of quiet spaces",
    "repairing vintage mechanical wristwatches as a hobby",
    "supply chain bottlenecks in regional food distribution",
    "ethical tradeoffs in municipal water pricing",
    "learning to bake sourdough in a humid coastal kitchen",
    "field notes from restoring a timber-frame barn",
    "how asynchronous remote teams handle handoffs across time zones",
    "evaluating battery degradation in cold-climate electric buses",
    "the social dynamics of community chess clubs",
    "designing legible error messages for non-technical users",
    "seasonal migration patterns along inland wetlands",
    "managing volunteer burnout in local animal shelters",
]

TONES = ["matter-of-fact", "reflective", "candid", "analytical", "warm", "measured", "direct"]

ASSISTANT_PREFIX_RE = re.compile(
    r"^\s*(?:sure[,!.]|certainly[,!.]|here(?:'s| is)\b|of course[,!.]|as an ai\b|i(?:'d| would) be happy to\b|below is\b)",
    re.IGNORECASE,
)


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).strip().lower().encode("utf-8")).hexdigest()


def _query_vram_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _check_eligibility(text: str, min_words: int = 15, max_words: int = 1300) -> tuple[bool, str | None]:
    t = text.strip()
    if not t:
        return False, "empty_output"
    if ASSISTANT_PREFIX_RE.match(t):
        return False, "assistant_commentary_prefix"
    # Strip <think>...</think> if Qwen emits reasoning tags
    t_clean = re.sub(r"<think>[\s\S]*?</think>", "", t).strip()
    words = t_clean.split()
    wc = len(words)
    if wc < min_words:
        return False, f"too_short_{wc}w"
    if wc > max_words:
        return False, f"too_long_{wc}w"
    if wc >= 40:
        grams = [" ".join(words[i : i + 4]).lower() for i in range(wc - 3)]
        if grams and (len(set(grams)) / len(grams)) < 0.55:
            return False, "excessive_repetition"
    return True, None


def _clean_response(text: str) -> str:
    t = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    # Remove wrapping markdown quotes if model wrapped entire essay
    if t.startswith('"') and t.endswith('"') and t.count('"') == 2:
        t = t[1:-1].strip()
    return t


class LoopbackLlamaServer:
    def __init__(self, model_path: Path, ctx_size: int = 2048) -> None:
        self.model_path = model_path
        self.ctx_size = ctx_size
        self.proc: subprocess.Popen[str] | None = None
        self.peak_vram_mb: float = 0.0
        self.peak_ram_mb: float = 0.0

    def __enter__(self) -> "LoopbackLlamaServer":
        cmd = [
            str(LLAMA_SERVER),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-c", str(self.ctx_size),
            "-ngl", "99",
            "--no-webui",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                    if r.status == 200:
                        self.sample_memory()
                        return self
            except Exception:
                time.sleep(0.5)
        raise RuntimeError(f"llama-server failed to start for {self.model_path.name}")

    def __exit__(self, *_args: Any) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None

    def sample_memory(self) -> None:
        v = _query_vram_mb()
        if v is not None:
            self.peak_vram_mb = max(self.peak_vram_mb, v)
        if self.proc is not None:
            try:
                rss = psutil.Process(self.proc.pid).memory_info().rss / (1024 * 1024)
                self.peak_ram_mb = max(self.peak_ram_mb, round(rss, 2))
            except Exception:
                pass

    def chat(self, system_prompt: str, user_prompt: str, *, seed: int, temp: float, top_p: float, max_tokens: int) -> str:
        payload = json.dumps({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temp,
            "top_p": top_p,
            "seed": seed,
            "max_tokens": max_tokens,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE_URL}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.sample_memory()
        return str(data["choices"][0]["message"]["content"])


def _build_raw_prompt(style: str, topic: str, tone: str, min_w: int, max_w: int) -> tuple[str, str]:
    sys_p = (
        "You are an experienced writer. Write natural, specific, grounded prose directly without "
        "any preamble, title, bulleted meta-explanation, or closing commentary."
    )
    usr_p = (
        f"Write a {style} piece in a {tone} tone about {topic}. "
        f"Keep the length strictly between {min_w} and {max_w} words. Output only the prose itself."
    )
    return sys_p, usr_p


def _run_with_retries(
    srv: LoopbackLlamaServer,
    sys_p: str,
    usr_p: str,
    *,
    base_seed: int,
    temp: float,
    top_p: float,
    max_tokens: int,
    min_w: int,
    max_w: int,
    model_meta: dict[str, Any],
    task_id: str,
    rejected_fh: Any,
) -> tuple[str, int] | None:
    for attempt in range(3):
        seed = base_seed + attempt * 10007
        try:
            raw = srv.chat(sys_p, usr_p, seed=seed, temp=temp, top_p=top_p, max_tokens=max_tokens)
        except Exception as exc:
            rejected_fh.write(json.dumps({"task_id": task_id, "model": model_meta["id"], "seed": seed, "reason": f"runtime_error:{exc}"}) + "\n")
            rejected_fh.flush()
            continue
        cleaned = _clean_response(raw)
        ok, reason = _check_eligibility(cleaned, min_words=min_w, max_words=max_w)
        if ok:
            return cleaned, seed
        rejected_fh.write(json.dumps({"task_id": task_id, "model": model_meta["id"], "seed": seed, "reason": reason, "preview": cleaned[:160]}) + "\n")
        rejected_fh.flush()
    return None


def run_pilot(models: list[dict[str, Any]]) -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    if PILOT_JSONL.exists():
        print("[SKIP] Pilot already completed:", PILOT_JSONL)
        return
    rows = []
    with REJECTED_JSONL.open("a", encoding="utf-8") as rej_fh:
        for m in models:
            with LoopbackLlamaServer(Path(m["localPath"])) as srv:
                for idx, (b_name, min_w, max_w, max_tok) in enumerate(LENGTH_SPECS[:4]):
                    style = STYLES[(idx * 2) % len(STYLES)]
                    sys_p, usr_p = _build_raw_prompt(style, TOPICS[idx], TONES[idx], min_w, max_w)
                    res = _run_with_retries(
                        srv, sys_p, usr_p,
                        base_seed=100 + idx, temp=0.75, top_p=0.92, max_tokens=max_tok,
                        min_w=max(12, min_w - 15), max_w=max_w + 150,
                        model_meta=m, task_id=f"pilot_{m['id']}_{idx}", rejected_fh=rej_fh,
                    )
                    if res:
                        txt, used_seed = res
                        rows.append({
                            "id": f"pilot_{m['id']}_{idx}",
                            "model": m["id"],
                            "style": style,
                            "bucket": b_name,
                            "wordCount": len(txt.split()),
                            "seed": used_seed,
                            "vramMb": srv.peak_vram_mb,
                            "ramMb": srv.peak_ram_mb,
                            "text": txt,
                        })
    PILOT_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"PILOT COMPLETE: {len(rows)}/8 samples saved to {PILOT_JSONL}", flush=True)


def run_full_generation(models: list[dict[str, Any]]) -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    HOLDOUT_DIR.mkdir(parents=True, exist_ok=True)

    existing: dict[str, dict[str, Any]] = {}
    if AI_OUT_JSONL.exists():
        for line in AI_OUT_JSONL.read_text("utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing[obj["id"]] = obj

    human_rows = [json.loads(l) for l in HUMAN_JSONL.read_text("utf-8").splitlines() if l.strip()]
    rng = random.Random(20261207)
    human_pool = list(human_rows)
    rng.shuffle(human_pool)

    # Plan:
    # - 400 raw_ai (200 per model): 8 styles x 5 length buckets x 5 per (style,bucket) = 200 per model
    # - 100 paraphrased_ai (50 per model) from raw_ai pool
    # - 100 ai_assisted_human (50 per model) from human_pool[0:100]
    # - 100 mixed_authorship (50 per model) from human_pool[100:200] + generated AI paragraphs
    temps = [0.65, 0.78, 0.90]
    top_ps = [0.90, 0.95]
    mem_stats: dict[str, Any] = {}

    raw_tasks: list[dict[str, Any]] = []
    for m_idx, m in enumerate(models):
        counter = 0
        for s_idx, style in enumerate(STYLES):
            for b_idx, (b_name, min_w, max_w, max_tok) in enumerate(LENGTH_SPECS):
                for rep in range(5):
                    counter += 1
                    tid = f"ind12f_ai_{m['id']}_{counter:03d}"
                    topic = TOPICS[(counter + s_idx + m_idx * 3) % len(TOPICS)]
                    tone = TONES[(counter + b_idx) % len(TONES)]
                    raw_tasks.append({
                        "id": tid,
                        "model": m,
                        "style": style,
                        "bucket": b_name,
                        "min_w": min_w,
                        "max_w": max_w,
                        "max_tok": max_tok,
                        "topic": topic,
                        "tone": tone,
                        "temp": temps[(counter + rep) % len(temps)],
                        "top_p": top_ps[counter % len(top_ps)],
                        "seed": 10000 + m_idx * 5000 + counter,
                    })

    with AI_OUT_JSONL.open("a", encoding="utf-8") as out_fh, REJECTED_JSONL.open("a", encoding="utf-8") as rej_fh:
        # Phase A: Raw AI (one model at a time)
        for m in models:
            m_tasks = [t for t in raw_tasks if t["model"]["id"] == m["id"] and t["id"] not in existing]
            if not m_tasks:
                continue
            with LoopbackLlamaServer(Path(m["localPath"])) as srv:
                for t in m_tasks:
                    sys_p, usr_p = _build_raw_prompt(t["style"], t["topic"], t["tone"], t["min_w"], t["max_w"])
                    res = _run_with_retries(
                        srv, sys_p, usr_p,
                        base_seed=t["seed"], temp=t["temp"], top_p=t["top_p"], max_tokens=t["max_tok"],
                        min_w=max(12, t["min_w"] - 15), max_w=t["max_w"] + 250,
                        model_meta=m, task_id=t["id"], rejected_fh=rej_fh,
                    )
                    if not res:
                        continue
                    txt, used_seed = res
                    wc = len(txt.split())
                    row = {
                        "id": t["id"],
                        "text": txt,
                        "text_hash": _norm_hash(txt),
                        "authorship_category": "raw_ai",
                        "writing_style": t["style"],
                        "word_count": wc,
                        "length_bucket": t["bucket"],
                        "split": "final_holdout_frozen",
                        "provenance": {
                            "generator": m["id"],
                            "model_repo": m["repo"],
                            "model_revision": m["revision"],
                            "quantization": "Q4_K_M",
                            "runtime": RUNTIME_VERSION,
                            "prompt_family": f"raw_{t['style']}_{t['bucket']}",
                            "prompt": usr_p,
                            "seed": used_seed,
                            "temperature": t["temp"],
                            "top_p": t["top_p"],
                            "lineage_group": t["id"],
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    existing[row["id"]] = row
                mem_stats[m["id"]] = {"peakVramMb": srv.peak_vram_mb, "peakRamMb": srv.peak_ram_mb}

        # Build pool of eligible raw_ai for paraphrasing (100 distinct records, >= 60 words)
        raw_pool = [r for r in existing.values() if r["authorship_category"] == "raw_ai" and r["word_count"] >= 60]
        raw_pool.sort(key=lambda x: x["id"])

        # Phase B, C, D per model (one model at a time)
        for m_idx, m in enumerate(models):
            need_para = [i for i in range(50) if f"ind12f_para_{m['id']}_{i+1:03d}" not in existing]
            need_assist = [i for i in range(50) if f"ind12f_assist_{m['id']}_{i+1:03d}" not in existing]
            need_mix = [i for i in range(50) if f"ind12f_mix_{m['id']}_{i+1:03d}" not in existing]
            if not (need_para or need_assist or need_mix):
                continue

            with LoopbackLlamaServer(Path(m["localPath"])) as srv:
                # 50 Paraphrased AI
                for i in need_para:
                    src = raw_pool[(m_idx * 50 + i) % len(raw_pool)]
                    tid = f"ind12f_para_{m['id']}_{i+1:03d}"
                    instr = [
                        "Rewrite this text in fresher everyday phrasing while preserving every key fact and approximate length.",
                        "Paraphrase this passage with varied sentence structure and natural transitions without adding commentary.",
                    ][i % 2]
                    res = _run_with_retries(
                        srv,
                        "You are an editor. Output only the rewritten text.",
                        f"{instr}\n\n{src['text']}",
                        base_seed=30000 + m_idx * 1000 + i, temp=0.75, top_p=0.92, max_tokens=900,
                        min_w=30, max_w=1200, model_meta=m, task_id=tid, rejected_fh=rej_fh,
                    )
                    if not res:
                        continue
                    txt, used_seed = res
                    row = {
                        "id": tid,
                        "text": txt,
                        "text_hash": _norm_hash(txt),
                        "authorship_category": "paraphrased_ai",
                        "writing_style": src["writing_style"],
                        "word_count": len(txt.split()),
                        "split": "final_holdout_frozen",
                        "provenance": {
                            "generator": m["id"],
                            "model_repo": m["repo"],
                            "model_revision": m["revision"],
                            "quantization": "Q4_K_M",
                            "runtime": RUNTIME_VERSION,
                            "prompt_family": "paraphrase_ai",
                            "transformation_instruction": instr,
                            "parent_id": src["id"],
                            "original_text": src["text"],
                            "lineage_group": src["provenance"]["lineage_group"],
                            "seed": used_seed,
                            "temperature": 0.75,
                            "top_p": 0.92,
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    existing[tid] = row

                # 50 AI-assisted human
                for i in need_assist:
                    h_src = human_pool[m_idx * 50 + i]
                    tid = f"ind12f_assist_{m['id']}_{i+1:03d}"
                    edit_modes = [
                        "Proofread and fix any minor grammar, punctuation, or awkward phrasing while keeping the author's voice intact.",
                        "Lightly edit this passage for clarity and flow without rewriting its core ideas or adding new claims.",
                    ]
                    instr = edit_modes[i % 2]
                    res = _run_with_retries(
                        srv,
                        "You are a copyeditor. Output only the edited text.",
                        f"{instr}\n\n{h_src['text']}",
                        base_seed=40000 + m_idx * 1000 + i, temp=0.55, top_p=0.90, max_tokens=950,
                        min_w=30, max_w=1250, model_meta=m, task_id=tid, rejected_fh=rej_fh,
                    )
                    if not res:
                        continue
                    txt, used_seed = res
                    row = {
                        "id": tid,
                        "text": txt,
                        "text_hash": _norm_hash(txt),
                        "authorship_category": "ai_assisted_human",
                        "writing_style": h_src["writing_style"],
                        "word_count": len(txt.split()),
                        "split": "final_holdout_frozen",
                        "provenance": {
                            "generator": m["id"],
                            "model_repo": m["repo"],
                            "model_revision": m["revision"],
                            "quantization": "Q4_K_M",
                            "runtime": RUNTIME_VERSION,
                            "prompt_family": "ai_assisted_human_edit",
                            "editing_instruction": instr,
                            "parent_human_id": h_src["id"],
                            "original_human_text": h_src["text"],
                            "lineage_group": h_src["id"],
                            "seed": used_seed,
                            "temperature": 0.55,
                            "top_p": 0.90,
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    existing[tid] = row

                # 50 Mixed-authorship with exact passage boundaries
                for i in need_mix:
                    h_src = human_pool[100 + m_idx * 50 + i]
                    tid = f"ind12f_mix_{m['id']}_{i+1:03d}"
                    h_paras = [p.strip() for p in re.split(r"\n\s*\n+", h_src["text"]) if len(p.strip().split()) >= 30]
                    h_seg = h_paras[0] if h_paras else h_src["text"]
                    ai_w = [120, 180, 240][i % 3]
                    res = _run_with_retries(
                        srv,
                        "You are an experienced writer. Output only a standalone continuation paragraph with no intro.",
                        f"Write a {h_src['writing_style']} paragraph (~{ai_w} words) related to the same domain as: {h_seg[:220]}",
                        base_seed=50000 + m_idx * 1000 + i, temp=0.78, top_p=0.92, max_tokens=420,
                        min_w=45, max_w=450, model_meta=m, task_id=tid, rejected_fh=rej_fh,
                    )
                    if not res:
                        continue
                    ai_seg, used_seed = res
                    # Alternate order: H-A, A-H, H-A-H (if >=2 human paras)
                    if i % 3 == 0 or len(h_paras) < 2:
                        parts = [("Human", h_seg), ("AI", ai_seg)] if i % 2 == 0 else [("AI", ai_seg), ("Human", h_seg)]
                    else:
                        parts = [("Human", h_paras[0]), ("AI", ai_seg), ("Human", h_paras[1])]

                    full_text = ""
                    boundaries = []
                    for lbl, seg in parts:
                        if full_text:
                            full_text += "\n\n"
                        s_off = len(full_text)
                        full_text += seg
                        e_off = len(full_text)
                        boundaries.append({"startOffset": s_off, "endOffset": e_off, "label": lbl})

                    row = {
                        "id": tid,
                        "text": full_text,
                        "text_hash": _norm_hash(full_text),
                        "authorship_category": "mixed_authorship",
                        "writing_style": h_src["writing_style"],
                        "word_count": len(full_text.split()),
                        "split": "final_holdout_frozen",
                        "passage_boundaries": boundaries,
                        "provenance": {
                            "generator": m["id"],
                            "model_repo": m["repo"],
                            "model_revision": m["revision"],
                            "quantization": "Q4_K_M",
                            "runtime": RUNTIME_VERSION,
                            "prompt_family": "mixed_authorship_composite",
                            "parent_human_id": h_src["id"],
                            "lineage_group": h_src["id"],
                            "seed": used_seed,
                            "temperature": 0.78,
                            "top_p": 0.92,
                            "generated_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    existing[tid] = row

                prev_m = mem_stats.get(m["id"], {})
                mem_stats[m["id"]] = {
                    "peakVramMb": max(prev_m.get("peakVramMb", 0.0), srv.peak_vram_mb),
                    "peakRamMb": max(prev_m.get("peakRamMb", 0.0), srv.peak_ram_mb),
                }

    cats = Counter(r["authorship_category"] for r in existing.values())
    gens = Counter(r["provenance"]["generator"] for r in existing.values())
    rej_count = sum(1 for l in REJECTED_JSONL.read_text("utf-8").splitlines() if l.strip()) if REJECTED_JSONL.exists() else 0
    stats = {
        "totalGenerated": len(existing),
        "byCategory": dict(cats),
        "byGenerator": dict(gens),
        "rejectedCount": rej_count,
        "memory": mem_stats,
    }
    GEN_STATS_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("GENERATION COMPLETE:", json.dumps(stats, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "generate", "all"], default="all")
    args = parser.parse_args()
    manifest = json.loads(SETUP_MANIFEST.read_text("utf-8"))
    models = manifest["models"]
    if args.mode in ("pilot", "all"):
        run_pilot(models)
    if args.mode in ("generate", "all"):
        run_full_generation(models)


if __name__ == "__main__":
    main()
