"""Phase 10C verification: browser parity, safeguards, and Render free-tier benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.pipeline import (  # noqa: E402
    InputValidationError,
    RobertaOnnxEngine,
    validate_and_assess_input,
)


def run_parity_checks() -> dict[str, object]:
    fixtures = json.loads((ROOT / "research" / "fixtures" / "browser_parity_fixtures.json").read_text("utf-8"))
    samples = json.loads((ROOT / "research" / "fixtures" / "phase06_e2e_samples.json").read_text("utf-8"))

    engine = RobertaOnnxEngine()
    engine.load()

    matched = 0
    max_prob_diff = 0.0
    max_logit_diff = 0.0
    token_mismatches = 0
    details: list[dict[str, object]] = []

    for fx in fixtures:
        fid = fx["id"]
        text = fx["text"]
        if "expected_error" in fx:
            try:
                validate_and_assess_input(text)
                raise AssertionError(f"Expected validation error for {fid}")
            except InputValidationError:
                matched += 1
                continue

        sg = validate_and_assess_input(text)
        assert sg.cleaned_text == fx["cleaned_text"], f"cleaned_text mismatch on {fid}"
        assert sg.word_count == fx["word_count"], f"word_count mismatch on {fid}"

        enc = engine.tokenizer.encode(sg.cleaned_text, add_special_tokens=False)
        tok_ids = [0, *enc.ids[:510], 2]
        if "input_ids" in fx and tok_ids != fx["input_ids"]:
            token_mismatches += 1

        res = engine.analyse(text)
        if "calibrated_ai_prob" in fx:
            diff = abs(res["calibratedAiProbability"] - fx["calibrated_ai_prob"])
            max_prob_diff = max(max_prob_diff, diff)
        if "logits" in fx:
            ldiff = max(
                abs(res["aggregatedLogits"][0] - fx["logits"][0]),
                abs(res["aggregatedLogits"][1] - fx["logits"][1]),
            )
            max_logit_diff = max(max_logit_diff, ldiff)

        matched += 1
        details.append(
            {
                "id": fid,
                "classification": res["classification"],
                "prob": res["calibratedAiProbability"],
                "words": res["wordCount"],
            }
        )

    human_res = engine.analyse(samples["human"])
    ai_res = engine.analyse(samples["ai"])
    return {
        "fixturesMatched": matched,
        "fixturesTotal": len(fixtures),
        "tokenMismatches": token_mismatches,
        "maxLogitDiff": round(max_logit_diff, 6),
        "maxProbDiff": round(max_prob_diff, 6),
        "sampleHuman": {
            "classification": human_res["classification"],
            "prob": human_res["calibratedAiProbability"],
            "words": human_res["wordCount"],
        },
        "sampleAi": {
            "classification": ai_res["classification"],
            "prob": ai_res["calibratedAiProbability"],
            "words": ai_res["wordCount"],
        },
    }


def spawn_server(port: int, extra_env: dict[str, str] | None = None) -> tuple[subprocess.Popen[str], float]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    if extra_env:
        env.update(extra_env)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-access-log",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    base = f"http://127.0.0.1:{port}"
    deadline = time.perf_counter() + 30.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"Server exited early: {out}\n{err}")
        try:
            r = httpx.get(f"{base}/ready", timeout=1.0)
            if r.status_code == 200 and r.json().get("ready"):
                cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return proc, cold_ms
        except Exception:
            time.sleep(0.1)
    proc.kill()
    raise TimeoutError("Server did not become ready within 30s")


def _tree_mem_and_cpu(root_proc: psutil.Process) -> tuple[float, float, float]:
    procs = [root_proc, *root_proc.children(recursive=True)]
    rss = 0
    peak = 0
    cpu = 0.0
    for p in procs:
        try:
            mi = p.memory_info()
            rss += mi.rss
            peak += getattr(mi, "peak_wset", mi.rss)
            ct = p.cpu_times()
            cpu += ct.user + ct.system
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return round(rss / (1024 * 1024), 2), round(peak / (1024 * 1024), 2), cpu


def run_benchmark() -> dict[str, object]:
    samples = json.loads((ROOT / "research" / "fixtures" / "phase06_e2e_samples.json").read_text("utf-8"))
    base_text = samples["ai"]
    # Build ~450-word and ~900-word ordinary documents, plus ~4500-word long document
    words = base_text.split()
    while len(words) < 4500:
        words = words + base_text.split()
    doc_450 = " ".join(words[:450])
    doc_900 = " ".join(words[:900])
    doc_4500 = " ".join(words[:4500])

    port = 8765
    base = f"http://127.0.0.1:{port}"
    proc, cold_startup_ms = spawn_server(
        port,
        extra_env={
            "LEXSIFT_RATE_LIMIT_MAX": "20",
            "LEXSIFT_MAX_CONCURRENT": "2",
        },
    )
    try:
        ps = psutil.Process(proc.pid)
        rss_after_load_mb, _, _ = _tree_mem_and_cpu(ps)

        # Endpoints check
        health_r = httpx.get(f"{base}/health", timeout=5.0)
        ready_r = httpx.get(f"{base}/ready", timeout=5.0)
        cap_r = httpx.get(f"{base}/capabilities", timeout=5.0)
        assert health_r.status_code == 200
        assert ready_r.status_code == 200
        assert cap_r.status_code == 200

        # Warm-up 1 request
        warm0 = httpx.post(f"{base}/api/v1/analyse", json={"text": doc_450, "consent": True}, timeout=30.0)
        assert warm0.status_code == 200

        # Warm ordinary 450w & 900w (measure wall time + process tree CPU time)
        _, _, cpu_before = _tree_mem_and_cpu(ps)
        t0 = time.perf_counter()
        r_450 = httpx.post(f"{base}/api/v1/analyse", json={"text": doc_450, "consent": True}, timeout=30.0)
        wall_450_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _, _, cpu_after = _tree_mem_and_cpu(ps)
        cpu_450_ms = round((cpu_after - cpu_before) * 1000.0, 2)
        assert r_450.status_code == 200

        _, _, cpu_before = _tree_mem_and_cpu(ps)
        t0 = time.perf_counter()
        r_900 = httpx.post(f"{base}/api/v1/analyse", json={"text": doc_900, "consent": True}, timeout=30.0)
        wall_900_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _, _, cpu_after = _tree_mem_and_cpu(ps)
        cpu_900_ms = round((cpu_after - cpu_before) * 1000.0, 2)
        assert r_900.status_code == 200

        # Long document (~4500 words, multi-window)
        _, _, cpu_before = _tree_mem_and_cpu(ps)
        t0 = time.perf_counter()
        r_long = httpx.post(f"{base}/api/v1/analyse", json={"text": doc_4500, "consent": True}, timeout=60.0)
        wall_long_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _, _, cpu_after = _tree_mem_and_cpu(ps)
        cpu_long_ms = round((cpu_after - cpu_before) * 1000.0, 2)
        assert r_long.status_code == 200
        long_json = r_long.json()
        long_windows = long_json["windowCount"]
        long_tokens = long_json["tokenCoverage"]["totalTokens"]

        # Concurrent requests (4 simultaneous against MAX_CONCURRENT=2)
        def fire(_i: int) -> int:
            return httpx.post(
                f"{base}/api/v1/analyse",
                json={"text": doc_450, "consent": True},
                timeout=30.0,
            ).status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            conc_statuses = list(pool.map(fire, range(4)))

        # Safeguards: missing consent -> 400, oversized body -> 413
        no_consent = httpx.post(f"{base}/api/v1/analyse", json={"text": doc_450, "consent": False}, timeout=5.0)
        oversized = httpx.post(
            f"{base}/api/v1/analyse",
            json={"text": "a " * 600_000, "consent": True},
            timeout=5.0,
        )

        # Rate limit burst -> expect 429
        rate_statuses = [
            httpx.post(f"{base}/api/v1/analyse", json={"text": doc_450, "consent": True}, timeout=10.0).status_code
            for _ in range(18)
        ]

        rss_current_mb, rss_peak_mb, _ = _tree_mem_and_cpu(ps)

        # Check logs contain no document text
        proc.terminate()
        stdout_text, stderr_text = proc.communicate(timeout=10)
        combined_logs = stdout_text + stderr_text
        text_leaked = (words[0] in combined_logs and words[1] in combined_logs and words[2] in combined_logs)

        # Recovery after process restart
        proc2, restart_cold_ms = spawn_server(port)
        try:
            r_rec = httpx.post(f"{base}/api/v1/analyse", json={"text": doc_450, "consent": True}, timeout=30.0)
            recovered_ok = r_rec.status_code == 200
        finally:
            proc2.terminate()
            proc2.communicate(timeout=10)

        return {
            "coldStartupMs": cold_startup_ms,
            "restartColdStartupMs": restart_cold_ms,
            "recoveredAfterRestart": recovered_ok,
            "rssAfterLoadMb": rss_after_load_mb,
            "rssCurrentMb": rss_current_mb,
            "rssPeakMb": rss_peak_mb,
            "within512MbLimit": rss_peak_mb < 512.0,
            "warm450w": {
                "wallMs": wall_450_ms,
                "cpuMs": cpu_450_ms,
                "projected01CpuMs": round(cpu_450_ms * 10.0, 2),
            },
            "warm900w": {
                "wallMs": wall_900_ms,
                "cpuMs": cpu_900_ms,
                "projected01CpuMs": round(cpu_900_ms * 10.0, 2),
            },
            "long4500w": {
                "windows": long_windows,
                "totalTokens": long_tokens,
                "wallMs": wall_long_ms,
                "cpuMs": cpu_long_ms,
                "projected01CpuMs": round(cpu_long_ms * 10.0, 2),
            },
            "concurrent4Statuses": conc_statuses,
            "noConsentStatus": no_consent.status_code,
            "oversizedStatus": oversized.status_code,
            "rateLimit429Count": rate_statuses.count(429),
            "logTextLeaked": text_leaked,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()


if __name__ == "__main__":
    parity = run_parity_checks()
    bench = run_benchmark()
    print(json.dumps({"parity": parity, "benchmark": bench}, indent=2))
