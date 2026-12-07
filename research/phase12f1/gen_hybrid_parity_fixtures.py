"""Generates exact Python hybrid reference outputs for JS/TS parity verification."""

from __future__ import annotations

import json
from pathlib import Path

import onnxruntime as ort
from tokenizers import Tokenizer

from backend.pipeline import RobertaOnnxEngine
from research.phase12e.hybrid import run_hybrid_inference

ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_PATH = ROOT / "research" / "fixtures" / "browser_parity_fixtures.json"
OUT_PATH = ROOT / "research" / "results" / "phase12f1" / "hybrid_py_reference.json"


def main() -> None:
    fixtures = {f["id"]: f for f in json.loads(FIXTURES_PATH.read_text("utf-8"))}

    blockquote_abstract = (
        "> "
        + " ".join(
            ["We empirically evaluate neural scaling laws across diverse benchmark corpora and verify reproducible behavior."] * 8
        )
    )
    repeated_para = " ".join(["Repeated section text for monotonic offset verification."] * 12)
    unicode_repeated = f"Café naïve — {repeated_para}\n\nMiddle distinct paragraph with unique wording.\n\n{repeated_para}"

    cases = [
        ("short_human_lt50", fixtures["short_human_lt50"]["text"]),
        ("long_ai_style_ge150", fixtures["long_ai_style_ge150"]["text"]),
        ("truncated_gt512_tokens", fixtures["truncated_gt512_tokens"]["text"]),
        ("blockquote_abstract", blockquote_abstract),
        ("unicode_repeated", unicode_repeated),
    ]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    engine = RobertaOnnxEngine()
    engine.session = ort.InferenceSession(
        str(ROOT / "research" / "hf_dist_bundle" / "model_int8.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    engine.tokenizer = Tokenizer.from_file(str(ROOT / "research" / "hf_dist_bundle" / "tokenizer.json"))
    engine.tokenizer.no_truncation()

    results = []
    for cid, text in cases:
        res = run_hybrid_inference(engine, text)
        results.append(
            {
                "id": cid,
                "text": text,
                "wordCount": res["wordCount"],
                "classification": res["classification"],
                "calibratedAiProb": res["calibratedAiProb"],
                "heterogeneous": res["heterogeneous"],
                "docWindowsRun": res["docWindowsRun"],
                "passageWindowsTotal": res["passageWindowsTotal"],
                "passageWindowsReused": res["passageWindowsReused"],
                "passageWindowsNew": res["passageWindowsNew"],
                "passages": res["passages"],
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("GENERATED PYTHON HYBRID PARITY:", [(r["id"], r["classification"], r["calibratedAiProb"], r["passageWindowsReused"], r["passageWindowsNew"]) for r in results])


if __name__ == "__main__":
    main()
